from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# Repository path setup
# ============================================================

REPO_ROOT = Path(__file__).resolve().parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ACCELERATED_FEATURES = REPO_ROOT / "src" / "accelerated_features"

if str(ACCELERATED_FEATURES) not in sys.path:
    sys.path.insert(0, str(ACCELERATED_FEATURES))


# ============================================================
# Project imports
# ============================================================

from prepare_mission_data import MissionData

from src.msckf.IMU import IMUMeasurement
from src.msckf.MSCKF import MSCKF, MSCKFParameters
from src.utils.geometry import Isometry3D


# ============================================================
# Reproducibility
# ============================================================

np.random.seed(42)


# ============================================================
# Default mission paths
# ============================================================

DEFAULT_VIDEO = (
    REPO_ROOT
    / "dataset"
    / "SMEC2026"
    / "small_world"
    / "small_world_flyover.mp4"
)

DEFAULT_IMU = (
    REPO_ROOT
    / "dataset"
    / "SMEC2026"
    / "small_world"
    / "small_world_flyover.csv"
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "sim_logs"


# ============================================================
# Camera model
# ============================================================

# IMPORTANT:
#
# These are BOOTSTRAP intrinsics, NOT final calibrated values.
#
# Current mission video:
#     1920 x 1080
#
# We currently assume approximately 60 degree horizontal FOV.
#
# fx = width / (2*tan(FOVx/2))
#
# For 1920 pixels and ~60 deg:
#     fx ~= 1663
#
# fy is temporarily set equal to fx.
#
# Principal point is taken as the image centre.
#
# Later this entire block can be replaced by proper simulation
# camera calibration without changing the VIO/mapping pipeline.

BOOTSTRAP_HORIZONTAL_FOV_DEG = 60.0


def build_bootstrap_camera_matrix(
    width: int,
    height: int,
    horizontal_fov_deg: float,
) -> np.ndarray:

    fov_rad = np.deg2rad(horizontal_fov_deg)

    fx = width / (2.0 * np.tan(fov_rad / 2.0))

    # Temporary square-pixel assumption.
    fy = fx

    cx = width / 2.0
    cy = height / 2.0

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return K


# ============================================================
# Camera <-> IMU transform
# ============================================================

# Preserve the camera/IMU frame convention used by the
# original repository.
#
# This is NOT a world trajectory / transforms_gt input.
#
# It is the static camera-to-IMU extrinsic convention required
# internally by MSCKF state augmentation.

T_W_C_BOOTSTRAP = Isometry3D(
    np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    ),
    np.zeros(3, dtype=np.float64),
)


# ============================================================
# CLI
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Competition mission VIO: "
            "MP4 + IMU CSV -> MSCKF/XFeat -> estimated trajectory"
        )
    )

    parser.add_argument(
        "--video",
        type=str,
        default=str(DEFAULT_VIDEO),
        help="Mission MP4 path",
    )

    parser.add_argument(
        "--imu",
        type=str,
        default=str(DEFAULT_IMU),
        help="Mission IMU CSV path",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for generated VIO outputs",
    )

    parser.add_argument(
        "--max_frames",
        type=int,
        default=100,
        help=(
            "Maximum number of camera frames to process. "
            "Use 0 for the complete mission."
        ),
    )

    parser.add_argument(
        "--horizontal_fov",
        type=float,
        default=BOOTSTRAP_HORIZONTAL_FOV_DEG,
        help=(
            "Temporary bootstrap horizontal camera FOV in degrees. "
            "Replace with calibrated value later."
        ),
    )

    parser.add_argument(
        "--log_images",
        action="store_true",
        help="Enable optional Rerun image visualization",
    )

    return parser.parse_args()


# ============================================================
# Optional Rerun setup
# ============================================================

def setup_rerun(enabled: bool):

    if not enabled:
        return None

    try:
        import rerun as rr

        rr.init(
            "SMCS2026_MSCKF_MISSION",
            spawn=True,
        )

        return rr

    except Exception as exc:

        print()
        print("WARNING: Rerun could not be initialized.")
        print("VIO will continue without visualization.")
        print("Reason:", exc)
        print()

        return None


# ============================================================
# MSCKF construction
# ============================================================

def build_msckf(
    width: int,
    height: int,
    K: np.ndarray,
    rr_module=None,
):

    # --------------------------------------------------------
    # Noise values
    # --------------------------------------------------------
    #
    # For Phase B we preserve the original repository's
    # mid-noise estimator configuration.
    #
    # These are estimator noise-model parameters.
    # They are NOT adding artificial noise to mission data.
    # --------------------------------------------------------

    accelerometer_noise_density = 0.01
    accelerometer_random_walk = 0.0001

    gyroscope_noise_density = 0.001
    gyroscope_random_walk = 0.00001

    parameters = MSCKFParameters(
        T_W_C=T_W_C_BOOTSTRAP,
        K=K,
        width=int(width),
        height=int(height),

        only_imu=False,

        accelerometer_noise_density=(
            accelerometer_noise_density
        ),

        accelerometer_random_walk=(
            accelerometer_random_walk
        ),

        gyroscope_noise_density=(
            gyroscope_noise_density
        ),

        gyroscope_random_walk=(
            gyroscope_random_walk
        ),

        W_gravity=np.array(
            [0.0, 0.0, -9.81],
            dtype=np.float64,
        ),

        number_of_extracted_features=256,

        min_cosine_similarity=0.82,

        use_parallax=True,

        min_parallax=20,

        epipolar_rejection_threshold=5,

        homography_rejection_threshold=5,

        min_number_of_frames_to_be_lost=1,

        min_number_of_frames_to_be_tracked=5,

        max_number_of_camera_states=30,
    )

    estimator = MSCKF(
        parameters=parameters,
        rr=rr_module,
    )

    return estimator, parameters


# ============================================================
# Pose extraction
# ============================================================

def extract_current_pose(msckf: MSCKF):

    T_W_I_est = msckf.state.imu.T_W_Ii

    position = np.asarray(
        T_W_I_est.t,
        dtype=np.float64,
    ).copy()

    rotation = np.asarray(
        T_W_I_est.R,
        dtype=np.float64,
    ).copy()

    return position, rotation


# ============================================================
# Trajectory record
# ============================================================

def make_trajectory_record(
    frame_index: int,
    timestamp: float,
    position: np.ndarray,
    rotation: np.ndarray,
    imu_initialized: bool,
    camera_states: int,
    active_features: int,
    world_points: int,
):

    return {
        "frame_index": int(frame_index),
        "timestamp": float(timestamp),

        "x": float(position[0]),
        "y": float(position[1]),
        "z": float(position[2]),

        "r00": float(rotation[0, 0]),
        "r01": float(rotation[0, 1]),
        "r02": float(rotation[0, 2]),

        "r10": float(rotation[1, 0]),
        "r11": float(rotation[1, 1]),
        "r12": float(rotation[1, 2]),

        "r20": float(rotation[2, 0]),
        "r21": float(rotation[2, 1]),
        "r22": float(rotation[2, 2]),

        "imu_initialized": bool(imu_initialized),

        "camera_states": int(camera_states),

        "active_features": int(active_features),

        "estimated_world_points": int(world_points),
    }


# ============================================================
# Save outputs
# ============================================================

def save_outputs(
    output_dir: Path,
    trajectory: list[dict],
    msckf: MSCKF,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trajectory_path = (
        output_dir
        / "vio_trajectory.csv"
    )

    trajectory_df = pd.DataFrame(
        trajectory
    )

    trajectory_df.to_csv(
        trajectory_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save MSCKF reconstructed world points
    # --------------------------------------------------------

    world_points_path = (
        output_dir
        / "vio_world_points.csv"
    )

    if len(msckf.estimated_world_points) > 0:

        points = np.asarray(
            msckf.estimated_world_points,
            dtype=np.float64,
        ).reshape(-1, 3)

        world_points_df = pd.DataFrame(
            points,
            columns=["x", "y", "z"],
        )

    else:

        world_points_df = pd.DataFrame(
            columns=["x", "y", "z"]
        )

    world_points_df.to_csv(
        world_points_path,
        index=False,
    )

    return (
        trajectory_path,
        world_points_path,
        len(world_points_df),
    )


# ============================================================
# Main Phase-B mission runner
# ============================================================

def run():

    args = parse_arguments()

    video_path = Path(args.video)
    imu_path = Path(args.imu)
    output_dir = Path(args.output_dir)

    print()
    print("=" * 78)
    print("PHASE B : MSCKF / XFEAT MISSION VIO")
    print("=" * 78)

    print()
    print("INPUT")
    print("-" * 78)
    print("Video :", video_path)
    print("IMU   :", imu_path)

    # --------------------------------------------------------
    # Mission adapter
    # --------------------------------------------------------

    with MissionData(
        video_path=video_path,
        imu_path=imu_path,
    ) as mission:

        print()
        print("MISSION METADATA")
        print("-" * 78)

        print(
            "Resolution       :",
            f"{mission.width} x {mission.height}",
        )

        print(
            "Camera FPS       :",
            f"{mission.fps:.9f}",
        )

        print(
            "Camera frames    :",
            mission.frame_count,
        )

        print(
            "IMU samples      :",
            len(mission.imu),
        )

        print(
            "IMU rate         :",
            f"{mission.imu_rate_hz:.9f} Hz",
        )

        print(
            "Max sync error   :",
            f"{np.max(mission.sync_errors):.9f} sec",
        )

        # ----------------------------------------------------
        # Determine frame budget
        # ----------------------------------------------------

        if args.max_frames < 0:

            raise ValueError(
                "--max_frames must be >= 0."
            )

        if args.max_frames == 0:

            frame_limit = mission.frame_count

        else:

            frame_limit = min(
                args.max_frames,
                mission.frame_count,
            )

        # ----------------------------------------------------
        # Camera model
        # ----------------------------------------------------

        K = build_bootstrap_camera_matrix(
            width=mission.width,
            height=mission.height,
            horizontal_fov_deg=args.horizontal_fov,
        )

        print()
        print("CAMERA MODEL")
        print("-" * 78)

        print(
            "Horizontal FOV   :",
            f"{args.horizontal_fov:.6f} deg",
        )

        print(
            "fx               :",
            f"{K[0, 0]:.6f}",
        )

        print(
            "fy               :",
            f"{K[1, 1]:.6f}",
        )

        print(
            "cx               :",
            f"{K[0, 2]:.6f}",
        )

        print(
            "cy               :",
            f"{K[1, 2]:.6f}",
        )

        print(
            "Calibration      :",
            "BOOTSTRAP / TEMPORARY",
        )

        # ----------------------------------------------------
        # Rerun
        # ----------------------------------------------------

        rr_module = setup_rerun(
            args.log_images
        )

        # ----------------------------------------------------
        # MSCKF
        # ----------------------------------------------------

        print()
        print("INITIALIZING MSCKF / XFEAT")
        print("-" * 78)

        msckf, parameters = build_msckf(
            width=mission.width,
            height=mission.height,
            K=K,
            rr_module=rr_module,
        )

        print("MSCKF             : INITIALIZED")
        print("Feature extractor : INITIALIZED")
        print("Requested features:", parameters.number_of_extracted_features)
        print("Frames to process :", frame_limit)

        # ----------------------------------------------------
        # Output structures
        # ----------------------------------------------------

        mission_trajectory = []

        total_imu_measurements = 0
        total_camera_callbacks = 0

        processing_times = []

        # ----------------------------------------------------
        # Sensor processing loop
        # ----------------------------------------------------

        print()
        print("=" * 78)
        print("STARTING MISSION VIO")
        print("=" * 78)
        print()

        frame_iterator = mission.frames()

        progress = tqdm(
            total=frame_limit,
            desc="VIO frames",
            unit="frame",
        )

        try:

            for frame in frame_iterator:

                if frame.index >= frame_limit:
                    break

                loop_start = time.perf_counter()

                # ====================================================
                # IMU measurements accumulated since previous frame
                # ====================================================

                imu_interval = (
                    mission.imu_interval_for_frame(
                        frame.index
                    )
                )

                for row in imu_interval.itertuples(
                    index=False
                ):

                    imu_measurement = IMUMeasurement(
                        float(row.timestamp),

                        np.array(
                            [
                                float(row.wx),
                                float(row.wy),
                                float(row.wz),
                            ],
                            dtype=np.float64,
                        ),

                        np.array(
                            [
                                float(row.ax),
                                float(row.ay),
                                float(row.az),
                            ],
                            dtype=np.float64,
                        ),
                    )

                    msckf.imu_callback(
                        imu_measurement
                    )

                    total_imu_measurements += 1

                # ====================================================
                # Camera callback
                # ====================================================
                #
                # Important MSCKF lifecycle:
                #
                # First camera frame:
                #     first_measurement_arrived = True
                #
                # Subsequent IMU callback:
                #     buffered IMU initialization
                #
                # Subsequent camera frames:
                #     state augmentation + XFeat + MSCKF updates
                #
                # We therefore deliberately preserve the estimator's
                # own initialization logic instead of bypassing it.
                # ====================================================

                msckf.feature_callback(
                    frame.image
                )

                total_camera_callbacks += 1

                # ====================================================
                # Estimated pose AFTER camera callback
                # ====================================================

                position, rotation = (
                    extract_current_pose(msckf)
                )

                mission_trajectory.append(
                    make_trajectory_record(
                        frame_index=frame.index,
                        timestamp=frame.timestamp,
                        position=position,
                        rotation=rotation,

                        imu_initialized=(
                            msckf.state.imu.is_initialized
                        ),

                        camera_states=len(
                            msckf.state.cameras
                        ),

                        active_features=len(
                            msckf.features
                        ),

                        world_points=len(
                            msckf.estimated_world_points
                        ),
                    )
                )

                # ====================================================
                # Optional Rerun visualization
                # ====================================================

                if rr_module is not None:

                    try:

                        rr_module.set_time(
                            "mission_time",
                            duration=frame.timestamp,
                        )

                        rr_module.log(
                            "vio/imu_position",
                            rr_module.Points3D(
                                [position.tolist()],
                                radii=0.03,
                            ),
                        )

                        if args.log_images:

                            debug_image = (
                                msckf.composed_image
                                if msckf.composed_image
                                is not None
                                else msckf.current_image
                            )

                            if debug_image is not None:

                                rr_module.log(
                                    "camera/image",
                                    rr_module.Image(
                                        debug_image,
                                        color_model="bgr",
                                    ),
                                )

                    except Exception as exc:

                        # Visualization must never kill VIO.
                        if frame.index == 0:
                            print(
                                "\nRerun logging warning:",
                                exc,
                            )

                loop_end = time.perf_counter()

                processing_times.append(
                    loop_end - loop_start
                )

                progress.set_postfix(
                    {
                        "imu_init":
                            int(
                                msckf.state.imu.is_initialized
                            ),

                        "features":
                            len(msckf.features),

                        "points":
                            len(
                                msckf.estimated_world_points
                            ),
                    }
                )

                progress.update(1)

        finally:

            progress.close()

        # ----------------------------------------------------
        # Save Phase-B products
        # ----------------------------------------------------

        (
            trajectory_path,
            world_points_path,
            number_world_points,
        ) = save_outputs(
            output_dir=output_dir,
            trajectory=mission_trajectory,
            msckf=msckf,
        )

        # ----------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------

        trajectory_df = pd.DataFrame(
            mission_trajectory
        )

        initialized_frames = 0

        if (
            not trajectory_df.empty
            and "imu_initialized"
            in trajectory_df.columns
        ):

            initialized_frames = int(
                trajectory_df[
                    "imu_initialized"
                ].sum()
            )

        mean_processing_time = (
            float(np.mean(processing_times))
            if processing_times
            else float("nan")
        )

        mean_processing_fps = (
            1.0 / mean_processing_time
            if (
                np.isfinite(mean_processing_time)
                and mean_processing_time > 0
            )
            else float("nan")
        )

        # ----------------------------------------------------
        # Final report
        # ----------------------------------------------------

        print()
        print("=" * 78)
        print("PHASE B : EXECUTION REPORT")
        print("=" * 78)

        print()
        print("PROCESSING")
        print("-" * 78)

        print(
            "Camera frames processed :",
            len(mission_trajectory),
        )

        print(
            "Camera callbacks         :",
            total_camera_callbacks,
        )

        print(
            "IMU samples processed    :",
            total_imu_measurements,
        )

        print(
            "IMU initialized          :",
            msckf.state.imu.is_initialized,
        )

        print(
            "Initialized pose frames  :",
            initialized_frames,
        )

        print()
        print("MSCKF STATE")
        print("-" * 78)

        print(
            "Active camera states     :",
            len(msckf.state.cameras),
        )

        print(
            "Active features          :",
            len(msckf.features),
        )

        print(
            "Estimated world points   :",
            number_world_points,
        )

        print()
        print("PERFORMANCE")
        print("-" * 78)

        print(
            "Mean frame processing    :",
            f"{mean_processing_time:.6f} sec",
        )

        print(
            "Mean processing rate     :",
            f"{mean_processing_fps:.3f} FPS",
        )

        print()
        print("OUTPUT")
        print("-" * 78)

        print(
            "Trajectory               :",
            trajectory_path,
        )

        print(
            "World points              :",
            world_points_path,
        )

        print()
        print("IMPORTANT")
        print("-" * 78)

        print(
            "transforms_gt.csv was NOT used."
        )

        print(
            "Old dataset Parser was NOT used."
        )

        print(
            "PhotorealisticGenerator was NOT used."
        )

        print(
            "Camera images came directly from MP4."
        )

        print(
            "IMU came directly from mission CSV."
        )

        print(
            "Camera calibration is currently BOOTSTRAP."
        )

        print()
        print("=" * 78)

        if (
            msckf.state.imu.is_initialized
            and len(mission_trajectory) > 0
        ):

            print(
                "PHASE B PIPELINE EXECUTION : COMPLETE"
            )

        else:

            print(
                "PHASE B PIPELINE EXECUTION : "
                "CHECK REQUIRED"
            )

        print("=" * 78)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    run()