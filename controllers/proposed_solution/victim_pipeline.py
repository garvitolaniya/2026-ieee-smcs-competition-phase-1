from __future__ import annotations

from pathlib import Path
import argparse
import math

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

DEFAULT_VIDEO = ROOT / "dataset/SMEC2026/large_world/large_world_flyover.mp4"
DEFAULT_DETECTIONS = ROOT / "sim_logs/yolo_victim_benchmark_full/yolo11s/detections.csv"
DEFAULT_TRACKS = ROOT / "sim_logs/victim_tracking/victim_tracks_raw.csv"
DEFAULT_TRAJECTORY = ROOT / "sim_logs/vio_trajectory.csv"
DEFAULT_OUTPUT = ROOT / "sim_logs/victim_geometry"

FOV_DEG = 60.0

# Same static camera transform used by main_integrated_gpu.py
R_W_C_STATIC = np.array([
    [0.0,  0.0,  1.0],
    [-1.0, 0.0,  0.0],
    [0.0, -1.0,  0.0],
], dtype=float)

T_W_C_STATIC = np.zeros(3, dtype=float)


def args():
    p = argparse.ArgumentParser()

    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p.add_argument("--detections", type=Path, default=DEFAULT_DETECTIONS)
    p.add_argument("--tracks", type=Path, default=DEFAULT_TRACKS)
    p.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    p.add_argument("--horizontal_fov", type=float, default=FOV_DEG)

    # Diagnostic defaults only. We will NOT treat these as final competition gates yet.
    p.add_argument("--min_observations", type=int, default=5)
    p.add_argument("--sample_step", type=int, default=3)
    p.add_argument("--max_views", type=int, default=60)

    return p.parse_args()


def camera_matrix(width, height, horizontal_fov):
    fx = width / (2.0 * np.tan(np.deg2rad(horizontal_fov) / 2.0))

    return np.array([
        [fx, 0.0, width / 2.0],
        [0.0, fx, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def rotation_from_row(row):
    return np.array([
        [row.r00, row.r01, row.r02],
        [row.r10, row.r11, row.r12],
        [row.r20, row.r21, row.r22],
    ], dtype=float)


def normalize(v):
    n = np.linalg.norm(v)

    if n < 1e-12:
        return None

    return v / n


def camera_pose_from_imu(row):
    """
    Existing pipeline convention:

        T_W_Ci = T_W_Ii * T_I_C

    Initial/static T_W_I is identity, therefore the static T_W_C supplied
    to MSCKF is also T_I_C for this configuration.

    R_W_Ci = R_W_Ii @ R_I_C
    p_W_Ci = p_W_Ii + R_W_Ii @ t_I_C

    Static camera translation is zero in main_integrated_gpu.py.
    """

    R_W_I = rotation_from_row(row)

    p_W_I = np.array([
        row.x,
        row.y,
        row.z,
    ], dtype=float)

    R_I_C = R_W_C_STATIC
    t_I_C = T_W_C_STATIC

    R_W_C = R_W_I @ R_I_C
    p_W_C = p_W_I + R_W_I @ t_I_C

    return R_W_C, p_W_C


def pixel_to_camera_ray(u, v, K):
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    ray = np.array([
        (u - cx) / fx,
        (v - cy) / fy,
        1.0,
    ], dtype=float)

    return normalize(ray)


def world_ray(u, v, K, trajectory_row):
    ray_C = pixel_to_camera_ray(u, v, K)

    if ray_C is None:
        return None, None

    R_W_C, camera_center = camera_pose_from_imu(trajectory_row)

    ray_W = normalize(R_W_C @ ray_C)

    return camera_center, ray_W


def triangulate_rays(origins, directions, weights=None):
    """
    Least-squares closest point to multiple 3-D rays.

    For ray:
        X = C + lambda*d

    Minimise orthogonal distance to all rays.
    """

    origins = np.asarray(origins, dtype=float)
    directions = np.asarray(directions, dtype=float)

    n = len(origins)

    if n < 2:
        return None

    if weights is None:
        weights = np.ones(n, dtype=float)

    A = np.zeros((3, 3), dtype=float)
    b = np.zeros(3, dtype=float)

    I = np.eye(3)

    for C, d, w in zip(origins, directions, weights):
        d = normalize(d)

        if d is None:
            continue

        P = I - np.outer(d, d)

        A += w * P
        b += w * (P @ C)

    if np.linalg.matrix_rank(A) < 3:
        return None

    try:
        X = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        X = np.linalg.lstsq(A, b, rcond=None)[0]

    return X


def ray_residual(X, C, d):
    q = X - C

    return float(np.linalg.norm(q - np.dot(q, d) * d))


def positive_depth(X, C, d):
    return float(np.dot(X - C, d))


def reprojection_error(X, row, K, u_obs, v_obs):
    R_W_C, C_W = camera_pose_from_imu(row)

    # World -> Camera
    X_C = R_W_C.T @ (X - C_W)

    if X_C[2] <= 1e-9:
        return np.inf

    uv = K @ X_C

    u = uv[0] / uv[2]
    v = uv[1] / uv[2]

    return float(
        np.hypot(
            u - u_obs,
            v - v_obs,
        )
    )


def max_baseline(origins):
    if len(origins) < 2:
        return 0.0

    origins = np.asarray(origins)

    best = 0.0

    for i in range(len(origins)):
        d = np.linalg.norm(origins[i + 1:] - origins[i], axis=1)

        if len(d):
            best = max(best, float(d.max()))

    return best


def parallax_statistics(directions):
    if len(directions) < 2:
        return 0.0, 0.0

    directions = np.asarray(directions)

    angles = []

    for i in range(len(directions)):
        for j in range(i + 1, len(directions)):
            c = np.clip(
                np.dot(directions[i], directions[j]),
                -1.0,
                1.0,
            )

            angles.append(
                math.degrees(math.acos(c))
            )

    if not angles:
        return 0.0, 0.0

    return float(np.median(angles)), float(np.max(angles))


def robust_triangulation(origins, directions, confidences):
    """
    First triangulation -> residual analysis -> robust re-fit.

    This deliberately does not impose final acceptance thresholds yet.
    """

    X0 = triangulate_rays(
        origins,
        directions,
        confidences,
    )

    if X0 is None:
        return None, np.zeros(len(origins), dtype=bool)

    residuals = np.array([
        ray_residual(X0, C, d)
        for C, d in zip(origins, directions)
    ])

    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med))

    if mad < 1e-9:
        threshold = max(med * 2.0, 1e-4)
    else:
        threshold = med + 3.5 * 1.4826 * mad

    inliers = residuals <= threshold

    if inliers.sum() < 2:
        return X0, np.ones(len(origins), dtype=bool)

    X = triangulate_rays(
        np.asarray(origins)[inliers],
        np.asarray(directions)[inliers],
        np.asarray(confidences)[inliers],
    )

    if X is None:
        X = X0

    return X, inliers


def choose_track_views(track, sample_step, max_views):
    track = track.sort_values("frame_index").copy()

    # one observation per frame: strongest detection
    track = (
        track.sort_values("confidence", ascending=False)
        .drop_duplicates("frame_index")
        .sort_values("frame_index")
    )

    if sample_step > 1:
        selected = track.iloc[::sample_step].copy()
    else:
        selected = track.copy()

    # Always retain first/last observation
    if len(track):
        selected = pd.concat([
            selected,
            track.iloc[[0]],
            track.iloc[[-1]],
        ]).drop_duplicates("frame_index").sort_values("frame_index")

    if len(selected) > max_views:
        idx = np.linspace(
            0,
            len(selected) - 1,
            max_views,
        ).round().astype(int)

        selected = selected.iloc[np.unique(idx)]

    return selected


def main():
    a = args()

    a.output.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("VICTIM MULTI-VIEW GEOMETRY PIPELINE")
    print("=" * 90)

    print("Video      :", a.video)
    print("Tracks     :", a.tracks)
    print("Trajectory :", a.trajectory)
    print("Output     :", a.output)

    cap = cv2.VideoCapture(str(a.video))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {a.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    K = camera_matrix(
        width,
        height,
        a.horizontal_fov,
    )

    print()
    print("IMAGE GEOMETRY")
    print("-" * 90)
    print(f"Resolution : {width}x{height}")
    print(f"FOV        : {a.horizontal_fov:.6f} deg")
    print(f"fx         : {K[0,0]:.6f}")
    print(f"fy         : {K[1,1]:.6f}")
    print(f"cx         : {K[0,2]:.6f}")
    print(f"cy         : {K[1,2]:.6f}")

    tracks = pd.read_csv(a.tracks)
    traj = pd.read_csv(a.trajectory)

    required_track_columns = {
        "track_id",
        "frame_index",
        "confidence",
        "u",
        "v",
    }

    missing = required_track_columns - set(tracks.columns)

    if missing:
        raise RuntimeError(
            f"Track CSV missing columns: {sorted(missing)}"
        )

    traj = traj.drop_duplicates("frame_index")
    traj_by_frame = {
        int(r.frame_index): r
        for r in traj.itertuples(index=False)
    }

    print()
    print("INPUT")
    print("-" * 90)
    print("Track observations :", len(tracks))
    print("Raw tracks         :", tracks.track_id.nunique())
    print("Trajectory poses   :", len(traj))

    summary_rows = []
    observation_rows = []

    track_ids = sorted(tracks.track_id.unique())

    for number, track_id in enumerate(track_ids, start=1):
        g = tracks[tracks.track_id == track_id]

        selected = choose_track_views(
            g,
            a.sample_step,
            a.max_views,
        )

        origins = []
        directions = []
        confidences = []
        valid_rows = []

        for det in selected.itertuples(index=False):
            fi = int(det.frame_index)

            if fi not in traj_by_frame:
                continue

            pose = traj_by_frame[fi]

            C, d = world_ray(
                float(det.u),
                float(det.v),
                K,
                pose,
            )

            if C is None or d is None:
                continue

            origins.append(C)
            directions.append(d)
            confidences.append(
                max(float(det.confidence), 1e-3)
            )

            valid_rows.append((det, pose))

        if len(origins) < max(2, a.min_observations):
            summary_rows.append({
                "track_id": track_id,
                "raw_observations": len(g),
                "views_used": len(origins),
                "status": "INSUFFICIENT_VIEWS",
            })

            continue

        origins = np.asarray(origins)
        directions = np.asarray(directions)
        confidences = np.asarray(confidences)

        X, robust_inliers = robust_triangulation(
            origins,
            directions,
            confidences,
        )

        if X is None:
            summary_rows.append({
                "track_id": track_id,
                "raw_observations": len(g),
                "views_used": len(origins),
                "status": "TRIANGULATION_FAILED",
            })

            continue

        ray_errors = np.array([
            ray_residual(X, C, d)
            for C, d in zip(origins, directions)
        ])

        depths = np.array([
            positive_depth(X, C, d)
            for C, d in zip(origins, directions)
        ])

        reproj = []

        for (det, pose) in valid_rows:
            reproj.append(
                reprojection_error(
                    X,
                    pose,
                    K,
                    float(det.u),
                    float(det.v),
                )
            )

        reproj = np.asarray(reproj)

        finite_reproj = reproj[np.isfinite(reproj)]

        median_parallax, max_parallax = (
            parallax_statistics(directions)
        )

        baseline = max_baseline(origins)

        positive_ratio = float(
            np.mean(depths > 0.0)
        )

        if len(finite_reproj):
            median_reprojection = float(
                np.median(finite_reproj)
            )

            p95_reprojection = float(
                np.percentile(finite_reproj, 95)
            )
        else:
            median_reprojection = np.inf
            p95_reprojection = np.inf

        summary_rows.append({
            "track_id": int(track_id),

            "raw_observations": int(len(g)),
            "views_used": int(len(origins)),
            "robust_inliers": int(robust_inliers.sum()),

            "first_frame": int(g.frame_index.min()),
            "last_frame": int(g.frame_index.max()),

            "mean_confidence": float(g.confidence.mean()),
            "max_confidence": float(g.confidence.max()),

            "victim_x": float(X[0]),
            "victim_y": float(X[1]),
            "victim_z": float(X[2]),

            "max_camera_baseline": baseline,

            "median_parallax_deg": median_parallax,
            "max_parallax_deg": max_parallax,

            "positive_depth_ratio": positive_ratio,

            "median_ray_residual": float(
                np.median(ray_errors)
            ),

            "p95_ray_residual": float(
                np.percentile(ray_errors, 95)
            ),

            "median_reprojection_px":
                median_reprojection,

            "p95_reprojection_px":
                p95_reprojection,

            # Diagnostic only. No physical victim acceptance yet.
            "status": "TRIANGULATED",
        })

        for i, ((det, pose), C, d) in enumerate(
            zip(valid_rows, origins, directions)
        ):
            observation_rows.append({
                "track_id": int(track_id),
                "frame_index": int(det.frame_index),

                "confidence": float(det.confidence),

                "u": float(det.u),
                "v": float(det.v),

                "camera_x": float(C[0]),
                "camera_y": float(C[1]),
                "camera_z": float(C[2]),

                "ray_x": float(d[0]),
                "ray_y": float(d[1]),
                "ray_z": float(d[2]),

                "victim_x": float(X[0]),
                "victim_y": float(X[1]),
                "victim_z": float(X[2]),

                "positive_depth":
                    float(depths[i]),

                "ray_residual":
                    float(ray_errors[i]),

                "reprojection_error_px":
                    float(reproj[i]),

                "robust_inlier":
                    bool(robust_inliers[i]),
            })

        print(
            f"[{number:3d}/{len(track_ids):3d}] "
            f"track={int(track_id):4d} "
            f"obs={len(g):4d} "
            f"views={len(origins):3d} "
            f"XYZ=({X[0]:8.3f},"
            f"{X[1]:8.3f},"
            f"{X[2]:8.3f}) "
            f"baseline={baseline:7.3f} "
            f"parallax={max_parallax:7.2f}deg "
            f"reproj={median_reprojection:8.2f}px"
        )

    summary = pd.DataFrame(summary_rows)
    observations = pd.DataFrame(observation_rows)

    summary_path = (
        a.output /
        "victim_track_geometry.csv"
    )

    observations_path = (
        a.output /
        "triangulated_observations.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    observations.to_csv(
        observations_path,
        index=False,
    )

    print()
    print("=" * 90)
    print("GEOMETRY RESULT")
    print("=" * 90)

    print("Tracks evaluated :", len(summary))

    if len(summary):
        triangulated = summary[
            summary.status == "TRIANGULATED"
        ]

        print(
            "Triangulated     :",
            len(triangulated),
        )

        print(
            "Not triangulated :",
            len(summary) - len(triangulated),
        )

        if len(triangulated):
            cols = [
                "track_id",
                "raw_observations",
                "views_used",
                "robust_inliers",
                "victim_x",
                "victim_y",
                "victim_z",
                "max_camera_baseline",
                "median_parallax_deg",
                "max_parallax_deg",
                "positive_depth_ratio",
                "median_ray_residual",
                "median_reprojection_px",
            ]

            print()
            print("TOP TRIANGULATED TRACKS")
            print("-" * 90)

            print(
                triangulated
                .sort_values(
                    [
                        "raw_observations",
                        "mean_confidence",
                    ],
                    ascending=False,
                )[cols]
                .head(30)
                .to_string(index=False)
            )

    print()
    print("OUTPUT")
    print("-" * 90)
    print("Geometry     :", summary_path)
    print("Observations :", observations_path)

    print()
    print(
        "NO TRACK HAS BEEN DECLARED A PHYSICAL "
        "VICTIM YET."
    )

    print(
        "Next step: inspect geometry distributions, "
        "then select validation gates and merge "
        "duplicate 3-D victim tracks."
    )

    print("=" * 90)


if __name__ == "__main__":
    main()