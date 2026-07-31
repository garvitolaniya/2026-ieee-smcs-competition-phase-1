from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import pandas as pd


# ============================================================
# Data contracts
# ============================================================

@dataclass(frozen=True)
class CameraFrame:
    index: int
    timestamp: float
    image: np.ndarray


@dataclass(frozen=True)
class MissionMetadata:
    video_path: Path
    imu_path: Path

    width: int
    height: int
    fps: float
    frame_count: int

    imu_count: int
    imu_rate_hz: float

    start_time: float
    end_time: float


# ============================================================
# Mission data adapter
# ============================================================

class MissionData:
    """
    Competition input adapter.

    Input:
        MP4 camera stream
        CSV IMU stream

    Output contract:
        IMU dataframe:
            timestamp, ax, ay, az, wx, wy, wz

        Camera stream:
            CameraFrame(index, timestamp, image)

    This layer performs NO VIO and NO mapping.
    """

    REQUIRED_IMU_COLUMNS = (
        "timestamp",
        "acc_x",
        "acc_y",
        "acc_z",
        "w_x",
        "w_y",
        "w_z",
    )

    def __init__(
        self,
        video_path: str | Path,
        imu_path: str | Path,
        sync_tolerance: Optional[float] = None,
    ):
        self.video_path = Path(video_path)
        self.imu_path = Path(imu_path)

        self._validate_files()

        self._cap = cv2.VideoCapture(str(self.video_path))

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {self.video_path}"
            )

        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.frame_count = int(
            self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        self.width = int(
            self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        self.height = int(
            self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        self._validate_video_metadata()

        # ----------------------------------------------------
        # Load and normalize IMU
        # ----------------------------------------------------

        raw_imu = pd.read_csv(self.imu_path)

        self._validate_raw_imu(raw_imu)

        self.imu = self._normalize_imu(raw_imu)

        self._validate_normalized_imu()

        # ----------------------------------------------------
        # Construct camera timeline
        # ----------------------------------------------------

        self.camera_timestamps = (
            np.arange(self.frame_count, dtype=np.float64)
            / self.fps
        )

        self.imu_timestamps = self.imu[
            "timestamp"
        ].to_numpy(dtype=np.float64)

        # ----------------------------------------------------
        # Normalize mission time origin
        #
        # We treat first camera frame as t=0.
        # Current competition CSV has first row at 0.016 s,
        # but Stage 2C confirmed row/frame association is
        # intended to start at zero.
        # ----------------------------------------------------

        self.imu_timestamps = (
            self.imu_timestamps
            - self.imu_timestamps[0]
        )

        self.imu.loc[:, "timestamp"] = self.imu_timestamps

        # ----------------------------------------------------
        # IMU rate
        # ----------------------------------------------------

        if len(self.imu_timestamps) < 2:
            raise ValueError(
                "At least two IMU samples are required."
            )

        imu_dt = np.diff(self.imu_timestamps)

        self.imu_rate_hz = float(
            1.0 / np.median(imu_dt)
        )

        # ----------------------------------------------------
        # Synchronization tolerance
        # ----------------------------------------------------

        if sync_tolerance is None:
            camera_period = 1.0 / self.fps
            imu_period = 1.0 / self.imu_rate_hz

            self.sync_tolerance = max(
                camera_period,
                imu_period,
            ) * 0.55
        else:
            self.sync_tolerance = float(sync_tolerance)

        if self.sync_tolerance <= 0:
            raise ValueError(
                "sync_tolerance must be > 0."
            )

        # ----------------------------------------------------
        # Build camera -> nearest IMU association
        # ----------------------------------------------------

        (
            self.camera_to_imu,
            self.sync_errors,
        ) = self._build_temporal_association()

        self._validate_temporal_association()

        self.metadata = MissionMetadata(
            video_path=self.video_path,
            imu_path=self.imu_path,
            width=self.width,
            height=self.height,
            fps=self.fps,
            frame_count=self.frame_count,
            imu_count=len(self.imu),
            imu_rate_hz=self.imu_rate_hz,
            start_time=0.0,
            end_time=float(
                min(
                    self.camera_timestamps[-1],
                    self.imu_timestamps[-1],
                )
            ),
        )

    # ========================================================
    # Validation
    # ========================================================

    def _validate_files(self) -> None:
        if not self.video_path.is_file():
            raise FileNotFoundError(
                f"Video does not exist: {self.video_path}"
            )

        if not self.imu_path.is_file():
            raise FileNotFoundError(
                f"IMU CSV does not exist: {self.imu_path}"
            )

    def _validate_video_metadata(self) -> None:
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(
                f"Invalid video FPS: {self.fps}"
            )

        if self.frame_count <= 0:
            raise ValueError(
                f"Invalid frame count: {self.frame_count}"
            )

        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                "Invalid video dimensions: "
                f"{self.width}x{self.height}"
            )

    def _validate_raw_imu(
        self,
        imu: pd.DataFrame,
    ) -> None:

        missing = [
            column
            for column in self.REQUIRED_IMU_COLUMNS
            if column not in imu.columns
        ]

        if missing:
            raise ValueError(
                "Missing required IMU columns: "
                + ", ".join(missing)
            )

        if len(imu) < 2:
            raise ValueError(
                "IMU CSV contains fewer than two samples."
            )

    @staticmethod
    def _normalize_imu(
        imu: pd.DataFrame,
    ) -> pd.DataFrame:

        normalized = pd.DataFrame(
            {
                "timestamp": pd.to_numeric(
                    imu["timestamp"],
                    errors="raise",
                ),
                "ax": pd.to_numeric(
                    imu["acc_x"],
                    errors="raise",
                ),
                "ay": pd.to_numeric(
                    imu["acc_y"],
                    errors="raise",
                ),
                "az": pd.to_numeric(
                    imu["acc_z"],
                    errors="raise",
                ),
                "wx": pd.to_numeric(
                    imu["w_x"],
                    errors="raise",
                ),
                "wy": pd.to_numeric(
                    imu["w_y"],
                    errors="raise",
                ),
                "wz": pd.to_numeric(
                    imu["w_z"],
                    errors="raise",
                ),
            }
        )

        return normalized.reset_index(drop=True)

    def _validate_normalized_imu(self) -> None:

        values = self.imu[
            ["timestamp", "ax", "ay", "az", "wx", "wy", "wz"]
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                "IMU contains NaN or infinite values."
            )

        timestamps = values[:, 0]

        dt = np.diff(timestamps)

        if np.any(dt <= 0):
            bad = np.where(dt <= 0)[0]

            raise ValueError(
                "IMU timestamps are not strictly monotonic. "
                f"First invalid index: {int(bad[0])}"
            )

    # ========================================================
    # Temporal association
    # ========================================================

    def _build_temporal_association(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:

        camera_times = self.camera_timestamps
        imu_times = self.imu_timestamps

        right = np.searchsorted(
            imu_times,
            camera_times,
            side="left",
        )

        right = np.clip(
            right,
            0,
            len(imu_times) - 1,
        )

        left = np.clip(
            right - 1,
            0,
            len(imu_times) - 1,
        )

        left_error = np.abs(
            camera_times - imu_times[left]
        )

        right_error = np.abs(
            camera_times - imu_times[right]
        )

        choose_right = right_error < left_error

        indices = np.where(
            choose_right,
            right,
            left,
        )

        errors = np.abs(
            camera_times - imu_times[indices]
        )

        return (
            indices.astype(np.int64),
            errors.astype(np.float64),
        )

    def _validate_temporal_association(self) -> None:

        max_error = float(
            np.max(self.sync_errors)
        )

        if max_error > self.sync_tolerance:
            worst = int(
                np.argmax(self.sync_errors)
            )

            raise ValueError(
                "Camera/IMU synchronization failed.\n"
                f"Worst camera frame : {worst}\n"
                f"Camera timestamp   : "
                f"{self.camera_timestamps[worst]:.9f}\n"
                f"Nearest IMU index  : "
                f"{self.camera_to_imu[worst]}\n"
                f"Synchronization error: "
                f"{max_error:.9f} sec\n"
                f"Allowed tolerance  : "
                f"{self.sync_tolerance:.9f} sec"
            )

    # ========================================================
    # Camera access
    # ========================================================

    def reset_camera(self) -> None:
        self._cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            0,
        )

    def frames(
        self,
    ) -> Iterator[CameraFrame]:

        self.reset_camera()

        index = 0

        while index < self.frame_count:

            ok, image = self._cap.read()

            if not ok:
                raise RuntimeError(
                    "Video decoding failed at "
                    f"frame {index}."
                )

            if image is None:
                raise RuntimeError(
                    f"Decoded frame {index} is None."
                )

            yield CameraFrame(
                index=index,
                timestamp=float(
                    self.camera_timestamps[index]
                ),
                image=image,
            )

            index += 1

    # ========================================================
    # Association access
    # ========================================================

    def imu_for_frame(
        self,
        frame_index: int,
    ) -> pd.Series:

        if not 0 <= frame_index < self.frame_count:
            raise IndexError(
                f"Invalid frame index: {frame_index}"
            )

        imu_index = int(
            self.camera_to_imu[frame_index]
        )

        return self.imu.iloc[imu_index]

    def imu_interval_for_frame(
        self,
        frame_index: int,
    ) -> pd.DataFrame:
        """
        Return IMU measurements accumulated since the
        previous camera frame.

        This is the interface Phase B will use instead of
        assuming camera rate == IMU rate.
        """

        if not 0 <= frame_index < self.frame_count:
            raise IndexError(
                f"Invalid frame index: {frame_index}"
            )

        current_time = self.camera_timestamps[
            frame_index
        ]

        if frame_index == 0:
            previous_time = -np.inf
        else:
            previous_time = self.camera_timestamps[
                frame_index - 1
            ]

        mask = (
            (self.imu_timestamps > previous_time)
            & (self.imu_timestamps <= current_time)
        )

        return self.imu.loc[mask].reset_index(
            drop=True
        )

    # ========================================================
    # Diagnostics
    # ========================================================

    def summary(self) -> dict:

        return {
            "video": str(self.video_path),
            "imu": str(self.imu_path),

            "resolution": (
                self.width,
                self.height,
            ),

            "fps": self.fps,
            "frames": self.frame_count,

            "imu_samples": len(self.imu),
            "imu_rate_hz": self.imu_rate_hz,

            "mean_sync_error_sec": float(
                np.mean(self.sync_errors)
            ),

            "median_sync_error_sec": float(
                np.median(self.sync_errors)
            ),

            "max_sync_error_sec": float(
                np.max(self.sync_errors)
            ),

            "sync_tolerance_sec":
                self.sync_tolerance,
        }

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self) -> "MissionData":
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ============================================================
# Standalone Phase-A verification
# ============================================================

if __name__ == "__main__":

    VIDEO = (
        "dataset/SMEC2026/small_world/"
        "small_world_flyover.mp4"
    )

    IMU = (
        "dataset/SMEC2026/small_world/"
        "small_world_flyover.csv"
    )

    print("=" * 72)
    print("PHASE A : MISSION INPUT ADAPTER")
    print("=" * 72)

    with MissionData(
        video_path=VIDEO,
        imu_path=IMU,
    ) as mission:

        info = mission.summary()

        print("\nVIDEO")
        print("-" * 72)
        print(
            "Resolution       :",
            f"{mission.width} x {mission.height}",
        )
        print(
            "FPS              :",
            f"{mission.fps:.9f}",
        )
        print(
            "Frame count      :",
            mission.frame_count,
        )

        print("\nIMU")
        print("-" * 72)
        print(
            "Samples          :",
            len(mission.imu),
        )
        print(
            "Estimated rate   :",
            f"{mission.imu_rate_hz:.9f} Hz",
        )
        print(
            "Columns          :",
            list(mission.imu.columns),
        )

        print("\nTEMPORAL ASSOCIATION")
        print("-" * 72)
        print(
            "Mean error       :",
            f"{info['mean_sync_error_sec']:.9f} sec",
        )
        print(
            "Median error     :",
            f"{info['median_sync_error_sec']:.9f} sec",
        )
        print(
            "Maximum error    :",
            f"{info['max_sync_error_sec']:.9f} sec",
        )
        print(
            "Tolerance        :",
            f"{info['sync_tolerance_sec']:.9f} sec",
        )

        print("\nFIRST 10 ASSOCIATIONS")
        print("-" * 72)

        print(
            "Frame | Camera Time  | IMU Row | "
            "IMU Time     | Error"
        )

        print("-" * 72)

        for frame_index in range(
            min(10, mission.frame_count)
        ):
            imu_index = int(
                mission.camera_to_imu[frame_index]
            )

            camera_time = float(
                mission.camera_timestamps[
                    frame_index
                ]
            )

            imu_time = float(
                mission.imu_timestamps[
                    imu_index
                ]
            )

            error = float(
                mission.sync_errors[
                    frame_index
                ]
            )

            print(
                f"{frame_index:5d} | "
                f"{camera_time:12.9f} | "
                f"{imu_index:7d} | "
                f"{imu_time:12.9f} | "
                f"{error:.9f}"
            )

        print("\nFRAME DECODING")
        print("-" * 72)

        frame_iterator = mission.frames()

        first_frame = next(frame_iterator)

        print(
            "Frame index      :",
            first_frame.index,
        )
        print(
            "Timestamp        :",
            f"{first_frame.timestamp:.9f}",
        )
        print(
            "Shape            :",
            first_frame.image.shape,
        )
        print(
            "dtype            :",
            first_frame.image.dtype,
        )
        print(
            "Finite           :",
            bool(
                np.isfinite(
                    first_frame.image
                ).all()
            ),
        )

        first_imu = mission.imu_for_frame(0)

        print("\nFIRST ASSOCIATED IMU")
        print("-" * 72)

        print(first_imu.to_string())

        interval = mission.imu_interval_for_frame(0)

        print(
            "\nIMU samples for first frame:",
            len(interval),
        )

        print("\n" + "=" * 72)
        print("PHASE A : PASS")
        print("=" * 72)