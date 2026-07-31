import math
from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path(
    "sim_logs/yolo_victim_benchmark_full/"
    "yolo11s/detections.csv"
)

OUTPUT_DIR = Path("sim_logs/victim_tracking")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "victim_tracks_raw.csv"
SUMMARY = OUTPUT_DIR / "victim_track_summary.csv"


# ---------------------------------------------------------
# TRACKING PARAMETERS
# ---------------------------------------------------------

MAX_GAP = 3

# Association gates.
MIN_IOU = 0.05

# Centre movement relative to bbox diagonal.
MAX_NORMALIZED_MOTION = 2.0

# Prevent absurd size jumps.
MAX_AREA_RATIO = 4.0

# Keep low-confidence detections for temporal evidence.
MIN_CONF = 0.15


def iou(a, b):

    xx1 = max(a["x1"], b["x1"])
    yy1 = max(a["y1"], b["y1"])
    xx2 = min(a["x2"], b["x2"])
    yy2 = min(a["y2"], b["y2"])

    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)

    inter = w * h

    area_a = max(
        1.0,
        (a["x2"] - a["x1"]) *
        (a["y2"] - a["y1"])
    )

    area_b = max(
        1.0,
        (b["x2"] - b["x1"]) *
        (b["y2"] - b["y1"])
    )

    return inter / (area_a + area_b - inter + 1e-9)


def bbox_area(x):

    return max(
        1.0,
        (x["x2"] - x["x1"]) *
        (x["y2"] - x["y1"])
    )


def centre_distance(a, b):

    return math.hypot(
        a["u"] - b["u"],
        a["v"] - b["v"]
    )


def bbox_diagonal(x):

    return max(
        1.0,
        math.hypot(
            x["x2"] - x["x1"],
            x["y2"] - x["y1"]
        )
    )


def association_score(previous, current):

    overlap = iou(previous, current)

    distance = centre_distance(previous, current)

    scale = max(
        bbox_diagonal(previous),
        bbox_diagonal(current)
    )

    normalized_motion = distance / scale

    a1 = bbox_area(previous)
    a2 = bbox_area(current)

    area_ratio = max(a1, a2) / min(a1, a2)

    # Hard rejection.
    if area_ratio > MAX_AREA_RATIO:
        return None

    # Accept if either spatial overlap exists OR
    # centre movement is plausible.
    if (
        overlap < MIN_IOU
        and normalized_motion > MAX_NORMALIZED_MOTION
    ):
        return None

    # Larger = better.
    score = (
        2.0 * overlap
        + 1.0 / (1.0 + normalized_motion)
        + 0.25 / area_ratio
    )

    return score


def main():

    print("=" * 80)
    print("V1/V2 : YOLO11s TEMPORAL VICTIM TRACK BUILDER")
    print("=" * 80)

    d = pd.read_csv(INPUT)

    d = d[d["confidence"] >= MIN_CONF].copy()

    d = d.sort_values(
        ["frame_index", "confidence"],
        ascending=[True, False]
    ).reset_index(drop=True)

    print("Input detections :", len(d))
    print(
        "Frame range      :",
        int(d.frame_index.min()),
        "->",
        int(d.frame_index.max())
    )

    tracks = {}
    next_track_id = 1

    output_rows = []

    for frame, frame_data in d.groupby(
        "frame_index",
        sort=True
    ):

        detections = frame_data.to_dict("records")

        # Tracks that could still receive a detection.
        candidates = []

        for tid, track in tracks.items():

            gap = frame - track["last_frame"]

            if 1 <= gap <= MAX_GAP:

                candidates.append(tid)

        possible_matches = []

        for di, det in enumerate(detections):

            for tid in candidates:

                previous = tracks[tid]["last_detection"]

                score = association_score(
                    previous,
                    det
                )

                if score is not None:

                    possible_matches.append(
                        (score, di, tid)
                    )

        # Greedy highest-score one-to-one matching.
        possible_matches.sort(
            key=lambda x: x[0],
            reverse=True
        )

        used_detections = set()
        used_tracks = set()

        matches = {}

        for score, di, tid in possible_matches:

            if di in used_detections:
                continue

            if tid in used_tracks:
                continue

            matches[di] = (tid, score)

            used_detections.add(di)
            used_tracks.add(tid)

        for di, det in enumerate(detections):

            if di in matches:

                tid, score = matches[di]

            else:

                tid = next_track_id
                next_track_id += 1

                score = np.nan

                tracks[tid] = {
                    "first_frame": frame,
                    "last_frame": frame,
                    "last_detection": det,
                    "count": 0,
                }

            track = tracks[tid]

            track["last_frame"] = frame
            track["last_detection"] = det
            track["count"] += 1

            row = dict(det)

            row["track_id"] = tid
            row["association_score"] = score

            output_rows.append(row)

    out = pd.DataFrame(output_rows)

    # -----------------------------------------------------
    # TRACK SUMMARY
    # -----------------------------------------------------

    summaries = []

    for tid, q in out.groupby("track_id"):

        q = q.sort_values("frame_index")

        first = int(q.frame_index.min())
        last = int(q.frame_index.max())

        summaries.append({
            "track_id": int(tid),

            "observations": len(q),

            "unique_frames":
                q.frame_index.nunique(),

            "first_frame": first,

            "last_frame": last,

            "frame_span":
                last - first + 1,

            "mean_confidence":
                q.confidence.mean(),

            "max_confidence":
                q.confidence.max(),

            "mean_u":
                q.u.mean(),

            "mean_v":
                q.v.mean(),
        })

    summary = pd.DataFrame(summaries)

    summary = summary.sort_values(
        ["observations", "mean_confidence"],
        ascending=[False, False]
    )

    out.to_csv(
        OUTPUT,
        index=False
    )

    summary.to_csv(
        SUMMARY,
        index=False
    )

    print("\n" + "=" * 80)
    print("TRACKING RESULT")
    print("=" * 80)

    print("Raw detections :", len(out))
    print("Tracks created :", len(summary))

    print("\nTRACK LENGTH DISTRIBUTION")

    for threshold in [
        1,
        2,
        3,
        5,
        10,
        20,
        50,
        100
    ]:

        n = (
            summary["observations"]
            >= threshold
        ).sum()

        print(
            f">= {threshold:3d} observations : "
            f"{n:4d} tracks"
        )

    print("\nTOP 30 TRACKS")
    print("-" * 80)

    print(
        summary.head(30).to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print("\nOUTPUT")
    print("Tracks  :", OUTPUT)
    print("Summary :", SUMMARY)

    print("\nNO TRACKS HAVE BEEN ACCEPTED AS PHYSICAL VICTIMS YET.")
    print(
        "Next stage = VIO motion + "
        "multi-view geometric validation."
    )


if __name__ == "__main__":
    main()