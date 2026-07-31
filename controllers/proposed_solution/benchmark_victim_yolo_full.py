import cv2
import time
import csv
from pathlib import Path

import torch
from ultralytics import YOLO


VIDEO = "dataset/SMEC2026/large_world/large_world_flyover.mp4"
MODELS = ["yolo11n.pt", "yolo11s.pt"]

MAX_FRAMES = None  # process all frames 

# Start relatively low because aerial/small humans may have lower confidence.
CONF = 0.15

# COCO class 0 = person
PERSON_CLASS = 0

OUTPUT_ROOT = Path("sim_logs/yolo_victim_benchmark_full")


def run_model(model_path):

    model_name = Path(model_path).stem
    output_dir = OUTPUT_ROOT / model_name
    image_dir = output_dir / "detections"

    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"BENCHMARK : {model_name}")
    print("=" * 80)

    model = YOLO(model_path)

    cap = cv2.VideoCapture(VIDEO)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video       : {VIDEO}")
    print(f"Resolution  : {width}x{height}")
    print(f"Video FPS   : {fps:.3f}")
    print(f"Video frames: {video_frames}")
    print(f"CUDA        : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    csv_path = output_dir / "detections.csv"

    rows = []

    frame_index = 0
    detected_frames = 0
    total_persons = 0

    inference_times = []

    while MAX_FRAMES is None or frame_index < MAX_FRAMES:

        ok, frame = cap.read()

        if not ok:
            break

        start = time.perf_counter()

        results = model.predict(
            source=frame,
            device=0,
            conf=CONF,
            classes=[PERSON_CLASS],
            verbose=False,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        inference_times.append(elapsed)

        result = results[0]

        frame_persons = 0

        if result.boxes is not None:

            for box in result.boxes:

                cls = int(box.cls[0].item())

                if cls != PERSON_CLASS:
                    continue

                confidence = float(box.conf[0].item())

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                # bbox centre
                u = (x1 + x2) / 2.0
                v = (y1 + y2) / 2.0

                rows.append({
                    "frame_index": frame_index,
                    "timestamp_s": frame_index / fps,
                    "class_id": cls,
                    "class_name": "person",
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "u": u,
                    "v": v,
                })

                frame_persons += 1
                total_persons += 1

                cv2.rectangle(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    2,
                )

                cv2.circle(
                    frame,
                    (int(u), int(v)),
                    4,
                    (0, 0, 255),
                    -1,
                )

                cv2.putText(
                    frame,
                    f"person {confidence:.2f}",
                    (int(x1), max(20, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        if frame_persons > 0:

            detected_frames += 1

            cv2.imwrite(
                str(image_dir / f"frame_{frame_index:06d}.jpg"),
                frame,
            )

        if frame_index % 20 == 0:

            print(
                f"frame={frame_index:4d} "
                f"persons={frame_persons:2d} "
                f"time={elapsed*1000:7.2f} ms"
            )

        frame_index += 1

    cap.release()

    with open(csv_path, "w", newline="") as f:

        fields = [
            "frame_index",
            "timestamp_s",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "u",
            "v",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    mean_time = sum(inference_times) / len(inference_times) if inference_times else float("nan")

    effective_fps = 1.0 / mean_time if inference_times and mean_time > 0 else 0.0

    peak_vram = 0.0

    if torch.cuda.is_available():

        peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

    print("\nRESULT")
    print("-" * 80)

    print(f"Frames processed     : {frame_index}")
    print(f"Detected frames      : {detected_frames}")
    print(f"Person detections    : {total_persons}")
    if rows:
        confs = [r["confidence"] for r in rows]
        frame_ids = [r["frame_index"] for r in rows]
        print(f"First detected frame : {min(frame_ids)}")
        print(f"Last detected frame  : {max(frame_ids)}")
        print(f"Mean confidence      : {sum(confs)/len(confs):.4f}")
        print(f"Max confidence       : {max(confs):.4f}")

    print(
        f"Mean inference       : "
        f"{mean_time*1000:.2f} ms/frame"
    )

    print(
        f"Effective throughput : "
        f"{effective_fps:.2f} FPS"
    )

    print(
        f"CUDA peak VRAM       : "
        f"{peak_vram:.1f} MiB"
    )

    print(f"CSV                   : {csv_path}")
    print(f"Detection images      : {image_dir}")

    return {
        "model": model_name,
        "frames": frame_index,
        "detected_frames": detected_frames,
        "detections": total_persons,
        "mean_ms": mean_time * 1000,
        "fps": effective_fps,
        "peak_vram_mb": peak_vram,
    }


def main():

    print("=" * 80)
    print("VICTIM DETECTOR — YOLO11 CUDA BENCHMARK")
    print("=" * 80)

    print("Torch :", torch.__version__)
    print("CUDA  :", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU   :", torch.cuda.get_device_name(0))

    summaries = []

    for model_path in MODELS:

        summaries.append(
            run_model(model_path)
        )

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)

    for x in summaries:

        print(
            f"{x['model']:10s} | "
            f"detection_frames={x['detected_frames']:4d} | "
            f"detections={x['detections']:4d} | "
            f"{x['mean_ms']:7.2f} ms | "
            f"{x['fps']:7.2f} FPS | "
            f"{x['peak_vram_mb']:7.1f} MiB"
        )


if __name__ == "__main__":
    main()