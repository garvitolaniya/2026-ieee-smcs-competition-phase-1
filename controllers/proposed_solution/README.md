# Monocular Visual-Inertial MSCKF Flyover Pipeline

This repository contains a monocular visual-inertial pipeline built around:

- MSCKF-based visual-inertial odometry
- XFeat-based feature extraction and matching
- world-model / wall-map generation from flyover video + IMU
- optional victim detection, tracking, triangulation, and export

The current practical entrypoint for the full flyover workflow is:

`flyover_analysis_script.py`

This README is written against the repository as it exists now, not just the older thesis-era `main.py` workflow.

## What This README Covers

This guide walks through:

1. installing the environment
2. establishing the correct runtime connections
3. verifying the setup
4. running `flyover_analysis_script.py`
5. finding the generated flyover analysis outputs
6. understanding the companion analysis docs

## Important Companion Docs

Two repository docs are especially important for this pipeline:

- [REQUIREMENTS_ANALYSIS.md](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/REQUIREMENTS_ANALYSIS.md)
- [DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md)

What they are for:

- `REQUIREMENTS_ANALYSIS.md` is the dependency audit. It explains which Python packages are actually required by the current full pipeline, what is optional, and why.
- `DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md` is the top-down execution and data-flow map of the full pipeline. It shows how the script moves from MP4 + IMU input to `map.png` and `victim_estimates.csv`.

Note:

- the file is `REQUIREMENTS_ANALYSIS.md`
- not `requirements_analysis.d`

## Current Pipeline Entry Point

The flyover script runs the full end-to-end mission pipeline:

- Phase B: VIO with MSCKF + XFeat
- Phase C4/C5/C6: evidence grid, structural world model, free-space model
- Phase D3: occupancy estimation
- Phase E1/E2/E3/E4/E5: geometry diagnostics, frame alignment, wall semantics, wall centerline, final raster map
- Validator: final map contract checks
- Phase V1/V2/V3/V4/V5/V6/V7: victim detection, tracking, triangulation, validation, merge, and export

Primary outputs:

- `map.png`
- `victim_estimates.csv`

It also writes many diagnostics under the chosen output directory.

## Repository Layout You Will Use

The files you will touch most often are:

- [flyover_analysis_script.py](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/flyover_analysis_script.py)
- [requirements.txt](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/requirements.txt)
- [dataset/SMEC2026/small_world/small_world_flyover.mp4](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/dataset/SMEC2026/small_world/small_world_flyover.mp4)
- [dataset/SMEC2026/small_world/small_world_flyover.csv](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/dataset/SMEC2026/small_world/small_world_flyover.csv)
- [yolo11s.pt](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/yolo11s.pt)

Also relevant:

- `src/accelerated_features/weights/xfeat.pt`
- `pixi.toml`

## Environment Setup

### Recommended Setup

The most reliable setup for the current flyover pipeline is a local Python virtual environment using `requirements.txt`.

From the repository root:

```bash
cd /home/garvit/SMCS2026/temp\&tests/Monocular-Visual-Inertial-MSCKF
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Why this is the recommended path:

- `requirements.txt` matches the currently audited flyover pipeline
- it includes the PyTorch extra index needed for the pinned torch wheels
- it matches the dependency guidance in `REQUIREMENTS_ANALYSIS.md`

### What `requirements.txt` Installs

The current full flyover pipeline requires these core packages:

- `numpy`
- `pandas`
- `scipy`
- `opencv-python`
- `tqdm`
- `torch`
- `torchvision`
- `ultralytics`
- `matplotlib`
- `ipython`
- `plotly`
- `rerun-sdk`

The repo’s dependency audit explains why each one is present.

### Optional Pixi Note

This repository still has a [pixi.toml](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/pixi.toml), but it is centered on the older `main.py` task:

```toml
[tasks]
main = "python main.py"
```

That means:

- Pixi can still be useful for environment management
- but the current flyover workflow is not wired to a Pixi task by default
- for the current full flyover pipeline, use `python flyover_analysis_script.py ...`

If you still prefer Pixi:

```bash
cd /home/garvit/SMCS2026/temp\&tests/Monocular-Visual-Inertial-MSCKF
pixi install
pixi shell
python -m pip install -r requirements.txt
```

The extra `pip install -r requirements.txt` step matters because the current audited flyover stack is described by `requirements.txt`, not by the older `main.py`-oriented task wiring.

## Establishing the Correct Runtime Connections

For this repository, “correct connections” means making sure the runtime can see:

- the input video
- the input IMU CSV
- the XFeat model weights
- the YOLO weights
- the local `src` modules

### 1. Run From the Repository Root

Always run commands from:

`/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF`

Why:

- the script expects relative paths like `dataset/...`
- the bundled YOLO and XFeat assets live under the repo root
- output paths are easier to predict from there

### 2. Input Data Must Exist

The default built-in inputs are:

- `dataset/SMEC2026/small_world/small_world_flyover.mp4`
- `dataset/SMEC2026/small_world/small_world_flyover.csv`

The flyover script already defaults to those paths if you do not override them.

### 3. Bundled Weights Must Exist

These files are part of the current runtime path:

- `yolo11s.pt`
- `src/accelerated_features/weights/xfeat.pt`

If either is missing, the flyover pipeline will fail during model loading.

### 4. Local Python Module Path

You do not need to manually export `PYTHONPATH` just to run `flyover_analysis_script.py`.

The script already injects:

- repo root
- `src`
- `src/accelerated_features`

into `sys.path` at runtime.

### 5. GPU vs CPU

The script supports both:

- CUDA acceleration when `torch.cuda.is_available()` is `True`
- CPU fallback when no CUDA device is available

What changes with GPU:

- XFeat modules can be moved onto CUDA
- YOLO can run on CUDA
- runtime is usually much faster

What stays valid on CPU:

- the pipeline still runs
- outputs still generate
- it may just be slower

### 6. ArUco / E2 Alignment

The E2 alignment phase tries to use `cv2.aruco` when available.

If ArUco support is missing:

- the pipeline can still continue
- but E2 may remain provisional instead of marker-authoritative

This behavior is documented in both analysis files.

## Verify the Environment Before Running the Full Pipeline

After activation, run these quick checks from the repo root.

### Core Imports

```bash
python -c "import numpy,pandas,cv2,scipy,torch,torchvision,tqdm,ultralytics,matplotlib,plotly,IPython; import rerun; print('core imports OK')"
```

### Torch / CUDA Status

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### XFeat Import and Weight Load

```bash
MPLCONFIGDIR=/tmp/mpl python -c "import sys; sys.path[:0]=['.','src','src/accelerated_features']; from src.msckf.FeatureExtractor import FeatureExtractor; fx=FeatureExtractor(); print(type(fx.xfeat).__name__)"
```

### YOLO Weight Load

```bash
python -c "from ultralytics import YOLO; m=YOLO('yolo11s.pt'); print('YOLO load OK')"
```

### ArUco / OpenCV Capability Check

```bash
python -c "import cv2; print('aruco', hasattr(cv2,'aruco')); print('ximgproc', hasattr(cv2,'ximgproc')); print('solvepnp_ippe_square', hasattr(cv2,'SOLVEPNP_IPPE_SQUARE'))"
```

## Run the Flyover Analysis

### Default Full Run

```bash
python flyover_analysis_script.py
```

That uses the default small-world mission:

- video: `dataset/SMEC2026/small_world/small_world_flyover.mp4`
- imu: `dataset/SMEC2026/small_world/small_world_flyover.csv`
- output: `sim_logs`

### Explicit Full Run

```bash
python flyover_analysis_script.py \
  --video dataset/SMEC2026/small_world/small_world_flyover.mp4 \
  --imu dataset/SMEC2026/small_world/small_world_flyover.csv \
  --output_dir output \
  --max_frames 0
```

### Large-World Example

```bash
python flyover_analysis_script.py \
  --video dataset/SMEC2026/large_world/large_world_flyover.mp4 \
  --imu dataset/SMEC2026/large_world/large_world_flyover.csv \
  --output_dir sim_logs/large_world_run \
  --max_frames 0
```

### Medium-World Example

```bash
python flyover_analysis_script.py \
  --video dataset/SMEC2026/med_world/medium_world_flyover.mp4 \
  --imu dataset/SMEC2026/med_world/medium_world_flyover.csv \
  --output_dir sim_logs/medium_world_run \
  --max_frames 0
```

## Useful Run Modes

### Run VIO Only

Stops after Phase B.

```bash
python flyover_analysis_script.py --vio_only
```

### Skip Victim Pipeline

Runs wall-map generation and validation only.

```bash
python flyover_analysis_script.py --skip_victims
```

### Limit Frames for Smoke Testing

```bash
python flyover_analysis_script.py --max_frames 200
```

### Enable Rerun Logging

```bash
python flyover_analysis_script.py --log_images
```

### Strict E2 Mode

Fails if marker-authoritative alignment cannot be established.

```bash
python flyover_analysis_script.py --strict_e2
```

## Key CLI Arguments

The most important flags are:

- `--video`
- `--imu`
- `--output_dir`
- `--max_frames`
- `--horizontal_fov`
- `--log_images`
- `--vio_only`
- `--aruco_stride`
- `--strict_e2`
- `--skip_victims`
- `--yolo_model`
- `--victim_conf`
- `--victim_sample_step`
- `--victim_max_views`
- `--victim_min_views`
- `--victim_min_inliers`
- `--victim_min_positive_depth`
- `--victim_max_reprojection_px`
- `--victim_min_parallax_deg`
- `--victim_merge_distance_m`

## What the Script Produces

If the full pipeline runs, look in your chosen output directory.

### Final Deliverables

- `map.png`
- `victim_estimates.csv`

### Core Intermediate Outputs

- `vio_trajectory.csv`
- `vio_world_points.csv`
- `final_png_validation.csv`

### Diagnostic Folders You Should Expect

- `c4_diagnostics/`
- `world_model/`
- `d2_occupancy_candidates/`
- `e2_frame/`
- `e3_walls/`
- `e4_wall_geometry/`
- `e5_final/`
- `victims/`

### Victim Subfolders

- `victims/v1_yolo11s/`
- `victims/v2_tracking/`
- `victims/v3_geometry/`
- `victims/v4_projection/`
- `victims/v5_validation/`
- `victims/v6_merge/`
- `victims/final_victim_overlay.png`

## How to Read the Results

### `map.png`

This is the final competition-format wall map:

- `600 x 600`
- binary black/white
- no victim overlay drawn into the file itself

### `victim_estimates.csv`

This is the final victim export.

Expected fields:

- `victim_id`
- `x_m`
- `y_m`
- `pixel_x`
- `pixel_y`
- `confidence`

### `final_victim_overlay.png`

This is only for human inspection.

- it shows victims drawn over the wall map
- it is not the competition wall-map file

## Execution Notes From the Deep Graph

From the verified execution graph:

- `map.png` is produced by copying the validated wall raster output, not by redrawing the whole map at the end
- victim coordinates are projected through the same `E2` transform and `E5` centering logic used by the wall map
- the final wall-map path and victim path share the same competition-frame alignment bridge

That is why these two docs matter together:

- `REQUIREMENTS_ANALYSIS.md` tells you what must be installed
- `DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md` tells you how data flows once it is installed

## Known Practical Caveats

### 1. Pixi Task Drift

The repo still advertises `pixi run main` in older material, but the current full flyover workflow you likely want is:

```bash
python flyover_analysis_script.py ...
```

### 2. Rerun Is Effectively Required for Import

Even though image logging looks optional at the root script level, the current MSCKF module imports `rerun` at module import time. That is why `rerun-sdk` is included in `requirements.txt`.

### 3. ArUco Authority Can Be Provisional

A technically valid final map can still be produced even if marker-authoritative E2 alignment is not achieved, unless you force strict mode with `--strict_e2`.

### 4. CUDA Is Optional

No GPU is required to run the code.

If CUDA is unavailable:

- XFeat falls back to CPU
- YOLO falls back to CPU
- runtime may be slower

### 5. Victim Geometry Caveat

The deep execution analysis identified a source-level mismatch in the victim reprojection helper call path. That matters for the victim branch more than the wall-map branch, and it is documented in:

- [DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md)

## Troubleshooting

### `ModuleNotFoundError` or import failure

Make sure you:

- activated `.venv`
- ran `pip install -r requirements.txt`
- are executing from the repo root

### `YOLO weight not found`

Check that:

- `yolo11s.pt` exists in the repo root
- your `--yolo_model` path is correct if overridden

### `Cannot open video`

Check:

- the `--video` path
- the file exists
- OpenCV can read MP4 on your system

### `IMU CSV does not exist` or validation failure

Check:

- the `--imu` path
- the CSV is present
- the file structure matches the expected mission IMU contract

### `No accepted landmarks` or `Insufficient VIO output`

This usually means the VIO branch did not accumulate enough usable feature geometry to continue. Try:

- a larger `--max_frames`
- checking input video quality
- checking that XFeat loaded correctly

### `Final PNG technical validation failed`

Inspect:

- `final_png_validation.csv`
- `e5_final/e5_raster_report.csv`
- the earlier world-model and wall-geometry diagnostics

## Recommended First Run

If you want one clean first run that exercises the current pipeline with the bundled small-world assets:

```bash
cd /home/garvit/SMCS2026/temp\&tests/Monocular-Visual-Inertial-MSCKF
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python flyover_analysis_script.py \
  --video dataset/SMEC2026/small_world/small_world_flyover.mp4 \
  --imu dataset/SMEC2026/small_world/small_world_flyover.csv \
  --output_dir sim_logs/readme_smoke \
  --max_frames 200 \
  --skip_victims
```

Then, once that works, run the full mission:

```bash
python flyover_analysis_script.py \
  --video dataset/SMEC2026/small_world/small_world_flyover.mp4 \
  --imu dataset/SMEC2026/small_world/small_world_flyover.csv \
  --output_dir sim_logs/readme_full \
  --max_frames 0
```

## Summary

If you only need the shortest correct path:

1. create and activate `.venv`
2. `pip install -r requirements.txt`
3. run from the repo root
4. execute `python flyover_analysis_script.py ...`
5. inspect `map.png`, `victim_estimates.csv`, and the diagnostics in the chosen output directory

For deeper understanding, use these alongside this README:

- [REQUIREMENTS_ANALYSIS.md](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/REQUIREMENTS_ANALYSIS.md)
- [DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md](/home/garvit/SMCS2026/temp&tests/Monocular-Visual-Inertial-MSCKF/DEEP_EXECUTION_GRAPH_main_integrated_gpu_victims.md)
