# Dependency Audit

## Root Entry Point

`main_integrated_gpu_victims.py`

Audit date: July 31, 2026

Project root audited: `Monocular-Visual-Inertial-MSCKF/`

Working environment used for verification: `Monocular-Visual-Inertial-MSCKF/.venv/bin/python` (Python 3.11.14)

## Traversal Method

1. Started at `main_integrated_gpu_victims.py` and followed the default `main()` path:
   `run_vio -> evidence_grid -> world_model -> free_space -> occupancy -> e1 -> e2 -> e3 -> e4 -> e5 -> validate_final -> run_victim_pipeline`.
2. Resolved all direct local imports from the root file:
   `prepare_mission_data.py`, `src/msckf/IMU.py`, `src/msckf/MSCKF.py`, `src/utils/geometry.py`.
3. Recursively inspected top-level imports of every reachable local module.
4. Followed dynamic local module loads in `_load_local_module()`:
   `build_victim_tracks.py` and `victim_pipeline.py`.
5. Followed the XFeat chain used by `src/msckf/FeatureExtractor.py`:
   `src/accelerated_features/modules/xfeat.py -> model.py -> interpolator.py`.
6. Stopped recursion at repository-local leaves once no additional reachable local modules remained.
7. Verified package names and working versions against the project venv, then ran non-destructive runtime checks:
   full pipeline import, XFeat weight loading, YOLO weight loading, ArUco capability checks, torchvision NMS import, and a small CPU-only YOLO prediction.

Assumptions used:

- The audited target is the full default pipeline rooted at `main_integrated_gpu_victims.py`, not the reduced `--vio_only` or `--skip_victims` variants.
- Optional branches were still classified when present in reachable files, but only packages required by the default full pipeline were added to `requirements.txt`.

Explicit exclusions from the final requirements:

- `src/accelerated_features/modules/lighterglue.py` and `kornia`:
  only used by the optional `XFeat.match_lighterglue()` path, never called by the audited root pipeline.
- `src/accelerated_features/third_party/alike_wrapper.py` and `alike`:
  not imported by the audited root pipeline.
- training, eval, demo, benchmark, and analysis scripts outside the default runtime path.

## Reachable Local Modules

| Path | Imported by / loaded by | Important imports | Purpose | Runtime contribution |
| --- | --- | --- | --- | --- |
| `main_integrated_gpu_victims.py` | root entry | `cv2`, `numpy`, `pandas`, `tqdm`, `torch`, local MSCKF/data modules, dynamic `ultralytics` | end-to-end mission pipeline | direct |
| `prepare_mission_data.py` | `main_integrated_gpu_victims.py` | `cv2`, `numpy`, `pandas` | validates and streams MP4 + IMU CSV mission inputs | direct |
| `src/utils/geometry.py` | root, `IMU.py`, `Camera.py`, `MSCKF.py`, `FeatureExtractor.py`, `visualization_utils.py` | `numpy`, `scipy.spatial.transform` | rigid transforms, rotations, line geometry, inverse-depth helpers | direct |
| `src/msckf/IMU.py` | root, `MSCKF.py` | `numpy`, `src.utils.geometry` | IMU state, initialization, propagation | direct |
| `src/msckf/Camera.py` | `FeatureExtractor.py`, `MSCKF.py` | `numpy`, `src.utils.geometry` | camera projection, inverse projection, Jacobians | direct |
| `src/msckf/FeatureExtractor.py` | `MSCKF.py` | `cv2`, `torch`, `numpy`, `modules.xfeat` | XFeat-backed feature extraction and matching | direct |
| `src/msckf/MSCKF.py` | root | `scipy.linalg`, `scipy.stats`, `rerun`, local MSCKF/utils modules | VIO core, camera-state augmentation, feature update/gating | direct |
| `src/utils/visualization_utils.py` | `MSCKF.py` | `matplotlib`, `IPython.display`, `plotly`, `numpy` | plotting and visualization helpers | indirect but import-time mandatory |
| `src/accelerated_features/modules/xfeat.py` | `FeatureExtractor.py` | `torch`, `torch.nn.functional`, `numpy`, `tqdm`, local model/interpolator | XFeat inference wrapper, keypoint extraction, descriptor matching | direct |
| `src/accelerated_features/modules/model.py` | `modules/xfeat.py` | `torch`, `torch.nn`, `torch.nn.functional` | XFeat neural network definition | direct |
| `src/accelerated_features/modules/interpolator.py` | `modules/xfeat.py` | `torch`, `torch.nn`, `torch.nn.functional` | sparse descriptor interpolation helper | direct |
| `build_victim_tracks.py` | `_load_local_module()` in `run_victim_tracking()` | `numpy`, `pandas` | temporal victim track association heuristics/constants | direct |
| `victim_pipeline.py` | `_load_local_module()` in `run_victim_geometry()` | `cv2`, `numpy`, `pandas` | multi-view geometry, triangulation, reprojection, view selection | direct |

Notes:

- `src/utils/visualization_utils.py` is never called explicitly by the root script, but `src/msckf/MSCKF.py` imports it unconditionally. Its third-party imports are therefore hard import-time requirements.
- `main_integrated_gpu_victims.py` makes `rerun` look optional in `rerun(enabled)`, but `src/msckf/MSCKF.py` imports `rerun` at module import time. `rerun-sdk` is therefore required for the audited code to import successfully.

## Third-Party Dependency Table

| Package | Imported As | Used By | Purpose | Version | Version Rationale | Required/Optional | CPU/GPU relevance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `numpy` | `numpy`, `np` | root, mission loader, MSCKF, geometry, XFeat, victim modules | arrays, numerics, transforms, raster logic, triangulation | `2.4.6` | exact working version in project venv | required | CPU and GPU-adjacent tensor staging |
| `pandas` | `pandas`, `pd` | root, mission loader, victim modules | CSV IO, tabular mission/victim outputs | `3.0.5` | exact working version in project venv | required | CPU |
| `scipy` | `scipy.spatial.transform`, `scipy.linalg`, `scipy.stats` | `geometry.py`, `MSCKF.py` | rotations, null-space projection, chi-square gating | `1.17.1` | exact working version in project venv | required | CPU |
| `opencv-python` | `cv2` | root, mission loader, feature extractor, victim pipeline | video IO, ArUco, morphology, image writing, PnP | `5.0.0.93` | exact working version in project venv; verified to expose `cv2.aruco`; `ximgproc` absent and fallback path works | required | CPU; no CUDA path used by repo |
| `tqdm` | `tqdm`, `import tqdm` | root, `modules/xfeat.py` | progress bars; XFeat module import also requires it | `4.70.0` | exact working version in project venv | required | CPU |
| `torch` | `torch` | root, feature extractor, XFeat modules, Ultralytics runtime | XFeat inference, CUDA detection, YOLO backend | `2.13.0+cu126` | exact working CUDA build in project venv | required | primary GPU dependency |
| `torchvision` | runtime dependency of Ultralytics; verified via `torchvision.ops.nms` | victim YOLO predict path | torchvision ops/NMS compatibility for Ultralytics | `0.28.0+cu126` | exact working version paired with `torch==2.13.0+cu126` in project venv | required | GPU-relevant when CUDA available |
| `ultralytics` | `from ultralytics import YOLO` | `run_victim_yolo()` | YOLO11s loading and person detection | `8.4.113` | exact working version in project venv; YOLO weight load and CPU prediction verified | required | CPU or GPU, depending on `torch.cuda.is_available()` |
| `matplotlib` | `matplotlib.pyplot`, `matplotlib.patches` | `visualization_utils.py` | imported by visualization helper module | `3.11.1` | exact working version in project venv | required | CPU |
| `ipython` | `IPython.display` | `visualization_utils.py` | imported by visualization helper module | `9.15.0` | exact working version in project venv | required | CPU |
| `plotly` | `plotly.graph_objs` | `visualization_utils.py` | imported by visualization helper module | `6.9.0` | exact working version in project venv | required | CPU |
| `rerun-sdk` | `rerun` | `MSCKF.py` | import-time dependency for logging hooks | `0.35.0` | exact working version in project venv | required | CPU |
| `kornia` | imported lazily inside `XFeat.match_lighterglue()` | optional LightGlue matching path only | optional feature-matching enhancement | not installed | not used by the audited root pipeline; omitted from requirements | optional | GPU-capable but unused |

Packages intentionally not added:

- `Pillow`, `PyYAML`, `requests`, and similar Ultralytics transitives are not imported by repository code and will be installed automatically as transitive dependencies of `ultralytics`.
- `opencv-contrib-python` was not chosen because the working venv contains `opencv-python==5.0.0.93`, `cv2.version.contrib == False`, and yet `cv2.aruco` is present. See `NEEDS_VERIFICATION` below.

## Standard-Library Dependencies

Reachable standard-library imports:

- `argparse`
- `csv`
- `dataclasses`
- `importlib.util`
- `math`
- `os`
- `pathlib`
- `sys`
- `time`
- `typing`
- `__future__`

These were not added to `requirements.txt`.

## Optional Dependencies

1. `kornia`

   Required only if `src/accelerated_features/modules/xfeat.py:132-146` uses `match_lighterglue()`.
   The audited root pipeline never calls this method.

2. `cv2.ximgproc.thinning` capability

   `main_integrated_gpu_victims.py:569-580` uses `cv2.ximgproc.thinning` only when present.
   The verified working environment does not provide `cv2.ximgproc`, and the built-in morphological fallback is used instead.

3. ArUco authority is runtime-optional

   `main_integrated_gpu_victims.py:275-465` uses `cv2.aruco` when available to try marker-authoritative E2 alignment.
   If ArUco is unavailable, the pipeline can still continue with provisional alignment unless `--strict_e2` is set.

4. Variant-only optionality from CLI flags

   `--vio_only` skips the entire world-model, raster, and victim pipeline.
   `--skip_victims` skips Ultralytics/YOLO and all victim stages.

## CUDA / GPU Dependency Chain

Primary chain:

`main_integrated_gpu_victims.py`
-> `run_vio()`
-> `configure_xfeat_cuda()`
-> `MSCKF.feature_extractor`
-> `FeatureExtractor.xfeat`
-> `XFeatModel`
-> `torch`
-> CUDA runtime if `torch.cuda.is_available()`

Victim detection chain:

`main_integrated_gpu_victims.py`
-> `run_victim_yolo()`
-> `ultralytics.YOLO`
-> `torch`
-> `torchvision` ops/NMS
-> CUDA runtime if `torch.cuda.is_available()`

Observed compatibility in the project venv:

- `torch==2.13.0+cu126`
- `torchvision==0.28.0+cu126`
- `torch.version.cuda == "12.6"`
- `ultralytics==8.4.113`
- XFeat weights loaded successfully from the bundled local file.
- YOLO11s weights loaded successfully from the bundled local file.
- `torchvision.ops.nms` imported and ran successfully.

Observed host limitation on July 31, 2026:

- `torch.cuda.is_available()` returned `False`.
- This machine does not currently expose a usable CUDA device to the audited venv.
- The installed build is CUDA-enabled, but actual GPU execution remains `NEEDS_VERIFICATION` on the target runtime host.

Official PyTorch installation references used for the CUDA 12.6 wheel guidance:

- https://docs.pytorch.org/get-started/previous-versions/
- https://download.pytorch.org/whl/cu126/torch/
- https://download.pytorch.org/whl/cu126/torchvision/

## Non-Python/System Dependencies

1. NVIDIA GPU

   Needed only for actual GPU acceleration in XFeat and YOLO.
   The pipeline falls back to CPU if CUDA is unavailable.

2. NVIDIA driver / compatible CUDA userspace runtime

   Needed for `torch==2.13.0+cu126` to execute on GPU.
   Not installable from `requirements.txt`.

3. OpenCV video I/O backend and codecs

   `cv2.VideoCapture()` is used for mission video, E2 marker scanning, YOLO victim detection, and victim geometry sizing.
   There is no direct `ffmpeg` CLI dependency in reachable repo code, but an OpenCV build capable of decoding MP4 is required.

4. Writable filesystem paths

   The pipeline creates output directories and writes CSV/PNG/NPY artifacts extensively under the chosen output directory.

## Runtime Model/Weight Dependencies

| Asset path | Loading function | Calling node | Bundled locally? | If missing |
| --- | --- | --- | --- | --- |
| `dataset/SMEC2026/small_world/small_world_flyover.mp4` | `cv2.VideoCapture()` | `MissionData.__init__()`, `_scan_marker_reference_frames()`, `run_victim_yolo()`, `run_victim_geometry()` | yes | `FileNotFoundError` or `RuntimeError` when video cannot be opened |
| `dataset/SMEC2026/small_world/small_world_flyover.csv` | `pd.read_csv()` | `MissionData.__init__()` | yes | `FileNotFoundError` or validation failure |
| `src/accelerated_features/weights/xfeat.pt` | `torch.load()` then `load_state_dict()` | `XFeat.__init__()` | yes | model load failure at feature-extractor construction |
| `yolo11s.pt` | `YOLO(str(model_path))` | `run_victim_yolo()` | yes | explicit `FileNotFoundError` |
| `src/accelerated_features/weights/xfeat-lighterglue.pt` | `torch.load()` | optional `LighterGlue.__init__()` | yes | optional path only; root pipeline does not require it |

## Reproducible Installation Procedure

Recommended clean setup:

```bash
cd /home/garvit/SMCS2026/temp\&tests/Monocular-Visual-Inertial-MSCKF
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Why the `requirements.txt` format is special:

- It includes `--extra-index-url https://download.pytorch.org/whl/cu126`.
- That is needed so `torch==2.13.0+cu126` and `torchvision==0.28.0+cu126` resolve to the CUDA 12.6 wheels instead of silently downgrading to a CPU-only stack.

If wheel resolution changes in the future, use the explicit official PyTorch command first:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
  torch==2.13.0+cu126 torchvision==0.28.0+cu126
python -m pip install numpy==2.4.6 pandas==3.0.5 scipy==1.17.1 \
  opencv-python==5.0.0.93 tqdm==4.70.0 ultralytics==8.4.113 \
  matplotlib==3.11.1 ipython==9.15.0 plotly==6.9.0 rerun-sdk==0.35.0
```

CPU-only fallback, if GPU acceleration is not needed:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.13.0+cpu torchvision==0.28.0+cpu
python -m pip install numpy==2.4.6 pandas==3.0.5 scipy==1.17.1 \
  opencv-python==5.0.0.93 tqdm==4.70.0 ultralytics==8.4.113 \
  matplotlib==3.11.1 ipython==9.15.0 plotly==6.9.0 rerun-sdk==0.35.0
```

`NEEDS_VERIFICATION`: the CPU-only fallback was inferred from the PyTorch wheel scheme and not exercised in this audit.

## Verification Commands

Run from the project root after activating `.venv`:

```bash
python -c "import numpy,pandas,cv2,scipy,torch,torchvision,tqdm,ultralytics,matplotlib,plotly,IPython; import rerun; print('core imports OK')"

python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

python -c "import torch; assert not torch.cuda.is_available() or float((torch.tensor([1.0,2.0], device='cuda')**2).sum().item())==5.0; print('CUDA tensor check OK or skipped')"

python -c "from torchvision.ops import nms; import torch; boxes=torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]]); scores=torch.tensor([0.9,0.8]); print(nms(boxes,scores,0.5).tolist())"

MPLCONFIGDIR=/tmp/mpl python -c "import sys; sys.path[:0]=['.','src','src/accelerated_features']; from src.msckf.FeatureExtractor import FeatureExtractor; fx=FeatureExtractor(); print(type(fx.xfeat).__name__)"

python -c "from ultralytics import YOLO; import numpy as np; m=YOLO('yolo11s.pt'); r=m.predict(source=np.zeros((128,128,3),dtype=np.uint8), device='cpu', conf=0.15, classes=[0], verbose=False)[0]; print(0 if r.boxes is None else len(r.boxes))"

python -c "import cv2; print(hasattr(cv2,'aruco'), hasattr(cv2,'ximgproc'), hasattr(cv2,'SOLVEPNP_IPPE_SQUARE'))"

MPLCONFIGDIR=/tmp/mpl python -c "import sys; sys.path[:0]=['.','src','src/accelerated_features']; import main_integrated_gpu_victims as m; print(m.__file__)"
```

## Dependency Coverage

- reachable local Python files inspected: `13`
- third-party distributions identified for the full default pipeline: `12 required + 1 optional`
- optional dependencies / capabilities identified: `4`
- system/runtime dependencies identified: `8` total
  - `4` platform/system dependencies
  - `4` mandatory runtime data/model assets
- unresolved dependencies / issues: `2`
  - `NEEDS_VERIFICATION`: `opencv-python==5.0.0.93` in the working venv exposes `cv2.aruco` even though `cv2.version.contrib == False`; re-check this capability in a clean-room reinstall.
  - `NEEDS_VERIFICATION`: the audited host on July 31, 2026 had no usable CUDA device, so actual GPU execution was not exercised even though the CUDA wheel set is installed.

## Final Requirements Verdict

The audited `requirements.txt` contains only justified third-party dependencies required by the full default pipeline rooted at `main_integrated_gpu_victims.py`.

Notably excluded:

- standard-library modules
- repository-local modules
- unrelated packages from the workspace root `requirements.txt`
- optional `kornia` / LightGlue dependencies
- unrelated benchmark, demo, training, and analysis script dependencies
