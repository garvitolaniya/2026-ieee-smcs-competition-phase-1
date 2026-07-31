# Requirements and compatibility audit

**Scope:** every Python file in this repository, including `main.py`, dataset
tools, XFeat demos/training/evaluation modules, and the vendored ALIKE code.
The audit is based on a static scan of every `import`/`from` statement, followed
by reconciliation against `pixi.toml` and its committed `pixi.lock`.

## Verdict

Use **Pixi**, not the old vendored pip requirements file, for the executable VIO
application. `pixi.lock` is the only complete, solver-verified dependency lock
in this repository. It locks a Linux x86-64, CPU-only, Python 3.11 environment.

The checked-in `.venv` is **not compatible** with that environment: it uses
Python 3.10.12 and does not contain the application packages. Do not treat it as
a verified runtime for this project.

## Exact locked runtime environment

These are the direct runtime packages selected by `pixi.lock`, not merely loose
lower bounds from `pixi.toml`.

| Import name used in code | Install/distribution name | Locked version | Used by |
|---|---|---:|---|
| Python | `python` / CPython | 3.11.14 | Whole project. |
| `numpy` | `numpy` | 2.3.3 | Whole numerical pipeline. |
| `pandas` | `pandas` | 2.3.3 | Parser and dataset generators. |
| `scipy` | `scipy` | 1.16.2 | Slerp, rotations, null space, chi-square tests. |
| `cv2` | `opencv` / `py-opencv` (conda) | 4.12.0 | Images and geometric helpers. |
| `torch` | `pytorch` | 2.8.0 CPU/MKL | XFeat inference. |
| `rerun` | `rerun-sdk` | 0.24.1 | Live VIO logging. |
| `matplotlib` | `matplotlib` | 3.10.7 | Final plots and visualization utility import. |
| `plotly` | `plotly` | 6.3.1 | `visualization_utils.py`, imported by `main.py`. |
| `IPython` | `ipython` | 9.6.0 | `visualization_utils.py`, imported by `main.py`. |
| `tqdm` | `tqdm` | 4.67.1 | Main/dataset progress loops. |
| `optuna` | `optuna` | 4.5.0 | Present in Pixi environment but not imported by the repository. |
| CPU selector | `cpuonly` | 2.0 | Constrains the lock to CPU PyTorch. |

The versions above are mutually solvable because they came from the committed
lock. In particular, the lock records NumPy constraints compatible with 2.3.3
for the selected SciPy, OpenCV, pandas, and PyTorch builds.

Install/run the verified core environment with:

```bash
pixi install
pixi run main
```

The lock’s declared platform is `linux-64`; it is not an exact lock for macOS,
Windows, ARM Linux, CUDA, or ROCm. Those need a separate solve and compatibility
test.

## Imports required to run `main.py`

All following third-party imports occur in the actual `main.py` import closure.
They must be installed before the script starts, even where a helper is not
eventually called, because `main.py` wildcard-imports its project modules.

| Project file | Third-party modules it imports | Requirement status |
|---|---|---|
| `main.py` | `numpy`, `pandas`, `rerun`, `cv2`, `scipy.stats`, `matplotlib.pyplot`, `tqdm` | Locked and compatible. |
| `src/msckf/MSCKF.py` | `rerun`, `scipy.linalg`, `scipy.stats` | Locked and compatible. |
| `src/msckf/FeatureExtractor.py` | `cv2`, `torch`, `numpy` | Locked and compatible. |
| `src/accelerated_features/modules/xfeat.py` | `numpy`, `torch`, `torch.nn.functional`, `tqdm` | Locked and compatible. |
| `src/accelerated_features/modules/model.py` | `torch`, `torch.nn`, `torch.nn.functional` | Locked and compatible. |
| `src/accelerated_features/modules/interpolator.py` | `torch`, `torch.nn`, `torch.nn.functional` | Locked and compatible. |
| `src/utils/geometry.py` | `numpy`, `scipy.spatial.transform` | Locked and compatible. |
| `src/utils/visualization_utils.py` | `numpy`, `matplotlib`, `IPython.display`, `plotly.graph_objs` | Locked and compatible. |
| `src/msckf/Camera.py`, `src/msckf/IMU.py` | `numpy` | Locked and compatible. |
| `dataset/tools/parser.py` | `pandas`, `numpy`, `tqdm` | Locked and compatible. |
| `dataset/tools/dataset_generators/photorealistic_generator.py` | `pandas`, `numpy`, `tqdm`, `scipy.spatial.transform` | Locked and compatible. |

### Project-local imports required by `main.py`

These are not packages to install from PyPI. They resolve from the repository
root, which Pixi adds to `PYTHONPATH` in `pixi.toml`:

```text
src.utils.geometry
src.utils.visualization_utils
src.msckf.IMU
src.msckf.MSCKF
src.msckf.Camera
src.msckf.FeatureExtractor
dataset.tools.parser
dataset.tools.dataset_generators.photorealistic_generator
modules.xfeat                    # resolved after FeatureExtractor adds src/accelerated_features to sys.path
modules.model
modules.interpolator
```

The XFeat weights required at runtime are already in the repository:
`src/accelerated_features/weights/xfeat.pt` and
`src/accelerated_features/weights/xfeat-lighterglue.pt`.

## Complete import inventory for every repository code area

The standard-library names below require no installation: `argparse`,
`collections`, `copy`, `dataclasses`, `glob`, `io`, `json`, `logging`, `math`,
`multiprocessing`, `os`, `pathlib`, `pdb`, `random`, `subprocess`, `sys`,
`tarfile`, `threading`, `time`, `typing`, `warnings`, and `zipfile`.

| Code area / files | Additional non-standard imports | Classification |
|---|---|---|
| Main VIO application and MSCKF (`main.py`, `src/msckf/**`, geometry, visualization) | NumPy, pandas, SciPy, OpenCV, PyTorch, Rerun, Matplotlib, Plotly, IPython, tqdm | **Core**; present in lock. |
| Photorealistic and synthetic dataset generators | NumPy, pandas, SciPy, OpenCV, Matplotlib, Plotly, IPython, tqdm | **Core or generated-data support**; present in lock. |
| XFeat inference/demo (`modules/xfeat.py`, model, interpolator, examples, realtime demo, hubconf) | NumPy, PyTorch, OpenCV, tqdm; optional `kornia` for LightGlue matching | **Inference**; base imports are locked; LightGlue is optional and missing. |
| XFeat LightGlue (`modules/lighterglue.py`) | `kornia.feature.lightglue`, PyTorch | **Optional**; `kornia` is missing from Pixi. |
| XFeat evaluation (`modules/eval/*.py`) | OpenCV, NumPy, PyTorch, tqdm, `poselib` | **Optional evaluation**; `poselib` missing from Pixi. |
| XFeat training/augmentation (`modules/training/**`, `modules/dataset/**`) | PyTorch, OpenCV, NumPy, Matplotlib, `torchvision`, `kornia`, `h5py`, `gdown`, TensorBoard | **Optional training/data**; several packages missing. |
| Vendored ALIKE (`third_party/ALIKE/**`, wrapper, hseq) | PyTorch, OpenCV, NumPy, `torchvision`, `kornia`; optional `thop` only inside profiling blocks | **Optional third-party code**; `torchvision`/`kornia` missing. |

## Missing requirements for non-core code

These packages are imported by a repository file but are not declared in the
root Pixi environment. They are not required for the `main.py` XFeat/MSCKF
runtime unless noted otherwise.

| Package/import | Code that needs it | Core-run impact | Version status and action |
|---|---|---|---|
| `kornia` | LightGlue, augmentation, ALIKE wrapper | Optional: `XFeat.match_lighterglue()` raises a clear error without it; ordinary `XFeat.match()` works. | Vendor requirements pin `kornia==0.7.2`; it is not lock-verified against PyTorch 2.8 here. Add it to Pixi and solve/test before claiming full compatibility. |
| `torchvision` | ALIKE and training augmentation | No impact on `main.py`. | **Must match torch 2.8.0 with torchvision 0.23.0**; this pair is published by PyTorch. [PyTorch version matrix](https://pytorch.org/get-started/previous-versions/) |
| `poselib` | `modules/eval/megadepth1500.py`, selected ScanNet mode | No impact on `main.py`. | Root metadata has no pin. Pin only after solving it for Python 3.11/Linux and running the evaluator. |
| `h5py` | MegaDepth depth data loader | No impact on `main.py`. | Root metadata has no pin. Required only with HDF5 MegaDepth depth files. |
| `gdown` | Dataset downloader | No impact on `main.py`. | Root metadata has no pin. Required only to download provided datasets. |
| TensorBoard package (`tensorboard`) | `torch.utils.tensorboard.SummaryWriter` in training | No impact on `main.py`. | Root metadata has no pin. Add before training; PyTorch alone does not guarantee the TensorBoard package. |
| `thop` | Optional profiling code inside ALIKE methods | No impact unless profiling methods run. | No root pin. It is not needed to import/run the default VIO pipeline. |

`alike`, `alnet`, and `soft_detect` are local files under
`src/accelerated_features/third_party/ALIKE`; they are not separately installed
PyPI distributions. They require the ALIKE directory to be on `sys.path`, as
the wrappers/demos arrange.

## Compatibility findings and flags

### PASS — core VIO dependency set

The pinned Pixi core is internally compatible on its declared platform. It is
also compatible with the repository’s used APIs: NumPy/SciPy linear algebra,
OpenCV `cv2`, pandas CSV access, Rerun logging, and XFeat’s PyTorch operations.
Rerun 0.24.1 supplies Python 3.9+ wheels, so Python 3.11 is supported. [Rerun
0.24.1 package metadata](https://pypi.org/project/rerun-sdk/0.24.1/)

### PASS — PyTorch/Torchvision pair when optional code is enabled

If ALIKE or XFeat training code is enabled, use exactly `pytorch==2.8.0` with
`torchvision==0.23.0`; PyTorch documents this pairing. Do **not** use the
vendored `torchvision~=0.9.0` with PyTorch 2.8. [Official pairing](https://pytorch.org/get-started/previous-versions/)

### FLAG — conflicting `src/accelerated_features/requirements.txt`

This vendor file must not be installed into the root Pixi environment as-is:

| Vendor requirement | Conflict with root lock |
|---|---|
| `numpy~=1.19.5` | Root lock uses NumPy 2.3.3. |
| `torch~=1.8.0` | Root lock uses PyTorch 2.8.0. |
| `torchvision~=0.9.0` | Correct match for PyTorch 2.8 is torchvision 0.23.0. |
| `opencv-python~=4.5.1.48` | Root lock uses OpenCV 4.12.0. |
| `opencv-contrib-python-headless==4.10.0.84` plus `opencv-python~=4.5.1.48` | Two conflicting `cv2` providers in one pip environment. |

Treat that file as upstream historical guidance for the vendored XFeat project,
not as the installation manifest for this repository.

### FLAG — no full-repository compatibility proof yet

The core runtime is lock-verified, but the optional evaluation/training/ALIKE
groups are **not** represented in the lock. They cannot honestly be declared
fully compatible until their missing requirements are added and a fresh Pixi
solve plus import/smoke test is run. This is a dependency-metadata gap, not an
observed failure of `main.py`.

### FLAG — platform and accelerator scope

The lock is Linux x86-64 and includes `cpuonly`. It intentionally does not test
GPU execution, CUDA toolkits, Apple Silicon, Windows, or ARM Linux. A CUDA
environment must remove `cpuonly`, select the appropriate PyTorch build, and
then retest inference. PyTorch’s documented 2.8 wheel options include CPU,
CUDA 12.6/12.8/12.9, and ROCm variants. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)

## What to import in your own code

For code that constructs and runs the VIO pipeline, use explicit imports rather
than copying the wildcard imports in `main.py`:

```python
import cv2
import numpy as np
import pandas as pd
import rerun as rr
from scipy.stats import chi2

from dataset.tools.parser import Parser
from dataset.tools.dataset_generators.photorealistic_generator import PhotorealisticGenerator
from src.msckf.FeatureExtractor import CameraMeasurement
from src.msckf.IMU import IMUMeasurement
from src.msckf.MSCKF import MSCKF, MSCKFParameters
from src.utils.geometry import Isometry3D, R2euler
```

`FeatureExtractor` internally loads XFeat when an `MSCKF` is created. You do not
need to import `modules.xfeat` yourself for ordinary VIO use.

## Recommended validation commands

Run these in the repository root after `pixi install`:

```bash
pixi run verify-installation
pixi run test-imports
pixi run main --source synthetic --sequence P001 --max_frames 10
```

The last command still requires that the corresponding synthetic dataset files
exist under `data/synthetic/P001`. It validates runtime imports, not dataset
availability. For a non-synthetic source, the camera images and trajectory file
described in the README are additionally required.
