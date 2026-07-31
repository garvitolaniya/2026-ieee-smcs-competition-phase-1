# Runtime call graph: `main.py`

This is an execution graph, not a directory tree.  It follows the code evaluated by
`python main.py` (or `pixi run main`) and names the file that owns every project
call.  An arrow `A --> B` means that A directly invokes B.  Dashed arrows are
conditional paths.  Calls into NumPy, pandas, OpenCV, PyTorch, SciPy, Rerun and
Matplotlib are grouped as library calls; those packages' own internal call graphs
are intentionally outside this repository graph.

## Top-level execution

`main.py` has no `main()` function or `if __name__ == "__main__"` guard. Python
therefore executes every top-level statement in order as soon as the file is run.

```mermaid
flowchart TD
    A([python main.py]) --> B[main.py: execute imports and parse CLI]
    B --> C[Read data/source/camera_info.csv; construct K and T_W_C]
    C --> D{--save_results?}
    D -->|yes| E[Create experiment folder if absent; rr.init, rr.save, rr.spawn]
    D -->|no| F[rr.init spawn=True]
    E --> G[Register static Rerun plot series]
    F --> G
    G --> H{noise_level: high / mid / low}
    H --> I[Choose four IMU-noise parameters]
    I --> J{source != synthetic?}
    J -->|yes| K[photorealistic_generator.py: PhotorealisticGenerator.__init__]
    K --> L[PhotorealisticGenerator.process_data: generate camera.csv, transforms_gt.csv, imu_gt.csv, imu.csv]
    J -->|no| M[Skip generation; expect existing synthetic CSVs]
    L --> N[parser.py: Parser.__init__]
    M --> N
    N --> O[Parser.extract_gt_trajectory / extract_imu / extract_images]
    O --> P[MSCKF.py: MSCKFParameters(...)]
    P --> Q[MSCKF.py: MSCKF.__init__]
    Q --> R[[for i in tqdm(range(max_frames))]]
    R --> S{input bounds valid?}
    S -->|no: i exceeds IMU or next camera missing| T[break loop]
    S -->|yes| U[one IMU iteration; possible camera iteration]
    U --> R
    T --> V[Compute summary metrics; always write results.txt]
    V --> W[Build two Matplotlib figures; save PNGs only with --save_results]
    W --> X([process exits])
```

## Dataset-generation path (`source = tartanair` or `peringlab`)

The generation happens **before** the parser reads the derived files. Calls are
owned by `dataset/tools/dataset_generators/photorealistic_generator.py`.

```mermaid
flowchart TD
    A[main.py: generator.process_data] --> B[os.listdir cam; sorted image names]
    B --> C[[loop: first 3 image paths]]
    C --> D[[loop: image paths 1..N-1 with offset timestamps]]
    D --> E[pandas DataFrame.to_csv camera.csv]
    E --> F[pandas read_csv trajectory.csv]
    F --> G[[loop: trajectory samples -> camera/world transforms]]
    G --> H[geometry.py: quaternion2R]
    H --> I[Build initial trajectory / IMU rows]
    I --> J[[outer loop: each consecutive trajectory transform]]
    J --> K[SciPy Slerp and numpy linspace: make 10 interpolated samples]
    K --> L[[inner loop: j = 1..9]]
    L --> M[geometry.py: R2quaternion twice]
    M --> N[Compute finite-difference velocity, acceleration, angular velocity]
    N --> O[Sample white noise/random walks; append ground truth and noisy rows]
    O --> L
    L --> J
    J --> P[DataFrame.to_csv: imu_gt.csv, transforms_gt.csv, imu.csv]
```

`scipyR` is used here without a local import, but it is presently supplied as an
incidental side effect of `from src.utils.geometry import *`: `geometry.py`
imports `Rotation as scipyR` and wildcard import re-exports that non-underscore
name. Consequently this path resolves today, though it is fragile: replacing the
wildcard import with explicit geometry imports would require adding
`from scipy.spatial.transform import Rotation as scipyR` locally.

## Parser calls

`dataset/tools/parser.py` only reads CSV data; it does not process the estimator.

| `main.py` call | File/function entered | Result |
|---|---|---|
| `Parser(source, sequence, gt=False, ...)` | `parser.py: Parser.__init__` | Selects `transforms_gt.csv`, noisy `imu.csv`, and `camera.csv` (or synthetic `camera.csv`). |
| `extract_gt_trajectory()` | `parser.py: Parser.extract_gt_trajectory` | `pandas.read_csv`; optional timestamp filter branches. |
| `extract_imu()` | `parser.py: Parser.extract_imu` | `pandas.read_csv`; same four timestamp-filter branches. |
| `extract_images()` | `parser.py: Parser.extract_images` | `pandas.read_csv`; same four timestamp-filter branches. |
| camera iteration, synthetic only: `extract_synthetic_camera_measurements(image_path)` | `parser.py` | Reads that per-frame CSV and stacks x/y, 10 descriptor columns, scores. |

## The main runtime loop

The loop executes at most `max_frames` times. It stops early when either the IMU
row is unavailable or `last_camera_time_index + 1` is beyond the image table.
Each successful iteration always does IMU propagation, errors/metrics, and Rerun
logging; its camera subtree runs only if the two timestamps match after rounding
to 3 decimal places.

```mermaid
flowchart TD
    A[[main.py: each i]] --> B[Read one IMU row; construct IMUMeasurement]
    B --> C[MSCKF.py: msckf.imu_callback]
    C --> D{first camera measurement arrived?}
    D -->|no| E[Append IMU measurement to buffer; return]
    D -->|yes| F{IMU initialized?}
    F -->|no| G[IMU.py: IMU.initialize(buffer)]
    G --> H[[loop buffered measurements: MSCKF.process_imu]]
    H --> I[MSCKF.process_imu(current measurement)]
    F -->|yes| I
    I --> J{abs(round(imu time - camera time, 3)) < 1e-5?}
    E --> J
    J -->|no| K[Sleep 5 ms; metrics and Rerun logging]
    J -->|yes| L[Advance camera index]
    L --> M{source == synthetic?}
    M -->|yes| N[Parser.extract_synthetic_camera_measurements; draw grid and points]
    N --> O[MSCKF.feature_callback(image, CameraMeasurement)]
    M -->|no| P[cv2.imread image_path]
    P --> Q[MSCKF.feature_callback(image)]
    O --> R{--log_images?}
    Q --> R
    R -->|yes| S[resize and rr.log image]
    R -->|no| K
    S --> K
    K --> T[Construct ground-truth and estimated relative/absolute poses]
    T --> U[geometry.py: Isometry3D.inv and Isometry3D.__mul__]
    U --> V[Compute covariance 3-sigma bounds, RTE/ROE, smoothing branches]
    V --> W[Append all metric/trajectory arrays]
    W --> X[rr.set_time and rr.log trajectories, errors, state counts]
```

The initialization transition is worth noting: the first camera callback only
sets `first_measurement_arrived = True` and returns because the IMU is not yet
initialized. The *next* IMU callback initializes from the buffered measurements,
then replays every buffered IMU measurement through propagation.

## IMU propagation subtree

```mermaid
flowchart TD
    A[MSCKF.imu_callback] --> B{first measurement?}
    B -->|yes| C[buffer.append; return]
    B -->|no| D{state.imu.is_initialized?}
    D -->|no| E[IMU.initialize]
    E --> F[[for each buffered measurement: process_imu]]
    D -->|yes| G[process_imu current]
    F --> G
    G --> H[IMU.py: IMU.integrate]
    H --> I[geometry.py: skew; Isometry3D constructor]
    I --> J[MSCKF: build F and G, truncated Taylor Phi]
    J --> K[geometry.py: skew for observability correction]
    K --> L[Propagate IMU and cross covariance; symmetrize]
    L --> M[Store null pose and velocity]
```

`IMU.initialize` averages all buffered angular velocity/acceleration readings,
aligns the observed gravity direction to world gravity with `skew`, and assigns
the initial rotation. `IMU.integrate` loops nowhere itself; it performs one
Rodrigues rotation update and constant-acceleration position/velocity update for
each `process_imu` call.

## Camera / feature / EKF subtree

```mermaid
flowchart TD
    A[MSCKF.feature_callback] --> B{IMU initialized?}
    B -->|no| Z[return]
    B -->|yes and not only_imu| C[state_augmentation]
    C --> D[Camera.py: Camera.__init__; grow covariance by 6 camera-state variables]
    D --> E[add_camera_measurements]
    E --> F{Synthetic measurements supplied?}
    F -->|no| G[cv2.cvtColor -> FeatureExtractor.extract_features]
    G --> H[XFeat.detectAndCompute]
    F -->|yes| I[Use supplied keypoints, descriptors, scores]
    H --> J[Filter below half mean score]
    I --> J
    J --> K{existing feature map empty?}
    K -->|yes| L[[for every keypoint: new Feature; Camera.inverse_project_point; Camera.Ci2W; Line; InverseDepthPoint]]
    L --> M[Set last_camera_measurement]
    K -->|no| N[FeatureExtractor.match]
    N --> O[XFeat.match: mutual nearest-neighbor cosine matches]
    O --> P[[for each matched feature]]
    P --> Q[[for each prior observation of that feature: homography or epipolar test]]
    Q --> R{test passed?}
    R -->|yes| S[Camera inverse-project/Ci2W; append observation; reset lost count]
    R -->|no| T[increment lost count; continue]
    S --> P
    T --> P
    P --> U[[for each unmatched point: create Feature]]
    U --> V[[for each feature: rebuild averaged descriptor and last measurement]]
    V --> W[process_features]
    M --> W
    W --> X[get_valid_features]
    X --> Y{valid features?}
    Y -->|yes| AA[update; remove lost features]
    Y -->|no| AB{camera states > 30?}
    AA --> AB
    AB -->|yes| AC[prune_poorest_camera_states]
    AB -->|no| AD[return]
    AC --> AD
```

### XFeat calls reached only by photorealistic images

`FeatureExtractor.extract_features` in `src/msckf/FeatureExtractor.py` calls
`XFeat.detectAndCompute` in `src/accelerated_features/modules/xfeat.py`:

1. `preprocess_tensor` converts NumPy image to a device tensor and resizes to a
   multiple of 32.
2. `XFeatModel.forward` (`modules/model.py`) executes the CNN blocks,
   multiscale fusion, heatmap and keypoint heads. PyTorch's `nn.Sequential`
   performs its contained convolution/normalization/ReLU layers.
3. `get_kpts_heatmap`, `NMS` (includes a loop over batches), score interpolation
   through `InterpolateSparse2d.forward`, top-k selection, descriptor
   interpolation, L2 normalization, and a final loop producing one dictionary
   per batch item.
4. The returned tensors are converted to NumPy arrays by `FeatureExtractor`.

For matching, `FeatureExtractor.match` converts both descriptor arrays to Torch
tensors, calls `XFeat.match`, then computes unmatched indices and packages the
results. `XFeat.match` forms the cosine-similarity matrix, finds reciprocal best
matches, and applies the configured cosine threshold. The LightGlue, dense, and
training methods in accelerated_features are **not reachable from `main.py`**.

## MSCKF update and pruning call graph

```mermaid
flowchart TD
    A[process_features] --> B[get_valid_features]
    B --> C[[for every tracked feature]]
    C --> D{lost enough frames OR enough parallax?}
    D -->|no| C
    D -->|yes| E[geometry.py: intersection_of_lines]
    E --> F[Camera.W2Ci -> Camera.project_point]
    F --> G{projection valid?}
    G -->|yes| H[InverseDepthPoint.update]
    G -->|no| I[Feature remains valid but depth is unchanged]
    H --> C
    I --> C
    C --> J[return valid and lost dictionaries]
    J --> K{any valid?}
    K -->|yes| L[update(valid)]
    L --> M[[for each valid feature]]
    M --> N[compute_residual_and_jacobians]
    N --> O[[for each observing camera: Camera.Ci2W; Camera.compute_jacobians]]
    O --> P[project_on_nullspace -> scipy.linalg.null_space]
    P --> Q[gating_test -> chi2.ppf]
    Q --> R{gate passes?}
    R -->|yes| S[stack H and residual]
    R -->|no| M
    S --> M
    M --> T{at least one accepted residual?}
    T -->|yes| U{rows H > cols H?}
    U -->|yes| V[QR compression]
    U -->|no| W[use uncompressed system]
    V --> X[Kalman gain and delta_x]
    W --> X
    X --> Y[correct]
    Y --> Z[[for each camera: correct rotation and position]]
    K -->|yes| AA[remove_features(lost) -> remove_cameras(cameras without features)]
    Z --> AA
    AA --> AB{over max camera states?}
    AB -->|yes| AC[prune_poorest_camera_states]
    AC --> AD[[count feature observations per camera]]
    AD --> AE[select two sparsest cameras]
    AE --> AF[[find features touching selected cameras]]
    AF --> AG[get_valid_features -> update if nonempty -> remove_cameras]
```

`correct` uses `geometry.skew` to form Rodrigues corrections, SVD to re-orthogonalize
the IMU rotation, then loops over every camera state and applies its 6-element
correction. `remove_cameras` also loops over every remaining feature and removes
observations that reference a deleted camera, deleting empty features afterwards.

## Project-file reachability summary

| Project file | Runtime role from `main.py` |
|---|---|
| `main.py` | Top-level orchestration, sensor-time loop, metrics, Rerun, plots. |
| `dataset/tools/parser.py` | Reached in all supported source modes. Reads derived dataset tables and synthetic per-frame feature CSVs. |
| `dataset/tools/dataset_generators/photorealistic_generator.py` | Reached only for non-synthetic sources, before parser/filter; generates the derived camera, trajectory, and IMU CSVs. |
| `src/msckf/MSCKF.py` | Reached in every successful run: propagation, feature lifecycle, EKF correction, pruning. |
| `src/msckf/IMU.py` | Reached by MSCKF initialization and every propagated IMU sample after initialization. |
| `src/msckf/Camera.py` | Reached for every camera state, feature projection/triangulation, residual Jacobian. |
| `src/msckf/FeatureExtractor.py` | Matching reached on all visual frames after initial tracking; extraction reached only for non-synthetic images. |
| `src/utils/geometry.py` | Reached throughout pose algebra, initialization, triangulation, Jacobians, metrics. |
| `src/accelerated_features/modules/{xfeat,model,interpolator}.py` | Reached only by non-synthetic visual extraction. |
| `src/utils/visualization_utils.py` | Imported by wildcard but no function/class in it is called by `main.py` or the reached MSCKF path. |
| Other `accelerated_features` demos, training, datasets, ALIKE, LightGlue | Not reachable from the `main.py` call path. |

## Additional execution caveats found while tracing

* `main.py` unconditionally opens `'{experiment_folder}/results.txt'` after the
  loop. With no `--save_results`, that folder is not created by this script, so a
  fresh dataset run can fail at the end with `FileNotFoundError`.
* The script defaults to `source=tartanair`, which takes the dataset-generation
  path before VIO. It requires the TartanAir camera images and trajectory input
  described in the README.
* `last_camera_time_index` begins at `1`, so camera row 0 is deliberately never
  processed by the main loop.
