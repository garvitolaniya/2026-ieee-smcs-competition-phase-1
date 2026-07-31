# Algorithm analysis: from `main.py` startup to program completion

This describes the algorithmic execution of the repository’s entry point,
`main.py`, in the order Python performs it. It is an analysis of the VIO
(visual–inertial odometry) algorithm, not a file/folder description. The program
has no explicit `main()` function: executing `python main.py` runs the top-level
statements in this document’s order.

## 1. Input, configuration, and sensor model

`main.py` parses these command-line parameters:

| Parameter | Algorithm effect |
|---|---|
| `--source` | Selects `synthetic`, `peringlab`, or `tartanair` sensor-data source. |
| `--sequence` | Chooses the sequence within the selected source. |
| `--max_frames` | Upper bound on main-loop IMU rows processed. |
| `--noise_level` | Selects high/mid/low IMU white-noise and random-walk values. |
| `--save_results` | Creates the output folder, saves Rerun recording and final PNG plots. |
| `--log_images` | Adds the current feature-debug image to Rerun on camera measurements. |

The program reads `camera_info.csv`, then builds:

* `K`, the 3×3 camera intrinsic matrix from `fx`, `fy`, `px`, and `py`.
* `T_W_C`, the static rotation relating the repository’s world/camera convention.
* Image `width` and `height`.
* Four IMU noise constants selected by the requested noise level:
  gyro/accelerometer measurement-noise densities and gyro/accelerometer bias
  random walks.

Rerun is initialized next and static chart series are registered. This affects
visualization only; it does not affect the estimator state.

```mermaid
flowchart LR
    A[CLI arguments] --> B[Camera intrinsics and image size]
    A --> C[Noise-level branch]
    B --> D[MSCKF parameters]
    C --> D
    D --> E[Estimator construction]
```

## 2. Prepare data tables

There are two source modes.

### Photorealistic mode: `peringlab` or `tartanair`

`PhotorealisticGenerator.process_data()` derives synchronized tables from image
paths and ground-truth trajectory input:

1. It makes `camera.csv` by assigning timestamps to image paths.
2. It converts the source trajectory into world-relative pose transforms.
3. For each pair of successive source poses, it interpolates ten samples:
   linear positions and spherical-linear rotations (Slerp).
4. For every interpolation interval, it computes finite-difference velocity,
   acceleration, and angular velocity.
5. It adds Gaussian measurement noise and random-walk bias increments to create
   noisy IMU observations.
6. It writes `camera.csv`, `transforms_gt.csv`, `imu_gt.csv`, and `imu.csv`.

The two nested generator loops are:

```text
for each adjacent ground-truth pose i:
    create 10 interpolated timestamps, positions, and rotations
    for each interpolated sample j = 1..9:
        derive acceleration/angular velocity
        sample noise and bias increments
        append IMU and pose rows
```

### Synthetic mode

No generation runs. The parser reads pre-existing noisy IMU, ground-truth pose,
camera index, and per-image feature CSV files. Each visual measurement already
contains keypoints, descriptors, and scores.

### Common parser outcome

The parser produces three pandas tables used by the runtime loop:

* `gt_trajectory`: pose transform row for evaluating each iteration.
* `imu_data`: timestamp, angular velocity, and linear acceleration input.
* `camera_images`: camera timestamps and image paths (or synthetic feature CSVs).

## 3. Construct MSCKF state

`MSCKF(parameters, rr)` initializes an Extended Kalman Filter state:

```text
x = [ IMU error state (15 dimensions), camera clone states (6 each) ]
P = covariance of x, initially 15×15 zeros
```

The IMU nominal state contains world pose, velocity, gyro bias, accelerometer
bias, timestamp, an integer measurement ID, gravity, and an observability/null
state. The feature map is deliberately *not* part of the Kalman state: MSCKF
uses a feature’s multi-view observations to constrain camera/IMU states, then
eliminates the feature with a null-space projection.

The constructor also creates an XFeat-based `FeatureExtractor`, holds the latest
camera measurement for matching, and configures:

* 300 requested features per real image;
* descriptor cosine-match minimum of 0.95;
* 45-degree parallax threshold;
* 4 frames minimum tracking before a lost feature is useful;
* at most 30 camera clone states.

## 4. Main sensor-time loop

The central loop is `for i in range(max_frames)`. It exits early if `i` is past
the available IMU data or the next camera row would be past the camera table.
For every remaining `i`, it reads exactly one IMU row and always invokes
`msckf.imu_callback(IMUMeasurement(...))`.

```mermaid
flowchart TD
    A[[For each IMU row i]] --> B{IMU/camera bounds valid?}
    B -->|no| C[break loop]
    B -->|yes| D[Read IMU sample and propagate/filter]
    D --> E{IMU timestamp matches next camera timestamp?}
    E -->|no| F[Evaluate estimated pose, metrics, and logs]
    E -->|yes| G[Read image or synthetic feature CSV]
    G --> H[Visual feature tracking and MSCKF measurement update]
    H --> F
    F --> A
```

Camera work begins only when:

```text
abs(round(imu_timestamp - camera_timestamp, 3)) < 0.00001
```

On such a match, `last_camera_time_index` increments. Thus one camera frame is
consumed once; all other loop iterations are IMU-only iterations. The initial
camera index is `1`, so camera-table row 0 is not consumed by this loop.

## 5. IMU initialization and propagation

### Initialization phase

Before the first camera callback, IMU samples are appended to a buffer and no
state propagation occurs. The first camera callback sets a flag and returns
because the IMU remains uninitialized. At the following IMU callback:

1. `IMU.initialize(buffer)` averages buffered accelerations and angular rates.
2. It calculates a rotation that aligns the observed gravity direction with
   world gravity.
3. The filter replays every buffered sample using `process_imu`.
4. It then processes the current IMU sample.

This ensures the initial orientation is gravity-aligned before inertial
integration begins.

### One propagation step

For one measurement, `MSCKF.process_imu`:

1. Computes `dt` from the new timestamp and the previous IMU timestamp.
2. Removes current gyro and accelerometer biases.
3. Calls `IMU.integrate`.
   * Integrates angular velocity with Rodrigues’ formula to update orientation.
   * Rotates body acceleration to world coordinates, removes gravity, and
     integrates position and velocity under constant acceleration.
4. Constructs continuous error dynamics `F` and noise-input matrix `G` for the
   15-dimensional IMU error state.
5. Forms a discrete transition approximation:

   ```text
   Phi = I + F dt + (F dt)^2 / 2 + (F dt)^3 / 6
   ```

6. Applies the observability constraint using the stored null state and gravity.
7. Propagates covariance and IMU-to-camera cross-covariance, then symmetrizes
   `P`.
8. Copies the new nominal pose/velocity into the null state for the next step.

This process executes once per post-initialization IMU sample, including samples
replayed from the initialization buffer.

## 6. Visual update on a matched camera timestamp

If a camera is synchronized to the current IMU sample and `only_imu` is false,
the following pipeline runs.

### 6.1 Clone the camera state

`state_augmentation` transforms the current IMU pose to a camera pose, creates a
`Camera` clone under the current IMU ID, and enlarges covariance `P` by six
variables (three rotation and three translation error components). The covariance
augmentation matrix preserves correlations from the IMU state to this camera
clone.

### 6.2 Acquire and filter feature observations

* Real-image sources: OpenCV converts BGR to grayscale; XFeat detects keypoints,
  descriptors, and scores.
* Synthetic source: supplied keypoints/descriptors/scores are used directly.
* In both paths, observations with score below half the mean score are removed.
  This is a list-comprehension loop over every candidate point/descriptor/score.

For real images, XFeat preprocessing converts the image to a device tensor,
resizes it to a multiple of 32, runs its CNN backbone, creates a keypoint heatmap,
performs non-maximum suppression, selects top-scoring points, interpolates and
normalizes descriptors, then converts its results back to NumPy.

### 6.3 First camera vs. later cameras

For the first visual measurement, every retained keypoint starts a new `Feature`:

```text
for each retained keypoint:
    inverse-project image point through K
    rotate ray to world coordinates
    create Feature with first keypoint, descriptor, score, camera ID, and ray
    create InverseDepthPoint initialized from the ray
```

For later camera frames:

1. `FeatureExtractor.match` calls `XFeat.match` to make mutual nearest-neighbor
   descriptor matches that exceed the cosine threshold.
2. Every matched feature is checked against every one of its past observations.
   * Near-zero translation: use a homography reprojection consistency test.
   * Otherwise: use an epipolar score from the fundamental matrix.
3. A failed test increments the feature’s lost counter and skips that matched
   observation.
4. A passed test appends the new keypoint, descriptor, score, camera ID, and
   world-directed ray; its lost counter returns to zero.
5. Every unmatched current point creates a new one-observation feature.
6. A final loop rebuilds the descriptor history used for the next matching step,
   using each feature’s score-weighted mean descriptor. Lost features have their
   lost counter incremented there as well.

## 7. Feature selection, triangulation, and MSCKF correction

After feature bookkeeping, `process_features()` chooses constraints and possibly
updates the filter.

### 7.1 Validity decision per feature

`get_valid_features` loops through the whole feature map. A feature is selected
when either:

* it has been lost for at least the configured number of frames; or
* its first and last observation rays have parallax above 45 degrees.

If selected, its rays are triangulated by `intersection_of_lines`. The first
camera tries to project the triangulated point. If projection is valid, the
feature inverse-depth state is refreshed with the estimated depth/direction. A
lost selected feature is also scheduled for removal after the update.

### 7.2 Residual, null-space projection, and gating

For each selected feature, `update` calls
`compute_residual_and_jacobians(feature)`:

```text
for each camera that observed feature j:
    predict feature location in that camera
    residual = measured normalized image location - predicted location
    obtain camera-pose and feature Jacobians
    put camera Jacobian into the relevant 6-column block of full Hx
stack residuals and Jacobians
project them into left null space of feature Jacobian Hf
```

The null-space projection removes the feature position from the measurement
equation, leaving a multi-state constraint on IMU/camera state only. The projected
constraint is passed through a chi-square gate at 95% confidence. Rejected
constraints are counted and skipped.

### 7.3 Kalman update

If at least one constraint survives, the algorithm stacks all accepted residuals
and Jacobians. If there are more residual rows than state columns, it applies QR
compression; otherwise it uses the stacked system directly. It computes:

```text
S       = T_H P T_Hᵀ + R
K       = P T_Hᵀ S⁻¹
delta_x = K r
```

`correct` then performs the Joseph-form covariance update and applies `delta_x`:

* IMU orientation correction via Rodrigues formula, followed by SVD
  re-orthogonalization;
* IMU position, velocity, gyroscope bias, and accelerometer bias correction;
* one six-dimensional pose correction for every retained camera clone.

Finally, lost features are removed. Any camera clone no longer referenced by a
feature is also removed, together with its covariance rows/columns and stale
feature observations.

### 7.4 Camera-state pruning

After a visual update, if more than 30 camera states exist,
`prune_poorest_camera_states` runs:

1. Count feature observations per camera (nested loops over features and their
   camera IDs).
2. Select up to two cameras with the fewest feature observations.
3. Gather features seen by them.
4. Re-run feature validity/triangulation and the MSCKF update for those features.
5. Remove those camera clones.

This prevents unbounded growth in the covariance dimension.

## 8. Per-iteration evaluation and logging

Whether or not a camera update occurred, `main.py` then:

1. Converts current ground-truth transform row to `T_W_I1_gt`.
2. Reads current estimated IMU pose as `T_W_I1_est`.
3. Computes relative transformations from the previous pair of poses and the
   absolute error transform `T_W_I1_gt⁻¹ * T_W_I1_est`.
4. Extracts 3-sigma position/orientation uncertainty bounds from `P`.
5. Calculates relative translation/orientation errors. Extreme relative values
   greater than ten times the rolling-deque mean are smoothed.
6. Appends trajectories, errors, bounds, and squared errors for final RMSE.
7. Logs trajectories, poses, estimated points, covariance ellipsoid, errors,
   feature count, and camera-state count to Rerun.
8. Sets `T_W_I0_gt` and `T_W_I0_est` to the current poses for the next loop
   iteration.

The loop waits for 5 ms before measuring each iteration duration. It separately
records timings for camera and IMU-only iterations.

## 9. End-of-run calculations and final output

When the main loop exhausts its frame budget or hits a data bound, the program
does not make further estimator updates. It performs final reduction/output work:

```mermaid
flowchart TD
    A[Main loop ends] --> B[Mean/std of RTE and ROE]
    B --> C[RMSE from mean squared relative errors]
    C --> D[Mean loop times and inverse frequencies]
    D --> E[Format and print VIO report]
    E --> F[Write results.txt]
    F --> G[Build RTE/ROE line plot]
    G --> H{save_results?}
    H -->|yes| I[Save RTE_ROE.png]
    H -->|no| J[Keep figure in process only]
    I --> K[Build 2×3 ATE/AOE + 3σ plot]
    J --> K
    K --> L{save_results?}
    L -->|yes| M[Save ATE_AOE.png]
    L -->|no| N[No plot file]
    M --> O([Top-level script reaches EOF; Python exits])
    N --> O
```

The script writes `results.txt` unconditionally. Therefore the run expects the
experiment folder to exist even when `--save_results` is absent; on a fresh
dataset this final write can raise `FileNotFoundError` instead of reaching normal
process exit.

## Condensed end-to-end algorithm

```text
configure camera, noise, visualizer
if real-image source: derive camera/IMU/ground-truth CSV data
load ground truth, noisy IMU stream, and camera stream
construct MSCKF state and XFeat extractor

for each available IMU row, limited by max_frames:
    buffer/initialize/propagate IMU state and covariance
    if this IMU timestamp has a camera measurement:
        clone current camera pose into filter state
        extract (or load) features and associate them to tracks
        verify matches geometrically; create/update/loss-mark tracks
        triangulate eligible tracks
        use null-space-projected feature constraints to EKF-correct state
        remove lost/unreferenced tracks and prune clone states if required
    compare estimate with ground truth; store and log metrics

reduce metrics; print/write report; create final error plots; exit
```
