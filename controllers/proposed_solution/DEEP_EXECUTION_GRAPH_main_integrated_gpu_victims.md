# Deep Execution / Dependency / Data-Flow Analysis

Root: `main_integrated_gpu_victims.py`

Scope: static source analysis of the executable pipeline rooted strictly at `main_integrated_gpu_victims.py`, including deeper reachable local modules:

- `prepare_mission_data.py`
- `src/msckf/MSCKF.py`
- `src/msckf/IMU.py`
- `src/msckf/Camera.py`
- `src/msckf/FeatureExtractor.py`
- `src/utils/geometry.py`
- `build_victim_tracks.py`
- `victim_pipeline.py`
- `src/accelerated_features/modules/xfeat.py`
- `src/accelerated_features/modules/model.py`
- `src/accelerated_features/modules/interpolator.py`

This document keeps these edge types distinct:

- `IMPORTS`
- `CALLS`
- `INSTANTIATES`
- `READS`
- `WRITES`
- `LOADS_MODEL`
- `PRODUCES`
- `CONSUMES`
- `TRANSFORMS`
- `OPTIONALLY_CALLS`

It is based on verified source, not on inferred intent.

## 1. Root Module Initialization

File: `main_integrated_gpu_victims.py:1-40`

Module-level actions:

- `IMPORTS` standard libs: `argparse`, `csv`, `sys`, `time`, `math`, `importlib.util`, `Path`.
- `IMPORTS` external libs: `cv2`, `numpy`, `pandas`, `tqdm`, `torch`.
- `WRITES` `sys.path` by prepending:
  - repo root
  - `src`
  - `src/accelerated_features`
- `IMPORTS` local modules:
  - `MissionData` from `prepare_mission_data.py`
  - `IMUMeasurement` from `src/msckf/IMU.py`
  - `MSCKF`, `MSCKFParameters` from `src/msckf/MSCKF.py`
  - `Isometry3D` from `src/utils/geometry.py`
- `WRITES` deterministic seed: `np.random.seed(42)`.
- Defines geometry / raster / victim constants:
  - `FOV`, `EVIDENCE_R`, `RES`, `N4_MIN`, `CONF_K`, `FREE_R`, `OCC_DZ`
  - `COMP_RES`, `COMP_SIZE`, `WALL_THICKNESS_M`, `ARUCO_MARKER_SIZE_M`
  - `ROBOT1_START_COMP`, `ROBOT2_START_COMP`
  - `UNKNOWN`, `FREE`, `OCCUPIED`
  - `DEFAULT_VIDEO`, `DEFAULT_IMU`, `DEFAULT_OUT`
  - `T_W_C`
- `INSTANTIATES` `GPU_DEVICE=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")`.
- `OPTIONALLY_CALLS` `torch.backends.cudnn.benchmark=True` when CUDA is available.

Runtime root entry:

- `__main__` `CALLS` `main()`.

## 2. Top-Down Execution Graph

```text
main_integrated_gpu_victims.py
  main
    CALLS args
    CALLS run_vio
      INSTANTIATES MissionData
        CALLS MissionData.__init__
          READS video mp4
          READS imu csv
          CALLS _validate_files
          CALLS _validate_video_metadata
          CALLS _validate_raw_imu
          CALLS _normalize_imu
          CALLS _validate_normalized_imu
          CALLS _build_temporal_association
          CALLS _validate_temporal_association
      CALLS Kmat
      OPTIONALLY_CALLS rerun
      CALLS make_msckf
        INSTANTIATES MSCKFParameters
        INSTANTIATES MSCKF
          INSTANTIATES MSCKFState
          INSTANTIATES IMU
          INSTANTIATES FeatureExtractor
            INSTANTIATES XFeat
              INSTANTIATES XFeatModel
              LOADS_MODEL weights/xfeat.pt
              INSTANTIATES InterpolateSparse2d
      CALLS configure_xfeat_cuda
        TRANSFORMS torch modules to CUDA device when available
      LOOPS over MissionData.frames
        CALLS MissionData.frames
        CALLS MissionData.imu_interval_for_frame
        LOOPS over IMU rows
          INSTANTIATES IMUMeasurement
          CALLS MSCKF.imu_callback
            OPTIONALLY_CALLS IMU.initialize
            CALLS MSCKF.process_imu
              CALLS IMU.integrate
              CALLS geometry.skew
              WRITES covariance
              WRITES IMU null-state
        CALLS MSCKF.feature_callback
          CALLS MSCKF.state_augmentation
            INSTANTIATES Camera
            CALLS Isometry3D.inv
            CALLS Isometry3D.__mul__
            CALLS geometry.skew
            WRITES augmented covariance
            WRITES state.cameras
          CALLS MSCKF.add_camera_measurements
            OPTIONALLY_CALLS FeatureExtractor.extract_features
              CALLS XFeat.detectAndCompute
                CALLS XFeat.preprocess_tensor
                CALLS XFeatModel.forward
                  CALLS BasicLayer.forward via sequential blocks
                  CALLS XFeatModel._unfold2d
                CALLS XFeat.get_kpts_heatmap
                CALLS XFeat.NMS
                CALLS InterpolateSparse2d.forward
                PRODUCES keypoints descriptors scores
            OPTIONALLY_CALLS FeatureExtractor.match
              CALLS XFeat.match
            CALLS Camera.inverse_project_point
            CALLS Camera.Ci2W
            INSTANTIATES Feature
            INSTANTIATES Line
            INSTANTIATES InverseDepthPoint
            OPTIONALLY_CALLS rerun logging
            WRITES feature store
            WRITES matcher reference state
          CALLS MSCKF.process_features
            CALLS MSCKF.get_valid_features
              CALLS geometry.angle_between_directions
              CALLS geometry.intersection_of_lines
              CALLS Camera.W2Ci
              CALLS Camera.project_point
              CALLS Camera.inverse_project_point
              CALLS Camera.Ci2W
              CALLS InverseDepthPoint.update
              WRITES estimated_world_points
            CALLS MSCKF.update
              CALLS MSCKF.compute_residual_and_jacobians
                CALLS Camera.Ci2W
                CALLS Camera.compute_jacobians
                CALLS geometry.skew
                CALLS MSCKF.project_on_nullspace
              CALLS MSCKF.gating_test
              CALLS MSCKF.correct
                CALLS geometry.skew
                WRITES IMU pose velocity biases
                WRITES camera poses
            CALLS MSCKF.remove_features
              CALLS MSCKF.get_cameras_without_features
              CALLS MSCKF.remove_cameras
          OPTIONALLY_CALLS MSCKF.prune_poorest_camera_states
            CALLS MSCKF.get_valid_features
            CALLS MSCKF.update
            CALLS MSCKF.remove_cameras
      WRITES vio_trajectory.csv
      WRITES vio_world_points.csv
      PRODUCES traj dataframe, pts array
    OPTIONALLY_RETURNS early on --vio_only
    CALLS evidence_grid
      CALLS near3
      CALLS gray
      WRITES c4_diagnostics/raw.npy
      WRITES c4_diagnostics/z_mean.npy
      WRITES c4_diagnostics/raw.png
      WRITES c4_diagnostics/metric_grid_metadata.csv
    CALLS world_model
      WRITES world_model/*.npy
      WRITES world_model/metric_grid_metadata.csv
      WRITES world_model/structural_mask.png
      WRITES world_model/observed_confidence.png
    CALLS free_space
      WRITES world_model/trajectory_grid.npy
      WRITES world_model/free_mask.npy
      WRITES world_model/free_provenance.npy
    CALLS occupancy
      WRITES world_model/occupied_mask.npy
      WRITES world_model/occupancy_confidence.npy
      WRITES world_model/occupancy_provenance.npy
      WRITES world_model/navigation_state.npy
      WRITES world_model/navigation_state.png
      WRITES world_model/occupied_mask.png
      WRITES d2_occupancy_candidates/*.npy
    CALLS e1
      WRITES e1_geometry_report.csv
    CALLS e2
      OPTIONALLY_CALLS _aruco_detector
      OPTIONALLY_CALLS _scan_marker_reference_frames
        READS video frames again
        CALLS _detect_aruco
      CALLS _marker0_camera_xy
      OPTIONALLY_CALLS _fit_similarity_2d
      WRITES e2_frame/marker_reference_diagnostic.csv
      WRITES e2_frame/e2_frame_report.csv
      WRITES e2_frame/T_competition_from_vio_xy.npy
      WRITES m[e2_T], m[e2_authoritative], m[e2_mode]
    CALLS e3
      WRITES e3_walls/*.npy
      WRITES e3_walls/*.png
      WRITES e3_walls/e3_wall_semantics_report.csv
    CALLS e4
      OPTIONALLY_CALLS cv2.ximgproc.thinning
      FALLBACK morphological skeleton loop
      WRITES e4_wall_geometry/wall_centerline.npy
      WRITES e4_wall_geometry/wall_centerline.png
      WRITES e4_wall_geometry/e4_wall_geometry_report.csv
    CALLS e5
      TRANSFORMS wall centerline through E2 and E5 centering
      WRITES map_estimate.png
      WRITES e5_final/map_estimate.png
      WRITES e5_final/e5_raster_report.csv
      WRITES m[final_png], m[e5_center], m[competition_resolution], m[competition_size]
    CALLS validate_final
      READS map_estimate.png
      WRITES final_png_validation.csv
    OPTIONALLY_CALLS run_victim_pipeline unless --skip_victims
      CALLS run_victim_yolo
        LOADS_MODEL yolo11s.pt
        READS video frames again
        WRITES victims/v1_yolo11s/detections.csv
      CALLS run_victim_tracking
        LOADS local module build_victim_tracks.py
        CALLS association_score -> iou, centre_distance, bbox_diagonal, bbox_area
        WRITES victims/v2_tracking/victim_tracks_raw.csv
        WRITES victims/v2_tracking/victim_track_summary.csv
      CALLS run_victim_geometry
        LOADS local module victim_pipeline.py
        READS victim tracks csv
        READS video metadata
        CALLS camera_matrix
        CALLS choose_track_views
        CALLS world_ray
          CALLS pixel_to_camera_ray
          CALLS normalize
          CALLS camera_pose_from_imu
            CALLS rotation_from_row
          CALLS normalize
        CALLS robust_triangulation
          CALLS triangulate_rays
          CALLS ray_residual
          OPTIONALLY_CALLS triangulate_rays again on inliers
        CALLS ray_residual
        CALLS reprojection_error
        WRITES victims/v3_geometry/victim_track_geometry.csv
        WRITES victims/v3_geometry/triangulated_observations.csv
      CALLS project_victim_candidates_to_e5
        READS victim_track_geometry.csv
        READS final map_estimate.png
        WRITES victims/v4_projection/victim_candidates_600x600.csv
        WRITES victims/v4_projection/map_estimate_with_victim_candidates.png
      CALLS validate_victim_geometry
        READS victim_candidates_600x600.csv
        WRITES victims/v5_validation/accepted_victim_tracks.csv
        WRITES victims/v5_validation/rejected_victim_tracks.csv
        WRITES victims/v5_validation/v5_validation_report.csv
      CALLS merge_duplicate_victims
        READS accepted_victim_tracks.csv
        WRITES victims/v6_merge/unique_victims.csv
        WRITES victims/v6_merge/victim_track_membership.csv
      CALLS export_final_victims_and_map
        READS unique_victims.csv
        READS map_estimate.png
        WRITES victim_estimates.csv
        WRITES map.png
        WRITES victims/final_victim_overlay.png
```

## 3. CLI and Verified Phase Order

Entry function: `main_integrated_gpu_victims.py:1127-1145`

Verified phase order:

- `B` `run_vio`
- `C4` `evidence_grid`
- `C5` `world_model`
- `C6` `free_space`
- `D3` `occupancy`
- `E1` `e1`
- `E2` `e2`
- `E3` `e3`
- `E4` `e4`
- `E5` `e5`
- `Validator` `validate_final`
- `V1` `run_victim_yolo`
- `V2` `run_victim_tracking`
- `V3` `run_victim_geometry`
- `V4` `project_victim_candidates_to_e5`
- `V5` `validate_victim_geometry`
- `V6` `merge_duplicate_victims`
- `V7` `export_final_victims_and_map`

CLI-controlled branches:

- `--vio_only`: returns immediately after Phase B.
- `--skip_victims`: executes wall-map pipeline and validator, skips V1-V7.
- `--log_images`: enables optional `rerun` visualization session.
- `--strict_e2`: turns E2 from provisional-capable to fail-fast.
- `--aruco_stride`: subsamples frames scanned by E2.
- victim gates:
  - `--victim_conf`
  - `--victim_sample_step`
  - `--victim_max_views`
  - `--victim_min_views`
  - `--victim_min_inliers`
  - `--victim_min_positive_depth`
  - `--victim_max_reprojection_px`
  - `--victim_min_parallax_deg`
  - `--victim_merge_distance_m`

## 4. Reachable Node Catalog

Notation:

- `Callers`: who reaches the node from the root path.
- `Children`: verified local/runtime callees only.
- `Effect`: relation to `map.png` / `victim_estimates.csv`.

### 4.1 Root Module Functions

`N01` `configure_xfeat_cuda` `function` `main_integrated_gpu_victims.py:42-67`

- Callers: `run_vio`
- Children: local nested walker; `torch.nn.Module.to`, `eval`
- Inputs: `msckf` object graph
- Outputs: `bool gpu_active`
- Mutates: torch module device placement
- Reads/Writes: no files
- CPU/GPU: switches MSCKF-owned torch modules to CUDA if found
- Effect: indirect; determines Phase B execution backend only

`N02` `args` `function` `:70-92`

- Callers: `main`
- Children: `argparse.ArgumentParser`, `add_argument`, `parse_args`
- Outputs: CLI namespace
- Effect: controls all branches and thresholds

`N03` `Kmat` `function` `:94-96`

- Callers: `run_vio`, `e2`
- Produces: camera intrinsic matrix `K`
- Effect: affects VIO geometry, ArUco pose recovery, victim rays

`N04` `rerun` `function` `:98-104`

- Callers: `run_vio`
- Optionally calls: external `rerun.init`
- Outputs: rerun module or `None`
- Effect: diagnostics only

`N05` `make_msckf` `function` `:106-115`

- Callers: `run_vio`
- Instantiates: `MSCKFParameters`, `MSCKF`
- Produces: estimator object and parameter object
- Effect: foundational for Phase B, therefore upstream of both final outputs

`N06` `run_vio` `function` `:117-165`

- Callers: `main`
- Children: `MissionData`, `Kmat`, `rerun`, `make_msckf`, `configure_xfeat_cuda`, `MSCKF.imu_callback`, `MSCKF.feature_callback`
- Reads: `video.mp4`, `IMU.csv`
- Writes: `vio_trajectory.csv`, `vio_world_points.csv`
- Produces: `traj` dataframe, `pts` ndarray
- Mutates: MSCKF state across whole mission
- CPU/GPU: mixed; IMU on CPU, XFeat optionally on GPU
- Effect on outputs: strongest upstream dependency for both `map.png` and `victim_estimates.csv`

`N07` `near3` `function` `:167-172`

- Callers: `evidence_grid`
- Consumes: world points, trajectory xyz
- Produces: nearest-trajectory distance per point
- Effect: filters landmark population entering map construction

`N08` `gray` `function` `:174-180`

- Callers: `evidence_grid`, `world_model`, `occupancy`, `e3`, `e4`
- Writes: grayscale diagnostics pngs
- Effect: diagnostics only

`N09` `evidence_grid` `function` `:182-200`

- Callers: `main`
- Children: `near3`, `gray`
- Consumes: `traj`, `pts`
- Produces: `ev`, `zm`, `meta`
- Writes: `c4_diagnostics/raw.npy`, `z_mean.npy`, `raw.png`, `metric_grid_metadata.csv`
- Effect: direct precursor to structural map

`N10` `world_model` `function` `:202-217`

- Callers: `main`
- Consumes: `ev`, `zm`, `meta`
- Produces: `obs`, `n4`, `struct`, `conf`
- Writes: `world_model/*.npy`, `structural_mask.png`, `observed_confidence.png`
- Effect: establishes structural occupancy candidate basis for `map.png`

`N11` `free_space` `function` `:219-230`

- Callers: `main`
- Consumes: `traj`, `m["struct"]`, grid metadata
- Produces: `free` mask
- Writes: `trajectory_grid.npy`, `free_mask.npy`, `free_provenance.npy`
- Effect: determines free cells used to exclude occupancy

`N12` `occupancy` `function` `:232-257`

- Callers: `main`
- Consumes: `traj`, `obs`, `n4`, `free`, `zm`
- Produces: `occ` mask, `nav`
- Writes: navigation and occupancy arrays plus candidate diagnostics
- Effect: converts structural observations into occupied cells used by E3

`N13` `e1` `function` `:259-272`

- Callers: `main`
- Produces: geometry diagnostic dict
- Writes: `e1_geometry_report.csv`
- Effect: no direct map mutation; diagnostic only

`N14` `_aruco_detector` `function` `:275-284`

- Callers: `e2`
- Produces: ArUco API wrapper / detector or `(None, None)`
- Branch: missing `cv2.aruco` disables authoritative alignment path

`N15` `_detect_aruco` `function` `:286-290`

- Callers: `_scan_marker_reference_frames`
- Produces: marker corners and ids

`N16` `_scan_marker_reference_frames` `function` `:292-384`

- Callers: `e2`
- Reads: mission video
- Produces: sampled marker records with optional triple-marker geometry metrics
- Effect: authoritative E2 eligibility only

`N17` `_marker0_camera_xy` `function` `:386-395`

- Callers: `e2`
- Consumes: one triple-marker record, `K`
- Calls: `cv2.solvePnP`, `cv2.Rodrigues`
- Produces: metric camera XY in marker frame
- Effect: correspondence source for authoritative E2 transform

`N18` `_fit_similarity_2d` `function` `:397-407`

- Callers: `e2`
- Produces: 2-D similarity transform, scale, rotation, residuals
- Effect: candidate authoritative `e2_T`

`N19` `e2` `function` `:409-467`

- Callers: `main`
- Children: `_aruco_detector`, `_scan_marker_reference_frames`, `_marker0_camera_xy`, `_fit_similarity_2d`, `Kmat`
- Reads: mission video
- Writes: `e2_frame/marker_reference_diagnostic.csv`, `e2_frame/e2_frame_report.csv`, `e2_frame/T_competition_from_vio_xy.npy`
- Mutates: `m["e2_T"]`, `m["e2_authoritative"]`, `m["e2_mode"]`
- Branches:
  - no `cv2.aruco` -> provisional fallback
  - insufficient correspondences -> provisional fallback
  - failed fit / failed gates -> provisional fallback or hard fail in `--strict_e2`
- Effect: direct coordinate bridge from VIO metric space to competition frame; affects both outputs

`N20` `e3` `function` `:469-562`

- Callers: `main`
- Consumes: `occ`
- Produces: `wall_evidence`
- Writes: `e3_walls/*.npy`, `*.png`, `e3_wall_semantics_report.csv`
- Branches:
  - singleton support retention vs discard
  - multi-cell component retention
- Effect: wall evidence passed to E4/E5, therefore affects `map.png`

`N21` `e4` `function` `:564-590`

- Callers: `main`
- Consumes: `wall_evidence`
- Produces: `wall_centerline`
- Writes: `e4_wall_geometry/wall_centerline.npy`, `.png`, report csv
- Branches:
  - preferred `cv2.ximgproc.thinning`
  - fallback morphological skeleton loop
- Effect: immediate precursor to raster wall seeds for `map.png`

`N22` `e5` `function` `:592-644`

- Callers: `main`
- Consumes: `wall_centerline`, `e2_T`, grid metadata
- Produces: centered competition-frame wall pixels
- Writes: `map_estimate.png`, `e5_final/map_estimate.png`, `e5_raster_report.csv`
- Mutates: `m["e5_center"]`, `m["competition_resolution"]`, `m["competition_size"]`, `m["final_png"]`
- Effect: creates the binary base image later copied to `map.png`

`N23` `validate_final` `function` `:646-675`

- Callers: `main`
- Reads: `map_estimate.png`
- Writes: `final_png_validation.csv`
- Branches:
  - technical pass/fail
  - authority provisional notice
- Effect: validates wall-map contract before victim overlay/export

`N24` `_load_local_module` `function` `:682-688`

- Callers: `run_victim_tracking`, `run_victim_geometry`
- Reads: local Python source files
- Produces: imported module object
- Effect: enables dynamic dependency descent into victim helpers

`N25` `run_victim_yolo` `function` `:690-744`

- Callers: `run_victim_pipeline`
- Loads model: `ultralytics.YOLO(yolo11s.pt)`
- Reads: mission video
- Writes: `victims/v1_yolo11s/detections.csv`
- CPU/GPU: GPU if CUDA available, else CPU
- Effect: sole source of victim image detections

`N26` `run_victim_tracking` `function` `:746-795`

- Callers: `run_victim_pipeline`
- Children: `_load_local_module`, `build_victim_tracks.association_score`
- Reads: YOLO detections csv
- Writes: raw tracks csv, track summary csv
- Branches: empty detections shortcut
- Effect: groups frame detections into temporal victim hypotheses

`N27` `run_victim_geometry` `function` `:797-878`

- Callers: `run_victim_pipeline`
- Children: `_load_local_module`, `victim_pipeline.camera_matrix`, `choose_track_views`, `world_ray`, `robust_triangulation`, `ray_residual`, `reprojection_error`
- Reads: track csv, video metadata
- Writes: `victim_track_geometry.csv`, `triangulated_observations.csv`
- Branches:
  - empty tracks
  - insufficient views
  - triangulation failure
- CPU/GPU: CPU numeric geometry
- Effect: generates 3-D victim candidates in VIO coordinates

`N28` `project_victim_candidates_to_e5` `function` `:880-919`

- Callers: `run_victim_pipeline`
- Consumes: triangulated candidates, `e2_T`, `e5_center`, final raster metadata
- Reads: `victim_track_geometry.csv`, `map_estimate.png`
- Writes: projected candidate csv and debug visualization
- Effect: converts VIO victim points to competition-plane pixel locations

`N29` `validate_victim_geometry` `function` `:922-996`

- Callers: `run_victim_pipeline`
- Reads: projected candidate csv
- Writes: accepted/rejected victim track csvs and validation report
- Branches:
  - empty inputs
  - independent pass/fail gates: inside canvas, views, inliers, depth, reprojection, parallax
- Effect: filters physical-victim candidates that may reach `victim_estimates.csv`

`N30` `merge_duplicate_victims` `function` `:998-1060`

- Callers: `run_victim_pipeline`
- Reads: accepted track csv
- Writes: `unique_victims.csv`, membership csv
- Produces: fused unique victim set using union-find clustering in competition plane
- Effect: deduplicates track-level victims before final export

`N31` `export_final_victims_and_map` `function` `:1062-1113`

- Callers: `run_victim_pipeline`
- Reads: `unique_victims.csv`, `map_estimate.png`
- Writes:
  - `victim_estimates.csv`
  - `map.png`
  - `victims/final_victim_overlay.png`
- Branches: empty victim export vs populated export
- Effect:
  - direct producer of final `victim_estimates.csv`
  - direct producer of final `map.png`

`N32` `run_victim_pipeline` `function` `:1115-1124`

- Callers: `main`
- Children: `N25 -> N31` in fixed order
- Effect: owns all victim-output generation

`N33` `main` `function` `:1127-1145`

- Callers: `__main__`
- Children: `N02`, `N06`, `N09-N23`, optionally `N32`
- Effect: true root orchestration node

### 4.2 MissionData Adapter

`N34` `MissionData.__init__` `method` `prepare_mission_data.py:72-206`

- Callers: `run_vio`
- Reads: video file, IMU CSV
- Children: `_validate_files`, `_validate_video_metadata`, `_validate_raw_imu`, `_normalize_imu`, `_validate_normalized_imu`, `_build_temporal_association`, `_validate_temporal_association`
- Produces: normalized IMU dataframe, camera timestamps, nearest-IMU association, metadata
- Mutates persistent state: `self._cap`, `self.imu`, `self.camera_timestamps`, `self.imu_timestamps`, `self.camera_to_imu`, `self.sync_errors`, `self.metadata`

`N35` `_validate_files` `method` `:212-221`

- Callers: `__init__`
- Reads: filesystem existence

`N36` `_validate_video_metadata` `method` `:223-238`

- Callers: `__init__`
- Guards: fps/frame_count/dimensions sanity

`N37` `_validate_raw_imu` `method` `:240-260`

- Callers: `__init__`
- Guards: required competition CSV columns, minimum rows

`N38` `_normalize_imu` `method` `:263-300`

- Callers: `__init__`
- Transforms: competition CSV columns -> normalized columns `timestamp, ax, ay, az, wx, wy, wz`

`N39` `_validate_normalized_imu` `method` `:302-323`

- Callers: `__init__`
- Guards: finite values, strict timestamp monotonicity

`N40` `_build_temporal_association` `method` `:329-377`

- Callers: `__init__`
- Transforms: camera timestamps -> nearest IMU indices
- Produces: `camera_to_imu`, `sync_errors`

`N41` `_validate_temporal_association` `method` `:379-401`

- Callers: `__init__`
- Guards: worst sync error <= tolerance

`N42` `frames` `method` `:413-444`

- Callers: `run_vio`
- Reads: video sequentially through OpenCV
- Produces: `CameraFrame(index, timestamp, image)` stream

`N43` `imu_interval_for_frame` `method` `:466-501`

- Callers: `run_vio`
- Consumes: frame index
- Produces: IMU rows between previous and current camera timestamps

`N44` `__enter__` `method` `:544-545`

- Callers: `with MissionData(...)`
- Effect: context-manager entry

`N45` `__exit__` / `close` `methods` `:540-553`

- Callers: context manager teardown
- Effect: releases `cv2.VideoCapture`

### 4.3 MSCKF / IMU / Camera / Feature Stack

`N46` `MSCKF.__init__` `method` `src/msckf/MSCKF.py:80-132`

- Callers: `make_msckf`
- Instantiates: `MSCKFState`, `IMU`, `FeatureExtractor`
- Produces persistent state:
  - `state.imu`
  - `state.cameras`
  - covariance and continuous noise matrices
  - feature store and matcher state
- CPU/GPU: feature extractor includes torch/XFeat and may later move to CUDA

`N47` `MSCKF.imu_callback` `method` `:135-145`

- Callers: `run_vio`
- Branches:
  - pre-first-frame: buffer IMU only
  - uninitialized IMU after first frame: initialize then replay buffer
  - initialized: process directly
- Effect: phase-B inertial propagation gate

`N48` `IMU.initialize` `method` `src/msckf/IMU.py:43-60`

- Callers: `MSCKF.imu_callback`
- Consumes: buffered IMU measurements
- Calls: `geometry.skew`
- Produces: initial gravity-aligned `T_W_Ii`
- Mutates: `is_initialized`, `T_W_Ii`

`N49` `MSCKF.process_imu` `method` `MSCKF.py:160-248`

- Callers: `MSCKF.imu_callback`
- Children: `IMU.integrate`, `geometry.skew`
- Mutates:
  - `state.imu.timestamp`, `id`
  - propagated `T_W_Ii`, `v_W_Ii`
  - covariance blocks
  - null-state copies
- CPU/GPU: CPU linear algebra
- Effect: updates VIO pose rows later written to `vio_trajectory.csv`

`N50` `IMU.integrate` `method` `IMU.py:78-100`

- Callers: `MSCKF.process_imu`
- Children: `geometry.skew`, `Isometry3D`
- Transforms: body-frame accel/gyro -> updated world-frame pose and velocity

`N51` `MSCKF.feature_callback` `method` `MSCKF.py:147-158`

- Callers: `run_vio`
- Branches:
  - first image flips `first_measurement_arrived`
  - returns immediately until IMU initialized
  - normal path: augmentation + measurement update + optional pruning
- Effect: camera-state and feature-state update at each frame

`N52` `MSCKF.state_augmentation` `method` `:250-265`

- Callers: `feature_callback`
- Children: `Isometry3D.inv`, `Isometry3D.__mul__`, `Camera`, `geometry.skew`
- Mutates: adds new camera state and grows covariance

`N53` `FeatureExtractor.__init__` `method` `src/msckf/FeatureExtractor.py:47-48`

- Callers: `MSCKF.__init__`
- Instantiates: `XFeat`

`N54` `XFeat.__init__` `method` `src/accelerated_features/modules/xfeat.py:23-46`

- Callers: `FeatureExtractor.__init__`
- Instantiates: `XFeatModel`, `InterpolateSparse2d`
- Loads model: `weights/xfeat.pt`
- Mutates: `self.dev`, `self.net`, `self.top_k`, `self.detection_threshold`, `self.kornia_available`
- CPU/GPU: chooses `cuda` if available else CPU

`N55` `XFeatModel.__init__` `method` `modules/model.py:33-111`

- Callers: `XFeat.__init__`
- Instantiates: backbone blocks, fusion head, keypoint head, fine matcher MLP

`N56` `InterpolateSparse2d.__init__` `method` `modules/interpolator.py:12-15`

- Callers: `XFeat.__init__`, temporary interpolators inside `detectAndCompute`

`N57` `MSCKF.add_camera_measurements` `method` `MSCKF.py:268-453`

- Callers: `feature_callback`
- Children:
  - optionally `FeatureExtractor.extract_features`
  - optionally `FeatureExtractor.match`
  - `Camera.inverse_project_point`
  - `Camera.Ci2W`
  - `Line`
  - `InverseDepthPoint`
- Branches:
  - empty extraction -> return
  - first feature frame -> seed features
  - subsequent frames -> match/update/add features
  - homography-vs-epipolar rejection path per observation
- Mutates:
  - `self.features`
  - `self.last_feature_index`
  - `self.last_camera_measurement`
  - debug images/counters
- CPU/GPU: extraction/matching may run on GPU via XFeat
- Effect: source of landmark tracks later triangulated into world points

`N58` `FeatureExtractor.extract_features` `method` `FeatureExtractor.py:50-60`

- Callers: `MSCKF.add_camera_measurements`
- Child: `XFeat.detectAndCompute`
- Produces: numpy keypoints/descriptors/scores

`N59` `XFeat.detectAndCompute` `method` `xfeat.py:50-103`

- Callers: `FeatureExtractor.extract_features`
- Children: `preprocess_tensor`, `XFeatModel.forward`, `get_kpts_heatmap`, `NMS`, `InterpolateSparse2d.forward`
- Produces: sparse keypoints, scores, descriptors
- CPU/GPU: tensor inference path

`N60` `XFeat.preprocess_tensor` `method` `xfeat.py:219-240`

- Callers: `detectAndCompute`, `extractDense`
- Transforms: image ndarray/tensor -> 4-D float tensor resized to multiples of 32

`N61` `XFeatModel.forward` `method` `model.py:123-154`

- Callers: `XFeat.detectAndCompute`
- Children: `BasicLayer.forward` blocks, `_unfold2d`
- Produces: dense descriptors `feats`, keypoint logits, reliability heatmap

`N62` `BasicLayer.forward` `method` `model.py:24-25`

- Callers: sequential backbone blocks inside `XFeatModel.forward`
- Effect: convolution/batchnorm/relu building block leaf

`N63` `XFeat.get_kpts_heatmap` `method` `xfeat.py:242-247`

- Callers: `detectAndCompute`
- Produces: dense heatmap upsampled from logits

`N64` `XFeat.NMS` `method` `xfeat.py:249-263`

- Callers: `detectAndCompute`
- Produces: sparse candidate keypoint coordinates after local-max suppression

`N65` `InterpolateSparse2d.forward` `method` `interpolator.py:21-33`

- Callers: `XFeat.detectAndCompute`
- Child: `normgrid`
- Produces: descriptor / score samples at sparse coordinates

`N66` `FeatureExtractor.match` `method` `FeatureExtractor.py:62-84`

- Callers: `MSCKF.add_camera_measurements`
- Child: `XFeat.match`
- Produces: matched and unmatched measurement bundles plus indices

`N67` `XFeat.match` `method` `xfeat.py:328-348`

- Callers: `FeatureExtractor.match`
- Produces: mutual-nearest descriptor match index pairs

`N68` `MSCKF.process_features` `method` `MSCKF.py:455-461`

- Callers: `feature_callback`
- Children: `get_valid_features`, `update`, `remove_features`

`N69` `MSCKF.get_valid_features` `method` `:463-515`

- Callers: `process_features`, `prune_poorest_camera_states`
- Children: `angle_between_directions`, `intersection_of_lines`, `Camera.W2Ci`, `Camera.project_point`, `Camera.inverse_project_point`, `Camera.Ci2W`, `InverseDepthPoint.update`
- Branches:
  - lost too early -> discard
  - insufficient parallax -> keep waiting
  - insufficient surviving observations -> discard if lost
  - projection failure after line intersection still keeps feature as valid
- Mutates:
  - trims observation arrays to surviving camera states
  - appends to `estimated_world_points`
- Effect: main path that creates the landmark cloud later written to `vio_world_points.csv`

`N70` `geometry.angle_between_directions` `function` `src/utils/geometry.py:237-256`

- Callers: `MSCKF.get_valid_features`
- Role: parallax test between first and last ray directions

`N71` `geometry.intersection_of_lines` `function` `geometry.py:274-303`

- Callers: `MSCKF.get_valid_features`
- Produces: least-squares 3-D line intersection estimate and covariance-like matrix

`N72` `Camera.inverse_project_point` `method` `src/msckf/Camera.py:30-36`

- Callers: `MSCKF.add_camera_measurements`, `MSCKF.get_valid_features`
- Produces: camera-frame ray direction

`N73` `Camera.Ci2W` `method` `Camera.py:38-44`

- Callers: `MSCKF.add_camera_measurements`, `MSCKF.get_valid_features`, `MSCKF.compute_residual_and_jacobians`
- Produces: world-frame point or versor

`N74` `Camera.W2Ci` `method` `Camera.py:46-52`

- Callers: `MSCKF.get_valid_features`
- Produces: world point expressed in camera frame

`N75` `Camera.project_point` `method` `Camera.py:13-28`

- Callers: `MSCKF.get_valid_features`
- Branches:
  - point behind camera
  - point outside image

`N76` `InverseDepthPoint.update` `method` `geometry.py:69-71`

- Callers: `MSCKF.get_valid_features`
- Children: `update_depth`, `update_m`
- Effect: refreshes inverse-depth parameterization from approximate triangulation

`N77` `MSCKF.update` `method` `MSCKF.py:597-639`

- Callers: `process_features`, `prune_poorest_camera_states`
- Children: `compute_residual_and_jacobians`, `gating_test`, `correct`
- Branches:
  - empty residual set -> return
  - gating rejection per feature
  - QR reduction when measurement dimension exceeds state dimension
- Effect: EKF correction step for IMU and camera states

`N78` `MSCKF.compute_residual_and_jacobians` `method` `:517-579`

- Callers: `MSCKF.update`
- Children: `Camera.Ci2W`, `Camera.compute_jacobians`, `geometry.skew`, `project_on_nullspace`
- Produces: nullspace-projected residuals and Jacobians

`N79` `Camera.compute_jacobians` `method` `Camera.py:54-68`

- Callers: `MSCKF.compute_residual_and_jacobians`
- Produces: measurement Jacobians wrt camera state and feature point

`N80` `MSCKF.project_on_nullspace` `method` `MSCKF.py:581-586`

- Callers: `compute_residual_and_jacobians`
- Child: `scipy.linalg.null_space`
- Produces: feature-eliminated residual system

`N81` `MSCKF.gating_test` `method` `:588-595`

- Callers: `MSCKF.update`
- Child: `scipy.stats.chi2.ppf`
- Produces: boolean gate pass/fail

`N82` `MSCKF.correct` `method` `:641-691`

- Callers: `MSCKF.update`
- Children: `geometry.skew`
- Mutates:
  - covariance
  - IMU orientation, position, velocity, gyro bias, accel bias
  - every camera pose in state window
- Effect: determines corrected VIO trajectory used everywhere downstream

`N83` `MSCKF.prune_poorest_camera_states` `method` `:740-767`

- Callers: `feature_callback`
- Children: `get_valid_features`, `update`, `remove_cameras`
- Branches: selects up to two cameras with lowest feature counts
- Effect: bounded sliding-window maintenance

`N84` `MSCKF.remove_features` `method` `:769-779`

- Callers: `process_features`
- Children: `get_cameras_without_features`, `remove_cameras`
- Mutates: feature store, matcher reference arrays

`N85` `MSCKF.remove_cameras` `method` `:781-863`

- Callers: `remove_features`, `prune_poorest_camera_states`
- Mutates:
  - covariance matrix by deleting camera blocks
  - `state.cameras`
  - feature observation arrays
  - `last_camera_measurement`
- Effect: keeps EKF state bounded and observation arrays aligned

`N86` `MSCKF.get_cameras_without_features` `method` `:865-875`

- Callers: `remove_features`
- Produces: orphan camera states safe to delete

### 4.4 Victim Tracking / Victim Geometry Helpers

`N87` `build_victim_tracks.association_score` `function` `build_victim_tracks.py:94-131`

- Callers: `run_victim_tracking`
- Children: `iou`, `centre_distance`, `bbox_diagonal`, `bbox_area`
- Produces: greedy association score or `None`

`N88` `iou` `function` `build_victim_tracks.py:39-63`

- Callers: `association_score`

`N89` `bbox_area` `function` `:66-72`

- Callers: `association_score`

`N90` `centre_distance` `function` `:75-80`

- Callers: `association_score`

`N91` `bbox_diagonal` `function` `:83-91`

- Callers: `association_score`

`N92` `victim_pipeline.camera_matrix` `function` `victim_pipeline.py:51-58`

- Callers: `run_victim_geometry`
- Produces: same pinhole intrinsics form used for victim ray lifting

`N93` `rotation_from_row` `function` `:61-66`

- Callers: `camera_pose_from_imu`
- Produces: 3x3 rotation from trajectory row

`N94` `normalize` `function` `:69-75`

- Callers: `pixel_to_camera_ray`, `world_ray`, `triangulate_rays`
- Produces: unit vector or `None`

`N95` `camera_pose_from_imu` `function` `:78-107`

- Callers: `world_ray`, `reprojection_error`
- Child: `rotation_from_row`
- Produces: camera rotation and center in world frame using static `R_W_C_STATIC`

`N96` `pixel_to_camera_ray` `function` `:110-122`

- Callers: `world_ray`
- Child: `normalize`
- Produces: camera-frame ray through image pixel

`N97` `world_ray` `function` `:125-135`

- Callers: `run_victim_geometry`
- Children: `pixel_to_camera_ray`, `camera_pose_from_imu`, `normalize`
- Produces: camera center and world-frame ray
- Effect: observation geometry for triangulation

`N98` `triangulate_rays` `function` `:138-183`

- Callers: `robust_triangulation`
- Child: `normalize`
- Produces: least-squares 3-D ray intersection or `None`

`N99` `ray_residual` `function` `:186-189`

- Callers: `robust_triangulation`, `run_victim_geometry`
- Produces: orthogonal ray-to-point residual

`N100` `reprojection_error` `function` `:196-215`

- Callers: `run_victim_geometry`
- Child: `camera_pose_from_imu`
- Produces: pixel reprojection error or `inf`

`N101` `robust_triangulation` `function` `:261-304`

- Callers: `run_victim_geometry`
- Children: `triangulate_rays`, `ray_residual`
- Branches:
  - initial solve failure
  - MAD-based inlier thresholding
  - inliers < 2 -> return initial estimate with all-true mask
  - second fit failure -> fall back to first estimate
- Produces: candidate point and inlier mask

`N102` `choose_track_views` `function` `:307-339`

- Callers: `run_victim_geometry`
- Produces: per-track frame subset with first/last preservation and optional downsampling

### 4.5 Geometry Utility Leaves Reached Indirectly

`N103` `Isometry3D.__mul__` `method` `geometry.py:31-33`

- Callers: `MSCKF.state_augmentation`, camera pose composition paths

`N104` `Isometry3D.inv` `method` `:35-37`

- Callers: `MSCKF.state_augmentation`, `Camera.W2Ci`

`N105` `Isometry3D.transform` `method` `:43-45`

- Callers: `Camera.Ci2W`, `Camera.W2Ci`

`N106` `geometry.skew` `function` `:222-235`

- Callers: `IMU.initialize`, `IMU.integrate`, `MSCKF.process_imu`, `state_augmentation`, `compute_residual_and_jacobians`, `correct`, `Camera.compute_jacobians`
- Role: central algebraic primitive across IMU propagation and EKF linearization

## 5. Control-Flow and Failure Paths

### 5.1 Global

- Negative `--max_frames` raises immediately in `run_vio`.
- `traj.empty` or no world points after Phase B raises `RuntimeError("Insufficient VIO output")`.
- `--vio_only` exits before map and victim branches.
- `--skip_victims` exits after wall-map validation.

### 5.2 GPU / CPU Branches

- `GPU_DEVICE.type != "cuda"`:
  - `configure_xfeat_cuda` prints CPU fallback and returns `False`.
  - `run_vio` calls `ek.feature_callback` without `torch.inference_mode()` wrapper.
- CUDA available:
  - XFeat modules may be moved onto GPU recursively.
  - `torch.cuda.empty_cache`, `torch.cuda.synchronize`, memory metrics enabled.
- `run_victim_yolo` selects device `0` for CUDA else `"cpu"`.

### 5.3 Phase-B Estimator Branches

- Before first image, IMU samples only buffer.
- Before IMU initialization, `feature_callback` returns immediately.
- Empty extracted feature set returns early from `add_camera_measurements`.
- Matched feature can be rejected by:
  - homography threshold when baseline tiny
  - epipolar threshold otherwise
- `get_valid_features` only promotes a feature to update when:
  - it is lost with enough track length, or
  - it has enough parallax
- `update` may discard a feature by chi-square gating.
- Camera-state pruning occurs only when window exceeds `max_number_of_camera_states`.

### 5.4 E2 Branches

- No `cv2.aruco` -> authoritative path disabled.
- Sampled frames without markers contribute nothing.
- Triple-marker records needed for correspondences.
- Fewer than 8 valid VIO/marker pairs -> provisional identity-plus-translation alignment.
- Similarity fit outside scale/residual gates -> provisional alignment.
- `--strict_e2` converts provisional outcome into hard failure.

### 5.5 Victim Branches

- Empty YOLO detection file -> no tracks.
- Empty tracks -> no geometry.
- Fewer than 2 usable views -> `INSUFFICIENT_VIEWS`.
- Failed triangulation -> `TRIANGULATION_FAILED`.
- No triangulated candidates -> no projection or only empty CSV passthrough.
- V5 rejects candidate when any of:
  - outside 600x600
  - too few views
  - too few robust inliers
  - weak positive depth ratio
  - excessive median reprojection
  - weak parallax
- Empty accepted set -> empty merged victim export.

## 6. Data-Flow Graph

### 6.1 From Raw Inputs to `map.png`

1. `video.mp4`
   - Data: compressed camera stream
   - Consumed by: `MissionData`, `e2`, `run_victim_yolo`, `run_victim_geometry` metadata read
2. `IMU.csv`
   - Data: timestamped accelerometer and gyroscope rows
   - Transformed by: `MissionData._normalize_imu`
   - Destination: normalized dataframe columns `timestamp, ax, ay, az, wx, wy, wz`
3. `MissionData.frames()` + `MissionData.imu_interval_for_frame()`
   - Data: `CameraFrame` images and per-frame IMU intervals
   - Destination: `MSCKF.imu_callback`, `MSCKF.feature_callback`
4. IMU measurements
   - Data: `IMUMeasurement(timestamp, angular_velocity, linear_acceleration)`
   - Transformation: `MSCKF.process_imu` + `IMU.integrate`
   - Destination: evolving `state.imu.T_W_Ii`, `state.imu.v_W_Ii`, covariance
5. Video frames
   - Data: BGR image arrays
   - Transformation: `FeatureExtractor.extract_features -> XFeat.detectAndCompute`
   - Destination: keypoints, descriptors, scores
6. Feature tracks
   - Data: `Feature` objects with keypoints, descriptors, scores, camera indices, rays
   - Transformation: matching, line intersection, inverse-depth updates, EKF residual formation
   - Destination: `estimated_world_points`, corrected state
7. Phase-B outputs
   - `vio_trajectory.csv`: per-frame pose dataframe
   - `vio_world_points.csv`: estimated landmark cloud
8. `evidence_grid`
   - Data: accepted 3-D landmarks within `EVIDENCE_R`
   - Transformation: 0.25 m XY binning + z averaging
   - Destination:
     - `ev` metric evidence grid
     - `zm` mean-height grid
9. `world_model`
   - Data: evidence grid
   - Transformation:
     - observed mask
     - N4 inference
     - confidence map
     - provenance map
   - Destination: structural world model dict `m`
10. `free_space`
    - Data: VIO trajectory samples + structural mask
    - Transformation: dilation of trajectory occupancy into corridor
    - Destination: `m["free"]`
11. `occupancy`
    - Data: observed structural cells with finite z, nearest trajectory z
    - Transformation: `|z_struct - z_traj_nearest| <= 0.50 m`, free-space exclusion
    - Destination: `m["occ"]`, `m["nav"]`
12. `e3`
    - Data: occupancy mask
    - Transformation: component analysis, strong-seed extraction, singleton support retention
    - Destination: `m["wall_evidence"]`
13. `e4`
    - Data: wall evidence mask
    - Transformation: thinning / morphological skeletonization
    - Destination: `m["wall_centerline"]`
14. `e2`
    - Data: trajectory + optional ArUco marker observations
    - Transformation: provisional or marker-authoritative SE(2)-like 2-D map alignment
    - Destination: `m["e2_T"]`, `m["e2_authoritative"]`
15. `e5`
    - Data: wall centerline metric coordinates
    - Transformation:
      - metric cell center -> VIO xy
      - VIO xy -> competition xy using `e2_T`
      - center canvas on wall bbox midpoint
      - rasterize at `0.05 m/pixel`
      - dilate to nominal `0.20 m`
    - Destination: `map_estimate.png`
16. `export_final_victims_and_map`
    - Data: grayscale `map_estimate.png`
    - Transformation: direct copy
    - Destination: `map.png`

### 6.2 From Raw Inputs to `victim_estimates.csv`

1. `video.mp4`
   - Data: camera frames
   - Transformation: YOLO person detection
   - Destination: `victims/v1_yolo11s/detections.csv`
2. Detection rows
   - Data: `frame_index, confidence, bbox, center u/v`
   - Transformation: greedy temporal association by `association_score`
   - Destination: `victim_tracks_raw.csv`
3. Track observations + `vio_trajectory.csv`
   - Data: per-track image observations + frame poses
   - Transformation:
     - `choose_track_views`
     - `world_ray`
     - `robust_triangulation`
     - residual / depth / reprojection diagnostics
   - Destination: `victim_track_geometry.csv`
4. Triangulated victim XYZ in VIO frame
   - Transformation:
     - append homogeneous 1
     - multiply by `e2_T`
     - subtract `e5_center`
     - convert to `pixel_x`, `pixel_y`
   - Destination: `victim_candidates_600x600.csv`
5. Projected candidates
   - Transformation: V5 threshold gates + continuous quality score
   - Destination: `accepted_victim_tracks.csv`
6. Accepted tracks
   - Transformation: union-find merge in competition plane within `victim_merge_distance_m`
   - Destination: `unique_victims.csv`
7. Unique victims
   - Transformation: final column renaming / typing
   - Destination: `victim_estimates.csv`

## 7. Output Effect Matrix

| Node | Effect on `map.png` | Effect on `victim_estimates.csv` |
|---|---|---|
| `run_vio` | indirect, foundational | indirect, foundational |
| `evidence_grid` | direct upstream | none |
| `world_model` | direct upstream | none |
| `free_space` | direct upstream | none |
| `occupancy` | direct upstream | none |
| `e2` | direct via coordinate frame | direct via coordinate frame |
| `e3` | direct upstream | none |
| `e4` | direct upstream | none |
| `e5` | direct producer of base raster | direct via `e5_center` and canvas metadata |
| `validate_final` | validates only | none |
| `run_victim_yolo` | none | direct upstream |
| `run_victim_tracking` | none | direct upstream |
| `run_victim_geometry` | none | direct upstream |
| `project_victim_candidates_to_e5` | no mutation; debug only | direct upstream |
| `validate_victim_geometry` | none | direct upstream |
| `merge_duplicate_victims` | none | direct upstream |
| `export_final_victims_and_map` | direct producer of final `map.png` | direct producer of final `victim_estimates.csv` |

## 8. Verified Important Observations

### 8.1 `map.png` is not independently redrawn

- `map.png` is created by copying grayscale `map_estimate.png` in `export_final_victims_and_map`.
- Therefore all wall geometry is finalized before V1-V7 begin.
- Victim annotations are kept out of `map.png` and only appear in debug overlays.

### 8.2 Victim coordinates use the exact same E2 + E5 centering as wall rasterization

- `e5` stores `m["e5_center"]`, `m["competition_resolution"]`, and `m["competition_size"]`.
- `project_victim_candidates_to_e5` reuses those values.
- This is the critical shared transform guaranteeing victim/map coordinate consistency.

### 8.3 E2 may be provisional even when technical map validation passes

- `validate_final` treats `e2_authoritative` as informational, not part of the technical smoke pass.
- So `map.png` can be valid 600x600 binary output while still using provisional VIO-start alignment.

### 8.4 Verified implementation discrepancy in V3 reprojection metric wiring

There is a real source-level mismatch between the wrapper pipeline and the standalone victim geometry helper:

- `victim_pipeline.reprojection_error` signature is:
  - `reprojection_error(X, row, K, u_obs, v_obs)` at `victim_pipeline.py:196-215`
- `run_victim_geometry` calls:
  - `vp.reprojection_error(X, float(det.u), float(det.v), K, pose)` at `main_integrated_gpu_victims.py:854-856`

That argument order is inconsistent with the helper definition.

Practical consequence:

- the call is wrapped in `try/except`
- failures become `inf`
- V5 may therefore reject candidates on reprojection grounds more aggressively than intended

This does not break the wall-map path, but it is part of the reachable victim branch and materially affects `victim_estimates.csv`.

## 9. Minimal Module Dependency Graph

`main_integrated_gpu_victims.py`

- `IMPORTS` `prepare_mission_data.py`
- `IMPORTS` `src/msckf/IMU.py`
- `IMPORTS` `src/msckf/MSCKF.py`
  - `IMPORTS` `src/msckf/Camera.py`
  - `IMPORTS` `src/msckf/IMU.py`
  - `IMPORTS` `src/msckf/FeatureExtractor.py`
    - `IMPORTS` `src/msckf/Camera.py`
    - `IMPORTS` `src/utils/geometry.py`
    - `IMPORTS` `src/accelerated_features/modules/xfeat.py`
      - `IMPORTS` `modules/model.py`
      - `IMPORTS` `modules/interpolator.py`
  - `IMPORTS` `src/utils/geometry.py`
  - `IMPORTS` `src/utils/visualization_utils.py`
- `DYNAMIC_IMPORTS` `build_victim_tracks.py`
- `DYNAMIC_IMPORTS` `victim_pipeline.py`

Notably present but not part of the verified root runtime path:

- `FeatureExtractor.match_frames`
- most of `src/utils/visualization_utils.py`
- dense / LightGlue / star-matching branches in `XFeat`
- `victim_pipeline.main()`
- training/eval code under `src/accelerated_features/modules/*` outside `xfeat.py`, `model.py`, `interpolator.py`

## 10. Bottom-Line Architecture Summary

The root script is not a thin launcher. It owns almost the entire wall-map and victim-export orchestration directly.

The deepest executable chain is:

- mission ingestion
- MSCKF inertial propagation
- XFeat-based visual tracking
- feature-to-line aggregation
- EKF update and sliding-window pruning
- landmark cloud export
- metric evidence grid
- structural/N4 world model
- free-space and occupancy semantics
- wall evidence filtering
- skeletonization
- competition-frame alignment
- exact 600x600 rasterization
- YOLO person detection
- temporal tracking
- multi-view victim triangulation
- competition-frame victim reprojection
- geometric validation
- duplicate fusion
- final `victim_estimates.csv` + `map.png` export

`map.png` depends on Phases `B -> C4 -> C5 -> C6 -> D3 -> E2 -> E3 -> E4 -> E5 -> V7(copy)`.

`victim_estimates.csv` depends on Phases `B -> E2 -> E5 metadata -> V1 -> V2 -> V3 -> V4 -> V5 -> V6 -> V7`.
