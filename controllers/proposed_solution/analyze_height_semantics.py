import numpy as np
import pandas as pd
import cv2
from pathlib import Path


# =============================================================================
# PHASE C6C
# HEIGHT SEMANTICS / XY STRUCTURAL-EVIDENCE DIAGNOSTIC
#
# PURPOSE
# -------
# Determine whether XY structural evidence that overlaps the VIO trajectory
# can be explained by vertical (Z) separation.
#
# IMPORTANT
# ---------
# This script is DIAGNOSTIC ONLY.
# It does NOT:
#   - remove structural cells
#   - classify obstacles
#   - classify FREE space
#   - modify the world model
#   - select a height threshold
#   - generate the final 600x600 map
# =============================================================================


TRAJ_FILE = Path("sim_logs/vio_trajectory.csv")
WORLD_DIR = Path("sim_logs/world_model")

STRUCTURAL_FILE = WORLD_DIR / "structural_mask.npy"
OBSERVED_FILE = WORLD_DIR / "observed_mask.npy"
INFERRED_FILE = WORLD_DIR / "n4_inferred_mask.npy"
Z_MEAN_FILE = WORLD_DIR / "z_mean.npy"
METADATA_FILE = WORLD_DIR / "metric_grid_metadata.csv"

OUT_DIR = Path("sim_logs/c6_height_semantics")


# Fallback values are ONLY for diagnostic robustness.
# We explicitly report if they are used.
FALLBACK_RESOLUTION = 0.25
FALLBACK_X_MIN = -43.660635
FALLBACK_Y_MIN = -18.158509


# =============================================================================
# METADATA
# =============================================================================

def load_metadata(path):
    if not path.exists():
        return {}

    df = pd.read_csv(path)

    result = {}

    if {"parameter", "value"}.issubset(df.columns):
        for _, row in df.iterrows():
            result[str(row["parameter"])] = row["value"]

    elif len(df.columns) >= 2:
        for _, row in df.iterrows():
            result[str(row.iloc[0])] = row.iloc[1]

    return result


def get_float(meta, candidates):
    for key in candidates:
        if key in meta:
            try:
                return float(meta[key])
            except Exception:
                pass

    return None


# =============================================================================
# WORLD -> GRID
# =============================================================================

def world_to_grid(x, y, x_min, y_min, resolution):
    gx = np.floor((x - x_min) / resolution).astype(np.int64)
    gy = np.floor((y - y_min) / resolution).astype(np.int64)

    return gx, gy


# =============================================================================
# STATISTICS
# =============================================================================

def print_distribution(title, values):

    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    print("\n" + title)
    print("-" * 88)

    if len(values) == 0:
        print("No finite values.")
        return

    for q in [
        0,
        1,
        5,
        10,
        25,
        50,
        75,
        90,
        95,
        99,
        100,
    ]:
        print(
            f"{q:3d}% : "
            f"{np.percentile(values, q):12.6f}"
        )

    print(f"Mean : {np.mean(values):12.6f}")
    print(f"Std  : {np.std(values):12.6f}")


# =============================================================================
# VISUALIZATION
# =============================================================================

def save_visualization(
    path,
    structural,
    trajectory_grid,
    overlap,
):

    image = np.zeros(
        structural.shape,
        dtype=np.uint8,
    )

    # Structural
    image[structural] = 100

    # Trajectory
    image[trajectory_grid] = 180

    # Exact trajectory/structure XY overlap
    image[overlap] = 255

    image = np.flipud(image)

    cv2.imwrite(
        str(path),
        image,
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 88)
    print("PHASE C6C : HEIGHT SEMANTICS / XY STRUCTURAL OVERLAP")
    print("=" * 88)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # LOAD WORLD MODEL
    # -------------------------------------------------------------------------

    structural = np.load(
        STRUCTURAL_FILE
    ).astype(bool)

    observed = np.load(
        OBSERVED_FILE
    ).astype(bool)

    inferred = np.load(
        INFERRED_FILE
    ).astype(bool)

    z_mean = np.load(
        Z_MEAN_FILE
    ).astype(np.float64)

    if not (
        structural.shape
        == observed.shape
        == inferred.shape
        == z_mean.shape
    ):
        raise RuntimeError(
            "World-model array shapes do not match."
        )

    h, w = structural.shape

    # -------------------------------------------------------------------------
    # LOAD TRAJECTORY
    # -------------------------------------------------------------------------

    traj_df = pd.read_csv(
        TRAJ_FILE
    )

    trajectory = traj_df[
        ["x", "y", "z"]
    ].to_numpy(
        dtype=np.float64
    )

    finite_traj = np.all(
        np.isfinite(trajectory),
        axis=1,
    )

    trajectory = trajectory[
        finite_traj
    ]

    # -------------------------------------------------------------------------
    # METADATA
    # -------------------------------------------------------------------------

    meta = load_metadata(
        METADATA_FILE
    )

    resolution = get_float(
        meta,
        [
            "resolution",
            "resolution_m_per_cell",
            "metric_resolution",
            "grid_resolution",
        ],
    )

    x_min = get_float(
        meta,
        [
            "x_min",
            "xmin",
            "min_x",
        ],
    )

    y_min = get_float(
        meta,
        [
            "y_min",
            "ymin",
            "min_y",
        ],
    )

    fallback_resolution = False
    fallback_x = False
    fallback_y = False

    if resolution is None:
        resolution = FALLBACK_RESOLUTION
        fallback_resolution = True

    if x_min is None:
        x_min = FALLBACK_X_MIN
        fallback_x = True

    if y_min is None:
        y_min = FALLBACK_Y_MIN
        fallback_y = True

    print("\nINPUT")
    print("-" * 88)

    print("Grid                    :", structural.shape)
    print("Resolution              :", resolution, "m/cell")
    print("X minimum               :", x_min)
    print("Y minimum               :", y_min)
    print("Trajectory poses        :", len(trajectory))

    print(
        "Structural cells        :",
        int(np.count_nonzero(structural))
    )

    print(
        "Observed cells          :",
        int(np.count_nonzero(observed))
    )

    print(
        "N4 inferred cells       :",
        int(np.count_nonzero(inferred))
    )

    print("\nMETADATA STATUS")
    print("-" * 88)

    print(
        "Resolution fallback     :",
        fallback_resolution
    )

    print(
        "X minimum fallback      :",
        fallback_x
    )

    print(
        "Y minimum fallback      :",
        fallback_y
    )

    # -------------------------------------------------------------------------
    # Z-MEAN AVAILABILITY
    # -------------------------------------------------------------------------

    z_valid = np.isfinite(z_mean)

    structural_z_valid = (
        structural
        & z_valid
    )

    print("\nZ METADATA")
    print("-" * 88)

    print(
        "Finite Z cells          :",
        int(np.count_nonzero(z_valid))
    )

    print(
        "Structural cells with Z :",
        int(np.count_nonzero(structural_z_valid))
    )

    print(
        "Structural Z coverage   :",
        f"{100.0 * np.count_nonzero(structural_z_valid) / max(1, np.count_nonzero(structural)):.3f}%"
    )

    print_distribution(
        "STRUCTURAL CELL Z DISTRIBUTION",
        z_mean[
            structural_z_valid
        ],
    )

    # -------------------------------------------------------------------------
    # TRAJECTORY GRID
    # -------------------------------------------------------------------------

    gx, gy = world_to_grid(
        trajectory[:, 0],
        trajectory[:, 1],
        x_min,
        y_min,
        resolution,
    )

    inside = (
        (gx >= 0)
        & (gx < w)
        & (gy >= 0)
        & (gy < h)
    )

    inside_idx = np.where(
        inside
    )[0]

    gx_inside = gx[
        inside
    ]

    gy_inside = gy[
        inside
    ]

    trajectory_grid = np.zeros(
        structural.shape,
        dtype=bool,
    )

    trajectory_grid[
        gy_inside,
        gx_inside
    ] = True

    trajectory_structure_overlap = (
        trajectory_grid
        & structural
    )

    print("\nTRAJECTORY XY")
    print("-" * 88)

    print(
        "Poses inside grid       :",
        len(inside_idx),
        "/",
        len(trajectory)
    )

    print(
        "Unique trajectory cells :",
        int(np.count_nonzero(trajectory_grid))
    )

    print(
        "Unique overlapping cells:",
        int(np.count_nonzero(trajectory_structure_overlap))
    )

    # -------------------------------------------------------------------------
    # POSE-LEVEL Z DIFFERENCE
    #
    # For each trajectory pose whose XY cell has structural evidence:
    #
    # delta_z = structural mean Z - trajectory Z
    #
    # abs_delta_z tells us whether the XY collision may simply be caused
    # by vertical projection.
    # -------------------------------------------------------------------------

    pose_structural = np.zeros(
        len(trajectory),
        dtype=bool,
    )

    pose_structural[
        inside_idx
    ] = structural[
        gy_inside,
        gx_inside
    ]

    pose_has_z = np.zeros(
        len(trajectory),
        dtype=bool,
    )

    pose_has_z[
        inside_idx
    ] = z_valid[
        gy_inside,
        gx_inside
    ]

    comparable = (
        pose_structural
        & pose_has_z
    )

    comparable_idx = np.where(
        comparable
    )[0]

    delta_z = np.full(
        len(trajectory),
        np.nan,
        dtype=np.float64,
    )

    if len(comparable_idx) > 0:

        delta_z[
            comparable_idx
        ] = (
            z_mean[
                gy[comparable_idx],
                gx[comparable_idx]
            ]
            - trajectory[
                comparable_idx,
                2
            ]
        )

    abs_delta_z = np.abs(
        delta_z
    )

    print("\nPOSE-LEVEL XY STRUCTURAL OVERLAP")
    print("-" * 88)

    print(
        "Trajectory poses on structural XY :",
        int(np.count_nonzero(pose_structural))
    )

    print(
        "Overlapping poses with usable Z   :",
        len(comparable_idx)
    )

    print_distribution(
        "SIGNED DELTA-Z : STRUCTURE_Z - TRAJECTORY_Z",
        delta_z[
            comparable
        ],
    )

    print_distribution(
        "ABSOLUTE DELTA-Z",
        abs_delta_z[
            comparable
        ],
    )

    # -------------------------------------------------------------------------
    # NO THRESHOLD IS SELECTED.
    #
    # These are merely reference bands so we can understand the distribution.
    # -------------------------------------------------------------------------

    reference_bands = [
        0.10,
        0.25,
        0.50,
        0.75,
        1.00,
        1.50,
        2.00,
        3.00,
        5.00,
    ]

    print("\nABSOLUTE HEIGHT-SEPARATION REFERENCE BANDS")
    print("-" * 88)

    finite_dz = abs_delta_z[
        comparable
    ]

    for threshold in reference_bands:

        count_le = int(
            np.count_nonzero(
                finite_dz <= threshold
            )
        )

        count_gt = int(
            np.count_nonzero(
                finite_dz > threshold
            )
        )

        pct_le = (
            100.0
            * count_le
            / len(finite_dz)
            if len(finite_dz)
            else 0.0
        )

        pct_gt = (
            100.0
            * count_gt
            / len(finite_dz)
            if len(finite_dz)
            else 0.0
        )

        print(
            f"|dZ| <= {threshold:4.2f} m : "
            f"{count_le:5d} ({pct_le:7.3f}%)"
            f"     "
            f"|dZ| > {threshold:4.2f} m : "
            f"{count_gt:5d} ({pct_gt:7.3f}%)"
        )

    # -------------------------------------------------------------------------
    # OBSERVED VS N4 OVERLAP
    # -------------------------------------------------------------------------

    pose_observed = np.zeros(
        len(trajectory),
        dtype=bool,
    )

    pose_inferred = np.zeros(
        len(trajectory),
        dtype=bool,
    )

    pose_observed[
        inside_idx
    ] = observed[
        gy_inside,
        gx_inside
    ]

    pose_inferred[
        inside_idx
    ] = inferred[
        gy_inside,
        gx_inside
    ]

    print("\nPROVENANCE OF TRAJECTORY XY OVERLAPS")
    print("-" * 88)

    print(
        "Direct-observation overlap poses :",
        int(np.count_nonzero(pose_observed))
    )

    print(
        "N4-inferred overlap poses        :",
        int(np.count_nonzero(pose_inferred))
    )

    # -------------------------------------------------------------------------
    # UNIQUE-CELL ANALYSIS
    #
    # Pose-level numbers can be dominated by repeatedly visiting the same cell.
    # Therefore also analyse each unique trajectory cell once.
    # -------------------------------------------------------------------------

    traj_cells_y, traj_cells_x = np.where(
        trajectory_grid
    )

    unique_structural = structural[
        traj_cells_y,
        traj_cells_x
    ]

    unique_z_valid = z_valid[
        traj_cells_y,
        traj_cells_x
    ]

    unique_comparable = (
        unique_structural
        & unique_z_valid
    )

    # Build representative trajectory Z for each trajectory cell:
    # median Z of all poses occupying that cell.
    cell_pose_z = {}

    for i in inside_idx:

        key = (
            int(gy[i]),
            int(gx[i])
        )

        cell_pose_z.setdefault(
            key,
            []
        ).append(
            float(trajectory[i, 2])
        )

    unique_delta_z = []

    for cy, cx in zip(
        traj_cells_y,
        traj_cells_x
    ):

        if not structural[
            cy,
            cx
        ]:
            continue

        if not z_valid[
            cy,
            cx
        ]:
            continue

        key = (
            int(cy),
            int(cx)
        )

        local_traj_z = np.median(
            cell_pose_z[
                key
            ]
        )

        unique_delta_z.append(
            z_mean[
                cy,
                cx
            ]
            - local_traj_z
        )

    unique_delta_z = np.asarray(
        unique_delta_z,
        dtype=np.float64,
    )

    print("\nUNIQUE TRAJECTORY-CELL ANALYSIS")
    print("-" * 88)

    print(
        "Unique trajectory cells          :",
        len(traj_cells_x)
    )

    print(
        "Unique structural-overlap cells  :",
        int(np.count_nonzero(unique_structural))
    )

    print(
        "Comparable overlap cells         :",
        len(unique_delta_z)
    )

    print_distribution(
        "UNIQUE-CELL SIGNED DELTA-Z",
        unique_delta_z,
    )

    print_distribution(
        "UNIQUE-CELL ABSOLUTE DELTA-Z",
        np.abs(
            unique_delta_z
        ),
    )

    # -------------------------------------------------------------------------
    # EXPORT
    # -------------------------------------------------------------------------

    result_df = pd.DataFrame({
        "trajectory_index":
            np.arange(
                len(trajectory)
            ),

        "x":
            trajectory[:, 0],

        "y":
            trajectory[:, 1],

        "trajectory_z":
            trajectory[:, 2],

        "inside_metric_grid":
            inside,

        "structural_xy_overlap":
            pose_structural,

        "observed_xy_overlap":
            pose_observed,

        "n4_xy_overlap":
            pose_inferred,

        "structural_z_available":
            pose_has_z,

        "structural_minus_trajectory_z":
            delta_z,

        "absolute_delta_z":
            abs_delta_z,
    })

    result_df.to_csv(
        OUT_DIR
        / "trajectory_height_semantics.csv",
        index=False,
    )

    np.save(
        OUT_DIR
        / "trajectory_grid.npy",
        trajectory_grid,
    )

    np.save(
        OUT_DIR
        / "trajectory_structural_overlap.npy",
        trajectory_structure_overlap,
    )

    save_visualization(
        OUT_DIR
        / "trajectory_structural_overlap.png",
        structural,
        trajectory_grid,
        trajectory_structure_overlap,
    )

    # -------------------------------------------------------------------------
    # FINAL REPORT
    # -------------------------------------------------------------------------

    print("\n" + "=" * 88)
    print("INTERPRETATION RULE")
    print("=" * 88)

    print("""
This diagnostic deliberately does NOT choose an obstacle-height threshold.

The key question is whether the very high XY trajectory/structure overlap
seen in C6B is primarily:

A) genuine same-height structural conflict,

or

B) a consequence of collapsing vertically separated 3D landmarks into
   the same 2D XY cells.

If a substantial fraction of overlapping cells has meaningful vertical
separation from the trajectory, then structural_mask must NOT be treated
as a direct obstacle mask.

The final navigation representation can still remain fully 2D.
Z is being used only to interpret the semantics of 2D evidence.
""")

    print("IMPORTANT")
    print("-" * 88)

    print("No Z threshold has been selected.")
    print("No structural cells were removed.")
    print("No obstacle mask was generated.")
    print("No FREE-space model was selected.")
    print("No existing world-model arrays were modified.")
    print("No final 600x600 map was generated.")

    print("\nOUTPUT")
    print("-" * 88)
    print(OUT_DIR.resolve())

    print("\n" + "=" * 88)
    print("PHASE C6C DIAGNOSTIC COMPLETE")
    print("=" * 88)


if __name__ == "__main__":
    main()