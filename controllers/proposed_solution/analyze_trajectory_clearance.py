import numpy as np
import pandas as pd
import cv2

from pathlib import Path


# ================================================================
# PHASE C6B
# TRAJECTORY CLEARANCE + CONSERVATIVE B5/C CORRIDOR DIAGNOSTIC
# ================================================================

TRAJECTORY_FILE = Path("sim_logs/vio_trajectory.csv")

WORLD_MODEL_DIR = Path("sim_logs/world_model")
STRUCTURAL_FILE = WORLD_MODEL_DIR / "structural_mask.npy"
METADATA_FILE = WORLD_MODEL_DIR / "metric_grid_metadata.csv"

C6A_DIR = Path("sim_logs/c6_free_space_comparison")

OUTPUT_DIR = Path(
    "sim_logs/c6_trajectory_clearance"
)


# ----------------------------------------------------------------
# Candidate corridor radii from C6A
# ----------------------------------------------------------------

CORRIDOR_RADII_M = [
    0.25,
    0.50,
    0.75,
    1.00,
]


# ================================================================
# METADATA
# ================================================================

def load_metadata(path):

    if not path.exists():
        return {}

    df = pd.read_csv(path)

    if {"parameter", "value"}.issubset(df.columns):

        return {
            str(row["parameter"]): row["value"]
            for _, row in df.iterrows()
        }

    if len(df.columns) >= 2:

        return {
            str(row.iloc[0]): row.iloc[1]
            for _, row in df.iterrows()
        }

    return {}


def find_float(meta, names):

    for name in names:

        if name in meta:

            try:
                return float(meta[name])

            except Exception:
                pass

    return None


# ================================================================
# WORLD -> GRID
# ================================================================

def world_to_grid(
    x,
    y,
    x_min,
    y_min,
    resolution,
):

    gx = np.floor(
        (x - x_min) / resolution
    ).astype(np.int64)

    gy = np.floor(
        (y - y_min) / resolution
    ).astype(np.int64)

    return gx, gy


# ================================================================
# SAVE DIAGNOSTIC IMAGE
# ================================================================

def save_map(
    path,
    structural,
    free=None,
    trajectory=None,
):

    image = np.zeros(
        structural.shape,
        dtype=np.uint8,
    )

    # Unknown
    image[:] = 0

    # FREE candidate
    if free is not None:
        image[free] = 100

    # Structural evidence
    image[structural] = 255

    # Trajectory
    if trajectory is not None:
        image[trajectory] = 180

    image = np.flipud(image)

    cv2.imwrite(
        str(path),
        image,
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 94)
    print("PHASE C6B : TRAJECTORY CLEARANCE / FREE-SPACE SAFETY DIAGNOSTIC")
    print("=" * 94)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ============================================================
    # LOAD STRUCTURAL WORLD MODEL
    # ============================================================

    if not STRUCTURAL_FILE.exists():

        raise FileNotFoundError(
            f"Missing structural map: {STRUCTURAL_FILE}"
        )

    structural = np.load(
        STRUCTURAL_FILE
    ).astype(bool)

    h, w = structural.shape

    # ============================================================
    # LOAD TRAJECTORY
    # ============================================================

    traj_df = pd.read_csv(
        TRAJECTORY_FILE
    )

    trajectory = traj_df[
        ["x", "y", "z"]
    ].to_numpy(
        dtype=np.float64
    )

    finite = np.all(
        np.isfinite(trajectory),
        axis=1,
    )

    trajectory = trajectory[
        finite
    ]

    # ============================================================
    # METADATA
    # ============================================================

    meta = load_metadata(
        METADATA_FILE
    )

    resolution = find_float(
        meta,
        [
            "resolution",
            "resolution_m_per_cell",
            "metric_resolution",
            "grid_resolution",
        ],
    )

    x_min = find_float(
        meta,
        [
            "x_min",
            "xmin",
            "min_x",
        ],
    )

    y_min = find_float(
        meta,
        [
            "y_min",
            "ymin",
            "min_y",
        ],
    )

    metadata_fallback = False

    if resolution is None:
        resolution = 0.25
        metadata_fallback = True

    if x_min is None:
        x_min = -43.660635
        metadata_fallback = True

    if y_min is None:
        y_min = -18.158509
        metadata_fallback = True

    print("\nINPUT")
    print("-" * 94)

    print(
        "Grid                     :",
        structural.shape
    )

    print(
        "Resolution               :",
        resolution,
        "m/cell"
    )

    print(
        "Trajectory poses         :",
        len(trajectory)
    )

    print(
        "Structural cells         :",
        int(
            np.count_nonzero(
                structural
            )
        )
    )

    print(
        "Metadata fallback        :",
        metadata_fallback
    )

    # ============================================================
    # TRAJECTORY GRID
    # ============================================================

    gx, gy = world_to_grid(
        trajectory[:, 0],
        trajectory[:, 1],
        x_min,
        y_min,
        resolution,
    )

    valid = (
        (gx >= 0)
        & (gx < w)
        & (gy >= 0)
        & (gy < h)
    )

    gx_valid = gx[
        valid
    ]

    gy_valid = gy[
        valid
    ]

    trajectory_grid = np.zeros(
        structural.shape,
        dtype=bool,
    )

    trajectory_grid[
        gy_valid,
        gx_valid,
    ] = True

    print("\nTRAJECTORY GRID")
    print("-" * 94)

    print(
        "Poses inside map         :",
        int(
            np.count_nonzero(
                valid
            )
        ),
        "/",
        len(trajectory)
    )

    print(
        "Unique trajectory cells  :",
        int(
            np.count_nonzero(
                trajectory_grid
            )
        )
    )

    # ============================================================
    # DISTANCE TO STRUCTURAL EVIDENCE
    # ============================================================
    #
    # OpenCV distanceTransform computes distance for non-zero
    # pixels to nearest zero pixel.
    #
    # Therefore:
    #
    # structural = zero
    # non-structural = one
    #
    # gives distance to nearest structural evidence.
    # ============================================================

    distance_input = (
        ~structural
    ).astype(
        np.uint8
    )

    distance_cells = cv2.distanceTransform(
        distance_input,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )

    distance_m = (
        distance_cells
        * float(resolution)
    )

    # Pose-by-pose clearance
    pose_clearance = np.full(
        len(trajectory),
        np.nan,
        dtype=np.float64,
    )

    valid_indices = np.where(
        valid
    )[0]

    pose_clearance[
        valid_indices
    ] = distance_m[
        gy_valid,
        gx_valid,
    ]

    finite_clearance = pose_clearance[
        np.isfinite(
            pose_clearance
        )
    ]

    print("\nTRAJECTORY -> NEAREST STRUCTURAL EVIDENCE")
    print("-" * 94)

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
            f"{q:3d}% clearance           : "
            f"{np.percentile(finite_clearance, q):.6f} m"
        )

    print(
        "Mean clearance           :",
        float(
            np.mean(
                finite_clearance
            )
        ),
        "m"
    )

    # ============================================================
    # CLEARANCE THRESHOLD COUNTS
    # ============================================================

    print("\nPOSE CLEARANCE THRESHOLDS")
    print("-" * 94)

    for radius in CORRIDOR_RADII_M:

        count = int(
            np.count_nonzero(
                finite_clearance
                >= radius
            )
        )

        pct = (
            100.0
            * count
            / len(finite_clearance)
        )

        print(
            f"clearance >= {radius:4.2f} m : "
            f"{count:5d} / {len(finite_clearance)} "
            f"({pct:7.3f}%)"
        )

    # ============================================================
    # EXACT TRAJECTORY-STRUCTURE COLLISIONS
    # ============================================================

    pose_on_structure = np.zeros(
        len(trajectory),
        dtype=bool,
    )

    pose_on_structure[
        valid_indices
    ] = structural[
        gy_valid,
        gx_valid,
    ]

    collision_count = int(
        np.count_nonzero(
            pose_on_structure
        )
    )

    print("\nTRAJECTORY / STRUCTURAL CONFLICT")
    print("-" * 94)

    print(
        "Trajectory poses directly"
        " on structural cells :",
        collision_count
    )

    print(
        "Conflict fraction        :",
        f"{100.0 * collision_count / len(trajectory):.3f}%"
    )

    # ============================================================
    # C CORRIDOR SAFETY ANALYSIS
    # ============================================================

    print("\n" + "=" * 94)
    print("OPTION C : CORRIDOR GEOMETRIC SAFETY")
    print("=" * 94)

    C_results = {}

    trajectory_u8 = trajectory_grid.astype(
        np.uint8
    )

    for radius in CORRIDOR_RADII_M:

        radius_cells = int(
            np.ceil(
                radius / resolution
            )
        )

        kernel_size = (
            2 * radius_cells + 1
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (
                kernel_size,
                kernel_size,
            ),
        )

        corridor = cv2.dilate(
            trajectory_u8,
            kernel,
        ).astype(bool)

        candidate_cells = int(
            np.count_nonzero(
                corridor
            )
        )

        structural_overlap = (
            corridor
            & structural
        )

        overlap_count = int(
            np.count_nonzero(
                structural_overlap
            )
        )

        safe_free = (
            corridor
            & ~structural
        )

        safe_free_count = int(
            np.count_nonzero(
                safe_free
            )
        )

        overlap_fraction = (
            100.0
            * overlap_count
            / candidate_cells
            if candidate_cells
            else 0.0
        )

        free_fraction = (
            100.0
            * safe_free_count
            / structural.size
        )

        C_results[radius] = {
            "corridor": corridor,
            "safe_free": safe_free,
            "candidate": candidate_cells,
            "overlap": overlap_count,
            "overlap_pct": overlap_fraction,
            "free": safe_free_count,
            "free_pct": free_fraction,
        }

        print(
            f"\nCorridor radius : {radius:.2f} m"
        )

        print("-" * 72)

        print(
            "Candidate cells       :",
            candidate_cells
        )

        print(
            "Structural conflicts  :",
            overlap_count
        )

        print(
            "Conflict / corridor   :",
            f"{overlap_fraction:.3f}%"
        )

        print(
            "Protected FREE cells  :",
            safe_free_count
        )

        print(
            "FREE map fraction     :",
            f"{free_fraction:.3f}%"
        )

        name = str(radius).replace(
            ".",
            "p"
        )

        np.save(
            OUTPUT_DIR
            / f"corridor_{name}m_safe_free.npy",
            safe_free,
        )

        save_map(
            OUTPUT_DIR
            / f"corridor_{name}m.png",
            structural,
            safe_free,
            trajectory_grid,
        )

    # ============================================================
    # LOAD B5 FROM C6A
    # ============================================================

    B5_FILE = (
        C6A_DIR
        / "option_B_free_5p0m.npy"
    )

    print("\n" + "=" * 94)
    print("B5 SECONDARY-EVIDENCE ANALYSIS")
    print("=" * 94)

    if B5_FILE.exists():

        b5 = np.load(
            B5_FILE
        ).astype(bool)

        if b5.shape != structural.shape:

            raise RuntimeError(
                "B5 grid shape mismatch."
            )

        b5_count = int(
            np.count_nonzero(
                b5
            )
        )

        print(
            "B5 FREE cells           :",
            b5_count
        )

        print("\nB5 overlap with C corridors")
        print("-" * 94)

        for radius in CORRIDOR_RADII_M:

            c = C_results[
                radius
            ]["safe_free"]

            intersection = (
                b5 & c
            )

            union = (
                b5 | c
            )

            intersection_count = int(
                np.count_nonzero(
                    intersection
                )
            )

            union_count = int(
                np.count_nonzero(
                    union
                )
            )

            c_count = int(
                np.count_nonzero(
                    c
                )
            )

            b_supported = (
                100.0
                * intersection_count
                / b5_count
                if b5_count
                else 0.0
            )

            c_supported = (
                100.0
                * intersection_count
                / c_count
                if c_count
                else 0.0
            )

            jaccard = (
                intersection_count
                / union_count
                if union_count
                else 1.0
            )

            print(
                f"C={radius:4.2f}m : "
                f"intersection={intersection_count:5d} | "
                f"B5 supported={b_supported:7.3f}% | "
                f"C supported={c_supported:7.3f}% | "
                f"Jaccard={jaccard:.4f}"
            )

        # ========================================================
        # CONSERVATIVE HYBRID D CANDIDATES
        # ========================================================
        #
        # Important:
        #
        # D is NOT union(B5, C).
        #
        # We only accept B5 cells that lie inside a trajectory
        # corridor.
        #
        # Thus:
        #
        # D = C_safe ∩ B5
        #
        # This is intentionally very conservative.
        # ========================================================

        print("\n" + "=" * 94)
        print("OPTION D : DOUBLE-SUPPORTED FREE CORE")
        print("=" * 94)

        for radius in CORRIDOR_RADII_M:

            c = C_results[
                radius
            ]["safe_free"]

            d = (
                c
                & b5
            )

            d_count = int(
                np.count_nonzero(
                    d
                )
            )

            map_pct = (
                100.0
                * d_count
                / structural.size
            )

            c_retained = (
                100.0
                * d_count
                / np.count_nonzero(c)
                if np.count_nonzero(c)
                else 0.0
            )

            print(
                f"\nD using C={radius:.2f}m"
            )

            print("-" * 72)

            print(
                "Double-supported cells:",
                d_count
            )

            print(
                "Map fraction          :",
                f"{map_pct:.3f}%"
            )

            print(
                "C FREE retained       :",
                f"{c_retained:.3f}%"
            )

            name = str(radius).replace(
                ".",
                "p"
            )

            np.save(
                OUTPUT_DIR
                / f"hybrid_D_{name}m.npy",
                d,
            )

            save_map(
                OUTPUT_DIR
                / f"hybrid_D_{name}m.png",
                structural,
                d,
                trajectory_grid,
            )

    else:

        print(
            "B5 diagnostic file not found:"
        )

        print(
            B5_FILE
        )

        print(
            "Option D comparison skipped."
        )

    # ============================================================
    # CLEARANCE CSV
    # ============================================================

    clearance_df = pd.DataFrame({
        "trajectory_index":
            np.arange(
                len(trajectory)
            ),

        "x":
            trajectory[:, 0],

        "y":
            trajectory[:, 1],

        "z":
            trajectory[:, 2],

        "inside_metric_grid":
            valid,

        "clearance_to_structure_m":
            pose_clearance,

        "trajectory_on_structure":
            pose_on_structure,
    })

    clearance_df.to_csv(
        OUTPUT_DIR
        / "trajectory_clearance.csv",
        index=False,
    )

    np.save(
        OUTPUT_DIR
        / "distance_to_structure_m.npy",
        distance_m,
    )

    np.save(
        OUTPUT_DIR
        / "trajectory_grid.npy",
        trajectory_grid,
    )

    save_map(
        OUTPUT_DIR
        / "trajectory_vs_structure.png",
        structural,
        None,
        trajectory_grid,
    )

    # ============================================================
    # FINAL
    # ============================================================

    print("\n" + "=" * 94)
    print("INTERPRETATION")
    print("=" * 94)

    print("""
This diagnostic answers four separate questions:

1. How close does the estimated trajectory actually pass to
   structural evidence?

2. How aggressively do C corridor candidates intersect structure?

3. How much of C is independently supported by conservative B5 rays?

4. How much FREE space survives if BOTH C and B5 must agree?

Do NOT automatically select the radius with the largest FREE area.

A larger corridor increases coverage but also makes a stronger
geometric claim about traversable space.

Option D is deliberately an intersection, not a union.
Therefore D measures a high-confidence FREE core rather than
trying to maximize coverage.
""")

    print("IMPORTANT")
    print("-" * 94)

    print(
        "No B/C/D option has been selected."
    )

    print(
        "No structural evidence was modified."
    )

    print(
        "No unknown cell was globally classified FREE."
    )

    print(
        "No final occupancy threshold was applied."
    )

    print(
        "No 600x600 competition map was generated."
    )

    print("\nOUTPUT")
    print("-" * 94)

    print(
        OUTPUT_DIR.resolve()
    )

    print("\n" + "=" * 94)
    print("PHASE C6B DIAGNOSTIC COMPLETE")
    print("=" * 94)


if __name__ == "__main__":
    main()