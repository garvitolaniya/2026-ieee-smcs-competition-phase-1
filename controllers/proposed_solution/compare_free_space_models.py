import numpy as np
import pandas as pd
import cv2

from pathlib import Path


# ================================================================
# PHASE C6A
# B vs C FREE-SPACE CONSTRUCTION DIAGNOSTIC
# ================================================================

TRAJECTORY_FILE = Path(
    "sim_logs/vio_trajectory.csv"
)

POINTS_FILE = Path(
    "sim_logs/vio_world_points.csv"
)

WORLD_MODEL_DIR = Path(
    "sim_logs/world_model"
)

STRUCTURAL_FILE = WORLD_MODEL_DIR / "structural_mask.npy"

METADATA_FILE = WORLD_MODEL_DIR / "metric_grid_metadata.csv"

OUTPUT_DIR = Path(
    "sim_logs/c6_free_space_comparison"
)


# ================================================================
# CONFIGURATION
# ================================================================

# Must remain identical to C4/C5 evidence gate.
MAPPING_EVIDENCE_RADIUS_M = 30.0

# Corridor candidates for option C.
# These are DIAGNOSTIC only.
CORRIDOR_RADII_M = [
    0.25,
    0.50,
    0.75,
    1.00,
]

# For B, avoid casting rays from landmarks whose nearest trajectory
# association is extremely distant.
#
# We compare multiple association limits rather than choosing one.
RAY_ASSOCIATION_LIMITS_M = [
    5.0,
    10.0,
    20.0,
    30.0,
]


# ================================================================
# METADATA
# ================================================================

def load_metric_metadata(path):

    df = pd.read_csv(path)

    # Handle both:
    # parameter,value
    # and other simple two-column metadata formats.

    if {"parameter", "value"}.issubset(df.columns):

        data = {
            str(row["parameter"]): row["value"]
            for _, row in df.iterrows()
        }

    elif len(df.columns) >= 2:

        data = {
            str(row.iloc[0]): row.iloc[1]
            for _, row in df.iterrows()
        }

    else:
        raise RuntimeError(
            f"Cannot interpret metadata file: {path}"
        )

    return data


def find_float(meta, candidates):

    for name in candidates:

        if name in meta:
            return float(meta[name])

    return None


# ================================================================
# GRID CONVERSION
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
# BRESENHAM
# ================================================================

def bresenham(
    x0,
    y0,
    x1,
    y1,
):

    points = []

    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1

    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1

    err = dx + dy

    while True:

        points.append(
            (x0, y0)
        )

        if (
            x0 == x1
            and y0 == y1
        ):
            break

        e2 = 2 * err

        if e2 >= dy:
            err += dy
            x0 += sx

        if e2 <= dx:
            err += dx
            y0 += sy

    return points


# ================================================================
# NEAREST TRAJECTORY ASSOCIATION
# ================================================================

def nearest_trajectory_association(
    trajectory_xyz,
    points_xyz,
    chunk=500,
):

    nearest_distance = np.empty(
        len(points_xyz),
        dtype=np.float64,
    )

    nearest_index = np.empty(
        len(points_xyz),
        dtype=np.int64,
    )

    for start in range(
        0,
        len(points_xyz),
        chunk,
    ):

        end = min(
            start + chunk,
            len(points_xyz),
        )

        p = points_xyz[start:end]

        d2 = np.sum(
            (
                p[:, None, :]
                - trajectory_xyz[None, :, :]
            ) ** 2,
            axis=2,
        )

        idx = np.argmin(
            d2,
            axis=1,
        )

        nearest_index[start:end] = idx

        nearest_distance[start:end] = np.sqrt(
            d2[
                np.arange(len(p)),
                idx,
            ]
        )

    return (
        nearest_index,
        nearest_distance,
    )


# ================================================================
# OPTION B
# ================================================================

def ray_carving(
    trajectory_xyz,
    points_xyz,
    nearest_index,
    nearest_distance,
    association_limit,
    structural_mask,
    x_min,
    y_min,
    resolution,
):

    h, w = structural_mask.shape

    free = np.zeros(
        (h, w),
        dtype=bool,
    )

    used_landmarks = 0
    rejected_landmarks = 0

    total_ray_cells = 0
    protected_hits = 0

    for i in range(
        len(points_xyz)
    ):

        if (
            nearest_distance[i]
            > association_limit
        ):
            rejected_landmarks += 1
            continue

        camera = trajectory_xyz[
            nearest_index[i]
        ]

        landmark = points_xyz[i]

        cx, cy = world_to_grid(
            np.array([camera[0]]),
            np.array([camera[1]]),
            x_min,
            y_min,
            resolution,
        )

        lx, ly = world_to_grid(
            np.array([landmark[0]]),
            np.array([landmark[1]]),
            x_min,
            y_min,
            resolution,
        )

        cx = int(cx[0])
        cy = int(cy[0])

        lx = int(lx[0])
        ly = int(ly[0])

        if not (
            0 <= cx < w
            and 0 <= cy < h
            and 0 <= lx < w
            and 0 <= ly < h
        ):
            rejected_landmarks += 1
            continue

        ray = bresenham(
            cx,
            cy,
            lx,
            ly,
        )

        # Do NOT classify the landmark endpoint FREE.
        if len(ray) > 1:
            ray = ray[:-1]
        else:
            ray = []

        used_landmarks += 1

        for gx, gy in ray:

            total_ray_cells += 1

            if structural_mask[
                gy,
                gx,
            ]:
                protected_hits += 1
                continue

            free[
                gy,
                gx,
            ] = True

    return {
        "free": free,
        "used_landmarks": used_landmarks,
        "rejected_landmarks": rejected_landmarks,
        "total_ray_cells": total_ray_cells,
        "protected_hits": protected_hits,
    }


# ================================================================
# OPTION C
# ================================================================

def trajectory_corridor(
    trajectory_xyz,
    radius_m,
    structural_mask,
    x_min,
    y_min,
    resolution,
):

    h, w = structural_mask.shape

    trajectory_grid = np.zeros(
        (h, w),
        dtype=np.uint8,
    )

    gx, gy = world_to_grid(
        trajectory_xyz[:, 0],
        trajectory_xyz[:, 1],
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

    gx = gx[valid]
    gy = gy[valid]

    trajectory_grid[
        gy,
        gx,
    ] = 1

    radius_cells = int(
        np.ceil(
            radius_m / resolution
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
        trajectory_grid,
        kernel,
    ).astype(bool)

    candidate_count = int(
        np.count_nonzero(
            corridor
        )
    )

    protected_overlap = int(
        np.count_nonzero(
            corridor
            & structural_mask
        )
    )

    # Structural evidence wins.
    free = (
        corridor
        & ~structural_mask
    )

    return {
        "free": free,
        "trajectory_grid": trajectory_grid.astype(bool),
        "candidate_count": candidate_count,
        "protected_overlap": protected_overlap,
        "radius_cells": radius_cells,
    }


# ================================================================
# VISUALIZATION
# ================================================================

def save_semantic_image(
    path,
    structural,
    free,
):

    # Diagnostic grayscale:
    #
    # 0   = unknown
    # 127 = free
    # 255 = structural

    image = np.zeros(
        structural.shape,
        dtype=np.uint8,
    )

    image[free] = 127
    image[structural] = 255

    # World +Y upward in image.
    image = np.flipud(
        image
    )

    cv2.imwrite(
        str(path),
        image,
    )


# ================================================================
# STATISTICS
# ================================================================

def semantic_stats(
    structural,
    free,
):

    total = structural.size

    structural_count = int(
        np.count_nonzero(
            structural
        )
    )

    free_count = int(
        np.count_nonzero(
            free
        )
    )

    overlap = int(
        np.count_nonzero(
            structural & free
        )
    )

    known = (
        structural | free
    )

    known_count = int(
        np.count_nonzero(
            known
        )
    )

    unknown_count = (
        total - known_count
    )

    return {
        "structural": structural_count,
        "free": free_count,
        "unknown": unknown_count,
        "known": known_count,
        "overlap": overlap,
        "known_pct": (
            100.0
            * known_count
            / total
        ),
        "free_pct": (
            100.0
            * free_count
            / total
        ),
    }


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 92)
    print("PHASE C6A : OPTION B vs OPTION C FREE-SPACE DIAGNOSTIC")
    print("=" * 92)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # Load world model
    # ------------------------------------------------------------

    structural = np.load(
        STRUCTURAL_FILE
    ).astype(bool)

    trajectory_df = pd.read_csv(
        TRAJECTORY_FILE
    )

    points_df = pd.read_csv(
        POINTS_FILE
    )

    trajectory = trajectory_df[
        ["x", "y", "z"]
    ].to_numpy(
        dtype=np.float64
    )

    points = points_df[
        ["x", "y", "z"]
    ].to_numpy(
        dtype=np.float64
    )

    trajectory = trajectory[
        np.all(
            np.isfinite(trajectory),
            axis=1,
        )
    ]

    points = points[
        np.all(
            np.isfinite(points),
            axis=1,
        )
    ]

    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------

    meta = load_metric_metadata(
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

    # Safe fallback based on previously established C4 metric grid.
    #
    # This is NOT silently hard-coded:
    # fallback is explicitly reported.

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

    print("\nMETRIC GRID")
    print("-" * 92)

    print(
        "Grid                  :",
        structural.shape
    )

    print(
        "Resolution            :",
        resolution,
        "m/cell"
    )

    print(
        "X minimum             :",
        x_min
    )

    print(
        "Y minimum             :",
        y_min
    )

    print(
        "Metadata fallback used:",
        metadata_fallback
    )

    # ------------------------------------------------------------
    # Nearest-pose association
    # ------------------------------------------------------------

    print("\nLANDMARK ASSOCIATION")
    print("-" * 92)

    nearest_idx, nearest_dist = (
        nearest_trajectory_association(
            trajectory,
            points,
        )
    )

    # Same 30 m mapping evidence gate as earlier phases.

    mapping_gate = (
        nearest_dist
        <= MAPPING_EVIDENCE_RADIUS_M
    )

    accepted_points = points[
        mapping_gate
    ]

    accepted_idx = nearest_idx[
        mapping_gate
    ]

    accepted_dist = nearest_dist[
        mapping_gate
    ]

    print(
        "Input landmarks       :",
        len(points)
    )

    print(
        "30m accepted landmarks:",
        len(accepted_points)
    )

    print(
        "30m rejected landmarks:",
        len(points)
        - len(accepted_points)
    )

    print(
        "Association median    :",
        float(
            np.median(
                accepted_dist
            )
        ),
        "m"
    )

    print(
        "Association 95%       :",
        float(
            np.percentile(
                accepted_dist,
                95,
            )
        ),
        "m"
    )

    # ============================================================
    # OPTION B
    # ============================================================

    print("\n" + "=" * 92)
    print("OPTION B : NEAREST-POSE RAY FREE-SPACE CARVING")
    print("=" * 92)

    B_results = {}

    for limit in RAY_ASSOCIATION_LIMITS_M:

        result = ray_carving(
            trajectory,
            accepted_points,
            accepted_idx,
            accepted_dist,
            limit,
            structural,
            x_min,
            y_min,
            resolution,
        )

        stats = semantic_stats(
            structural,
            result["free"],
        )

        B_results[limit] = (
            result,
            stats,
        )

        print(
            f"\nAssociation limit : {limit:.1f} m"
        )

        print("-" * 70)

        print(
            "Landmarks used       :",
            result["used_landmarks"]
        )

        print(
            "Landmarks rejected   :",
            result["rejected_landmarks"]
        )

        print(
            "Unique FREE cells    :",
            stats["free"]
        )

        print(
            "FREE map fraction    :",
            f"{stats['free_pct']:.3f}%"
        )

        print(
            "Known map fraction   :",
            f"{stats['known_pct']:.3f}%"
        )

        print(
            "Protected ray hits   :",
            result["protected_hits"]
        )

        print(
            "FREE/structure overlap:",
            stats["overlap"]
        )

        name = str(limit).replace(
            ".",
            "p",
        )

        np.save(
            OUTPUT_DIR
            / f"option_B_free_{name}m.npy",
            result["free"],
        )

        save_semantic_image(
            OUTPUT_DIR
            / f"option_B_{name}m.png",
            structural,
            result["free"],
        )

    # ============================================================
    # OPTION C
    # ============================================================

    print("\n" + "=" * 92)
    print("OPTION C : CONSERVATIVE TRAJECTORY CORRIDOR")
    print("=" * 92)

    C_results = {}

    for radius in CORRIDOR_RADII_M:

        result = trajectory_corridor(
            trajectory,
            radius,
            structural,
            x_min,
            y_min,
            resolution,
        )

        stats = semantic_stats(
            structural,
            result["free"],
        )

        C_results[radius] = (
            result,
            stats,
        )

        print(
            f"\nCorridor radius : {radius:.2f} m"
        )

        print("-" * 70)

        print(
            "Radius in cells       :",
            result["radius_cells"]
        )

        print(
            "Candidate corridor    :",
            result["candidate_count"]
        )

        print(
            "Structural protected  :",
            result["protected_overlap"]
        )

        print(
            "Unique FREE cells     :",
            stats["free"]
        )

        print(
            "FREE map fraction     :",
            f"{stats['free_pct']:.3f}%"
        )

        print(
            "Known map fraction    :",
            f"{stats['known_pct']:.3f}%"
        )

        print(
            "FREE/structure overlap:",
            stats["overlap"]
        )

        name = str(radius).replace(
            ".",
            "p",
        )

        np.save(
            OUTPUT_DIR
            / f"option_C_free_{name}m.npy",
            result["free"],
        )

        save_semantic_image(
            OUTPUT_DIR
            / f"option_C_{name}m.png",
            structural,
            result["free"],
        )

    # ============================================================
    # SUMMARY
    # ============================================================

    print("\n" + "=" * 92)
    print("B vs C SUMMARY")
    print("=" * 92)

    print(
        f"{'Method':<28}"
        f"{'FREE cells':>14}"
        f"{'FREE %':>12}"
        f"{'Known %':>12}"
        f"{'Overlap':>12}"
    )

    print("-" * 78)

    for limit, (_, stats) in B_results.items():

        label = (
            f"B ray <= {limit:g}m"
        )

        print(
            f"{label:<28}"
            f"{stats['free']:>14d}"
            f"{stats['free_pct']:>12.3f}"
            f"{stats['known_pct']:>12.3f}"
            f"{stats['overlap']:>12d}"
        )

    for radius, (_, stats) in C_results.items():

        label = (
            f"C corridor {radius:g}m"
        )

        print(
            f"{label:<28}"
            f"{stats['free']:>14d}"
            f"{stats['free_pct']:>12.3f}"
            f"{stats['known_pct']:>12.3f}"
            f"{stats['overlap']:>12d}"
        )

    # ============================================================
    # CROSS-COMPARISON
    # ============================================================

    print("\n" + "=" * 92)
    print("B/C FREE-SPACE AGREEMENT")
    print("=" * 92)

    for limit, (bres, _) in B_results.items():

        for radius, (cres, _) in C_results.items():

            b = bres["free"]
            c = cres["free"]

            intersection = int(
                np.count_nonzero(
                    b & c
                )
            )

            union = int(
                np.count_nonzero(
                    b | c
                )
            )

            jaccard = (
                intersection / union
                if union else 1.0
            )

            c_supported_by_b = (
                100.0
                * intersection
                / np.count_nonzero(c)
                if np.count_nonzero(c)
                else 0.0
            )

            print(
                f"B<={limit:4.1f}m vs "
                f"C={radius:4.2f}m : "
                f"intersection={intersection:6d}  "
                f"Jaccard={jaccard:.4f}  "
                f"C supported by B={c_supported_by_b:7.3f}%"
            )

    # ============================================================
    # FINAL
    # ============================================================

    print("\nIMPORTANT")
    print("-" * 92)

    print(
        "This diagnostic does NOT select B or C."
    )

    print(
        "Structural cells always override FREE candidates."
    )

    print(
        "Unknown space remains UNKNOWN."
    )

    print(
        "Option B uses nearest-trajectory-pose landmark association."
    )

    print(
        "That association is an approximation because original "
        "camera-to-landmark observation history is not yet exported."
    )

    print(
        "Option C marks only a corridor around the actually estimated trajectory."
    )

    print(
        "No final occupancy map has been generated."
    )

    print(
        "No 600x600 conversion has been performed."
    )

    print("\nOUTPUT")
    print("-" * 92)

    print(
        OUTPUT_DIR.resolve()
    )

    print("\n" + "=" * 92)
    print("PHASE C6A DIAGNOSTIC COMPLETE")
    print("=" * 92)


if __name__ == "__main__":
    main()