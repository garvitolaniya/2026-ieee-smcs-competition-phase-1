import numpy as np
import pandas as pd
import cv2

from pathlib import Path


# =============================================================================
# PHASE C6 FINAL
# AUTHORITATIVE CONSERVATIVE FREE-SPACE MODEL
#
# LOCKED DESIGN:
#
#   Method            : Option C
#   Corridor radius   : 0.25 m
#   Representation    : 2D metric XY grid
#
# FREE semantics:
#
#   A cell is FREE only if:
#
#       1. it lies inside the locked 0.25 m trajectory corridor
#       2. it is NOT part of structural evidence
#
# Structural evidence always has priority over FREE.
#
# IMPORTANT:
# structural_mask != occupied_mask
#
# Structural evidence remains structural/visual evidence only.
# =============================================================================


TRAJECTORY_FILE = Path("sim_logs/vio_trajectory.csv")

WORLD_MODEL_DIR = Path("sim_logs/world_model")

STRUCTURAL_FILE = WORLD_MODEL_DIR / "structural_mask.npy"
OBSERVED_FILE = WORLD_MODEL_DIR / "observed_mask.npy"
INFERRED_FILE = WORLD_MODEL_DIR / "n4_inferred_mask.npy"

METADATA_FILE = WORLD_MODEL_DIR / "metric_grid_metadata.csv"

OUTPUT_FREE_FILE = WORLD_MODEL_DIR / "free_mask.npy"
OUTPUT_FREE_PROVENANCE_FILE = WORLD_MODEL_DIR / "free_provenance.npy"
OUTPUT_TRAJECTORY_GRID_FILE = WORLD_MODEL_DIR / "trajectory_grid.npy"

OUTPUT_DESCRIPTION_FILE = (
    WORLD_MODEL_DIR / "free_space_model_description.csv"
)

OUTPUT_IMAGE_FILE = (
    WORLD_MODEL_DIR / "free_space_model.png"
)


# =============================================================================
# LOCKED FREE-SPACE PARAMETERS
# =============================================================================

FREE_SPACE_METHOD = "trajectory_corridor"
FREE_SPACE_OPTION = "C"

CORRIDOR_RADIUS_M = 0.25


# =============================================================================
# METADATA FALLBACK
#
# These values are already established by C4/C5.
# They are retained ONLY so this finalizer cannot silently fail because of
# the current metadata CSV schema.
#
# The script explicitly reports if fallback is required.
# =============================================================================

FALLBACK_RESOLUTION = 0.25
FALLBACK_X_MIN = -43.660635
FALLBACK_Y_MIN = -18.158509


# =============================================================================
# METADATA HELPERS
# =============================================================================

def load_metadata(path):

    if not path.exists():
        return {}

    df = pd.read_csv(path)

    result = {}

    if {"parameter", "value"}.issubset(df.columns):

        for _, row in df.iterrows():

            result[
                str(row["parameter"])
            ] = row["value"]

        return result

    if len(df.columns) >= 2:

        for _, row in df.iterrows():

            result[
                str(row.iloc[0])
            ] = row.iloc[1]

    return result


def get_float(meta, candidates):

    for key in candidates:

        if key in meta:

            try:

                return float(
                    meta[key]
                )

            except Exception:

                pass

    return None


# =============================================================================
# WORLD -> GRID
# =============================================================================

def world_to_grid(
    x,
    y,
    x_min,
    y_min,
    resolution,
):

    gx = np.floor(
        (x - x_min)
        / resolution
    ).astype(
        np.int64
    )

    gy = np.floor(
        (y - y_min)
        / resolution
    ).astype(
        np.int64
    )

    return gx, gy


# =============================================================================
# VISUALIZATION
# =============================================================================

def save_visualization(
    path,
    structural,
    free,
    trajectory,
):

    image = np.zeros(
        structural.shape,
        dtype=np.uint8,
    )

    # ------------------------------------------------------------
    # Pixel semantics for diagnostic PNG only:
    #
    # 0   = UNKNOWN
    # 80  = FREE
    # 170 = STRUCTURAL
    # 255 = TRAJECTORY
    # ------------------------------------------------------------

    image[
        free
    ] = 80

    image[
        structural
    ] = 170

    image[
        trajectory
    ] = 255

    image = np.flipud(
        image
    )

    cv2.imwrite(
        str(path),
        image,
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 92)
    print("PHASE C6 FINAL : AUTHORITATIVE FREE-SPACE MODEL")
    print("=" * 92)

    # -------------------------------------------------------------------------
    # REQUIRED INPUTS
    # -------------------------------------------------------------------------

    required_files = [
        TRAJECTORY_FILE,
        STRUCTURAL_FILE,
        OBSERVED_FILE,
        INFERRED_FILE,
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required input missing: {path}"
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

    if not (
        structural.shape
        == observed.shape
        == inferred.shape
    ):

        raise RuntimeError(
            "World-model array shape mismatch."
        )

    height, width = structural.shape

    # -------------------------------------------------------------------------
    # VERIFY C5 STRUCTURAL SEMANTICS
    # -------------------------------------------------------------------------

    reconstructed_structural = (
        observed
        | inferred
    )

    structural_mismatch = int(
        np.count_nonzero(
            structural
            != reconstructed_structural
        )
    )

    if structural_mismatch != 0:

        raise RuntimeError(
            "structural_mask is inconsistent with "
            "observed_mask OR n4_inferred_mask."
        )

    observed_inferred_overlap = int(
        np.count_nonzero(
            observed
            & inferred
        )
    )

    if observed_inferred_overlap != 0:

        raise RuntimeError(
            "Observed and N4 inferred masks overlap."
        )

    # -------------------------------------------------------------------------
    # LOAD TRAJECTORY
    # -------------------------------------------------------------------------

    trajectory_df = pd.read_csv(
        TRAJECTORY_FILE
    )

    required_columns = {
        "x",
        "y",
        "z",
    }

    if not required_columns.issubset(
        trajectory_df.columns
    ):

        raise RuntimeError(
            "Trajectory CSV does not contain x/y/z."
        )

    trajectory = trajectory_df[
        ["x", "y", "z"]
    ].to_numpy(
        dtype=np.float64
    )

    finite_trajectory = np.all(
        np.isfinite(
            trajectory
        ),
        axis=1,
    )

    trajectory = trajectory[
        finite_trajectory
    ]

    if len(trajectory) == 0:

        raise RuntimeError(
            "No finite trajectory poses."
        )

    # -------------------------------------------------------------------------
    # LOAD METRIC GRID METADATA
    # -------------------------------------------------------------------------

    metadata = load_metadata(
        METADATA_FILE
    )

    resolution = get_float(
        metadata,
        [
            "resolution",
            "resolution_m_per_cell",
            "metric_resolution",
            "grid_resolution",
        ],
    )

    x_min = get_float(
        metadata,
        [
            "x_min",
            "xmin",
            "min_x",
        ],
    )

    y_min = get_float(
        metadata,
        [
            "y_min",
            "ymin",
            "min_y",
        ],
    )

    fallback_resolution = False
    fallback_x_min = False
    fallback_y_min = False

    if resolution is None:

        resolution = FALLBACK_RESOLUTION
        fallback_resolution = True

    if x_min is None:

        x_min = FALLBACK_X_MIN
        fallback_x_min = True

    if y_min is None:

        y_min = FALLBACK_Y_MIN
        fallback_y_min = True

    # -------------------------------------------------------------------------
    # CRITICAL LOCK CHECK
    #
    # Our locked corridor is exactly one metric cell because:
    #
    # resolution = 0.25 m/cell
    # radius     = 0.25 m
    #
    # Do not silently continue if grid resolution changes.
    # -------------------------------------------------------------------------

    if not np.isclose(
        resolution,
        0.25,
        atol=1e-9,
    ):

        raise RuntimeError(
            "Locked C6 model expects "
            "0.25 m/cell metric resolution."
        )

    # -------------------------------------------------------------------------
    # REPORT INPUT
    # -------------------------------------------------------------------------

    print("\nLOCKED CONFIGURATION")
    print("-" * 92)

    print(
        "FREE-space option       :",
        FREE_SPACE_OPTION
    )

    print(
        "FREE-space method       :",
        FREE_SPACE_METHOD
    )

    print(
        "Corridor radius         :",
        CORRIDOR_RADIUS_M,
        "m"
    )

    print(
        "Metric resolution       :",
        resolution,
        "m/cell"
    )

    print(
        "Grid                    :",
        structural.shape
    )

    print("\nMETADATA")
    print("-" * 92)

    print(
        "X minimum               :",
        x_min
    )

    print(
        "Y minimum               :",
        y_min
    )

    print(
        "Resolution fallback     :",
        fallback_resolution
    )

    print(
        "X minimum fallback      :",
        fallback_x_min
    )

    print(
        "Y minimum fallback      :",
        fallback_y_min
    )

    # -------------------------------------------------------------------------
    # TRAJECTORY -> GRID
    # -------------------------------------------------------------------------

    gx, gy = world_to_grid(
        trajectory[:, 0],
        trajectory[:, 1],
        x_min,
        y_min,
        resolution,
    )

    valid = (
        (gx >= 0)
        & (gx < width)
        & (gy >= 0)
        & (gy < height)
    )

    valid_count = int(
        np.count_nonzero(
            valid
        )
    )

    if valid_count == 0:

        raise RuntimeError(
            "Trajectory does not intersect metric grid."
        )

    trajectory_grid = np.zeros(
        structural.shape,
        dtype=bool,
    )

    trajectory_grid[
        gy[valid],
        gx[valid],
    ] = True

    # -------------------------------------------------------------------------
    # LOCKED OPTION C CORRIDOR
    #
    # Radius = 0.25 m
    # Resolution = 0.25 m/cell
    #
    # This corresponds to one-cell local neighbourhood.
    #
    # We deliberately use the same elliptical morphology used during
    # C6 diagnostics so the finalized implementation is identical to
    # the tested candidate.
    # -------------------------------------------------------------------------

    radius_cells = int(
        np.ceil(
            CORRIDOR_RADIUS_M
            / resolution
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

    trajectory_corridor = cv2.dilate(
        trajectory_grid.astype(
            np.uint8
        ),
        kernel,
    ).astype(bool)

    # -------------------------------------------------------------------------
    # STRUCTURAL PROTECTION
    #
    # LOCKED RULE:
    #
    # FREE = trajectory corridor AND NOT structural evidence
    #
    # Structural evidence is NOT declared OCCUPIED here.
    # It simply prevents a FREE claim.
    # -------------------------------------------------------------------------

    free_mask = (
        trajectory_corridor
        & ~structural
    )

    # -------------------------------------------------------------------------
    # FREE PROVENANCE
    #
    # uint8:
    #
    # 0 = no FREE evidence
    # 1 = Option C / 0.25m trajectory corridor
    # -------------------------------------------------------------------------

    free_provenance = np.zeros(
        structural.shape,
        dtype=np.uint8,
    )

    free_provenance[
        free_mask
    ] = 1

    # -------------------------------------------------------------------------
    # INTEGRITY CHECKS
    # -------------------------------------------------------------------------

    overlap = (
        free_mask
        & structural
    )

    overlap_count = int(
        np.count_nonzero(
            overlap
        )
    )

    invalid_provenance = int(
        np.count_nonzero(
            free_provenance[
                ~free_mask
            ]
        )
    )

    free_without_provenance = int(
        np.count_nonzero(
            free_mask
            & (
                free_provenance != 1
            )
        )
    )

    if overlap_count != 0:

        raise RuntimeError(
            "FREE/structural overlap detected."
        )

    if invalid_provenance != 0:

        raise RuntimeError(
            "FREE provenance exists outside FREE mask."
        )

    if free_without_provenance != 0:

        raise RuntimeError(
            "FREE cell missing provenance."
        )

    # -------------------------------------------------------------------------
    # COUNTS
    # -------------------------------------------------------------------------

    total_cells = structural.size

    structural_count = int(
        np.count_nonzero(
            structural
        )
    )

    observed_count = int(
        np.count_nonzero(
            observed
        )
    )

    inferred_count = int(
        np.count_nonzero(
            inferred
        )
    )

    trajectory_cell_count = int(
        np.count_nonzero(
            trajectory_grid
        )
    )

    corridor_count = int(
        np.count_nonzero(
            trajectory_corridor
        )
    )

    protected_count = int(
        np.count_nonzero(
            trajectory_corridor
            & structural
        )
    )

    free_count = int(
        np.count_nonzero(
            free_mask
        )
    )

    known_evidence = (
        structural
        | free_mask
    )

    known_count = int(
        np.count_nonzero(
            known_evidence
        )
    )

    unknown_count = (
        total_cells
        - known_count
    )

    # -------------------------------------------------------------------------
    # SAVE AUTHORITATIVE ARRAYS
    # -------------------------------------------------------------------------

    np.save(
        OUTPUT_FREE_FILE,
        free_mask,
    )

    np.save(
        OUTPUT_FREE_PROVENANCE_FILE,
        free_provenance,
    )

    np.save(
        OUTPUT_TRAJECTORY_GRID_FILE,
        trajectory_grid,
    )

    # -------------------------------------------------------------------------
    # SAVE DESCRIPTION
    # -------------------------------------------------------------------------

    description = pd.DataFrame(
        [
            ["phase", "C6_FINAL"],
            ["free_space_option", "C"],
            ["free_space_method", "trajectory_corridor"],
            ["corridor_radius_m", CORRIDOR_RADIUS_M],
            ["metric_resolution_m_per_cell", resolution],
            ["radius_cells", radius_cells],

            [
                "free_semantics",
                "trajectory corridor AND NOT structural evidence",
            ],

            [
                "structural_semantics",
                "visual/structural evidence; NOT automatically occupied",
            ],

            [
                "free_provenance_0",
                "no free-space evidence",
            ],

            [
                "free_provenance_1",
                "Option C 0.25m trajectory corridor",
            ],

            [
                "structural_priority_over_free",
                True,
            ],

            [
                "metadata_resolution_fallback",
                fallback_resolution,
            ],

            [
                "metadata_x_min_fallback",
                fallback_x_min,
            ],

            [
                "metadata_y_min_fallback",
                fallback_y_min,
            ],
        ],
        columns=[
            "parameter",
            "value",
        ],
    )

    description.to_csv(
        OUTPUT_DESCRIPTION_FILE,
        index=False,
    )

    # -------------------------------------------------------------------------
    # VISUALIZATION
    # -------------------------------------------------------------------------

    save_visualization(
        OUTPUT_IMAGE_FILE,
        structural,
        free_mask,
        trajectory_grid,
    )

    # -------------------------------------------------------------------------
    # FINAL REPORT
    # -------------------------------------------------------------------------

    print("\nTRAJECTORY CORRIDOR")
    print("-" * 92)

    print(
        "Finite trajectory poses :",
        len(trajectory)
    )

    print(
        "Poses inside metric grid:",
        valid_count
    )

    print(
        "Unique trajectory cells :",
        trajectory_cell_count
    )

    print(
        "Corridor radius cells   :",
        radius_cells
    )

    print(
        "Corridor candidate cells:",
        corridor_count
    )

    print(
        "Structural protected    :",
        protected_count
    )

    print("\nAUTHORITATIVE FREE SPACE")
    print("-" * 92)

    print(
        "FREE cells              :",
        free_count
    )

    print(
        "FREE map fraction       :",
        f"{100.0 * free_count / total_cells:.6f}%"
    )

    print(
        "FREE/structural overlap :",
        overlap_count
    )

    print("\nWORLD MODEL SUMMARY")
    print("-" * 92)

    print(
        "Total metric cells      :",
        total_cells
    )

    print(
        "Observed structural     :",
        observed_count
    )

    print(
        "N4 inferred structural  :",
        inferred_count
    )

    print(
        "Total structural        :",
        structural_count
    )

    print(
        "Confirmed FREE          :",
        free_count
    )

    print(
        "Known evidence cells    :",
        known_count
    )

    print(
        "Unknown cells           :",
        unknown_count
    )

    print(
        "Known map fraction      :",
        f"{100.0 * known_count / total_cells:.6f}%"
    )

    print("\nINTEGRITY CHECKS")
    print("-" * 92)

    print(
        "Observed/inferred overlap:",
        observed_inferred_overlap
    )

    print(
        "Structural reconstruction:",
        "PASS"
    )

    print(
        "FREE/structural overlap  :",
        overlap_count
    )

    print(
        "FREE provenance integrity:",
        "PASS"
    )

    print(
        "Locked radius            :",
        f"{CORRIDOR_RADIUS_M:.2f} m"
    )

    print(
        "Locked option            :",
        FREE_SPACE_OPTION
    )

    print(
        "All C6 integrity checks  : PASS"
    )

    print("\nOUTPUT")
    print("-" * 92)

    print(
        "FREE mask               :",
        OUTPUT_FREE_FILE.resolve()
    )

    print(
        "FREE provenance         :",
        OUTPUT_FREE_PROVENANCE_FILE.resolve()
    )

    print(
        "Trajectory grid         :",
        OUTPUT_TRAJECTORY_GRID_FILE.resolve()
    )

    print(
        "Description             :",
        OUTPUT_DESCRIPTION_FILE.resolve()
    )

    print(
        "Diagnostic image        :",
        OUTPUT_IMAGE_FILE.resolve()
    )

    print("\nSEMANTIC LOCK")
    print("-" * 92)

    print(
        "FREE       = confirmed local traversability evidence"
    )

    print(
        "STRUCTURAL = visual/structural evidence, NOT occupied"
    )

    print(
        "UNKNOWN    = no authoritative classification"
    )

    print("\nIMPORTANT")
    print("-" * 92)

    print(
        "Option C is now the authoritative FREE-space model."
    )

    print(
        "The FREE-space corridor radius is locked at 0.25 m."
    )

    print(
        "B5 is not used for authoritative FREE classification."
    )

    print(
        "Hybrid D is not used for authoritative FREE classification."
    )

    print(
        "No structural cell was deleted."
    )

    print(
        "No structural cell was automatically classified OCCUPIED."
    )

    print(
        "No UNKNOWN cell outside the corridor was classified FREE."
    )

    print(
        "No final 600x600 competition map was generated."
    )

    print("\n" + "=" * 92)
    print("PHASE C6 FINALIZATION COMPLETE")
    print("=" * 92)


if __name__ == "__main__":
    main()