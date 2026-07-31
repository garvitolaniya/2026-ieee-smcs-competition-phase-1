import numpy as np
import pandas as pd
import cv2

from pathlib import Path


# =============================================================================
# PHASE D2
# OCCUPANCY CANDIDATE MODEL
#
# PURPOSE
# -------
# Convert trusted structural evidence into several HEIGHT-RELEVANT obstacle
# candidate layers WITHOUT yet declaring any candidate to be authoritative
# OCCUPIED space.
#
#
# LOCKED INPUT SEMANTICS
# ----------------------
#
# FREE:
#   Authoritative Option C trajectory corridor.
#   Radius = 0.25 m.
#
# DIRECT STRUCTURE:
#   Directly observed landmark evidence.
#   Has Z metadata.
#   Has direct-observation confidence.
#
# N4:
#   Structural inference only.
#   Does NOT have direct Z measurement.
#   Must NOT be assigned fabricated Z.
#
# UNKNOWN:
#   Remains UNKNOWN.
#
#
# CURRENT SIMULATION ASSUMPTION
# -----------------------------
#
# Geometry and trajectory association are trusted because the current
# dataset is simulation-generated.
#
# Therefore this phase deliberately does NOT introduce a trajectory-distance
# reliability gate.
#
#
# IMPORTANT
# ---------
#
# This script DOES NOT select the final occupancy threshold.
# It creates and compares:
#
#       +/- 0.50 m
#       +/- 0.75 m
#       +/- 1.00 m
#
# =============================================================================


WORLD = Path("sim_logs/world_model")
TRAJECTORY_FILE = Path("sim_logs/vio_trajectory.csv")

OUTPUT = Path("sim_logs/d2_occupancy_candidates")
OUTPUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# AUTHORITATIVE GRID PARAMETERS
# =============================================================================

RESOLUTION = 0.25

X_MIN = -43.660635
Y_MIN = -18.158509


# =============================================================================
# CANDIDATE HEIGHT WINDOWS
# =============================================================================

HEIGHT_WINDOWS = [
    0.50,
    0.75,
    1.00,
]


# =============================================================================
# LOAD WORLD MODEL
# =============================================================================

structural = np.load(
    WORLD / "structural_mask.npy"
).astype(bool)

observed = np.load(
    WORLD / "observed_mask.npy"
).astype(bool)

inferred = np.load(
    WORLD / "n4_inferred_mask.npy"
).astype(bool)

z_mean = np.load(
    WORLD / "z_mean.npy"
)

free = np.load(
    WORLD / "free_mask.npy"
).astype(bool)

observed_confidence = np.load(
    WORLD / "observed_confidence.npy"
)


H, W = structural.shape


# =============================================================================
# BASIC INTEGRITY
# =============================================================================

arrays = [
    observed,
    inferred,
    free,
    z_mean,
    observed_confidence,
]

for arr in arrays:

    if arr.shape != structural.shape:

        raise RuntimeError(
            "World-model array shape mismatch."
        )


if np.any(
    observed & inferred
):

    raise RuntimeError(
        "Observed and N4 inferred masks overlap."
    )


if np.any(
    free & structural
):

    raise RuntimeError(
        "FREE and structural masks overlap."
    )


if not np.array_equal(
    structural,
    observed | inferred,
):

    raise RuntimeError(
        "Structural mask != observed OR inferred."
    )


# =============================================================================
# LOAD TRAJECTORY
# =============================================================================

traj = pd.read_csv(
    TRAJECTORY_FILE
)

required = {
    "x",
    "y",
    "z",
}

if not required.issubset(
    traj.columns
):

    raise RuntimeError(
        "Trajectory must contain x/y/z."
    )


tx = traj["x"].to_numpy(
    dtype=np.float64
)

ty = traj["y"].to_numpy(
    dtype=np.float64
)

tz = traj["z"].to_numpy(
    dtype=np.float64
)


finite_traj = (
    np.isfinite(tx)
    & np.isfinite(ty)
    & np.isfinite(tz)
)


tx = tx[finite_traj]
ty = ty[finite_traj]
tz = tz[finite_traj]


traj_xy = np.column_stack(
    (
        tx,
        ty,
    )
)


# =============================================================================
# DIRECT STRUCTURAL CELLS WITH REAL Z
# =============================================================================

direct_z_mask = (
    observed
    & np.isfinite(z_mean)
)


ys, xs = np.where(
    direct_z_mask
)


struct_z = z_mean[
    ys,
    xs,
].astype(
    np.float64
)


struct_xy = np.column_stack(
    (
        X_MIN
        + (xs + 0.5)
        * RESOLUTION,

        Y_MIN
        + (ys + 0.5)
        * RESOLUTION,
    )
)


# =============================================================================
# NEAREST TRAJECTORY REFERENCE
#
# Current simulation contract:
#
# We trust the geometry/association.
# No maximum XY-distance gate is introduced here.
# =============================================================================

nearest_distance = np.empty(
    len(struct_xy),
    dtype=np.float64,
)

nearest_traj_z = np.empty(
    len(struct_xy),
    dtype=np.float64,
)


chunk = 500


for start in range(
    0,
    len(struct_xy),
    chunk,
):

    end = min(
        start + chunk,
        len(struct_xy),
    )

    P = struct_xy[
        start:end
    ]

    d2 = np.sum(
        (
            P[:, None, :]
            - traj_xy[None, :, :]
        ) ** 2,
        axis=2,
    )

    nearest_index = np.argmin(
        d2,
        axis=1,
    )

    nearest_distance[
        start:end
    ] = np.sqrt(
        d2[
            np.arange(
                len(P)
            ),
            nearest_index,
        ]
    )

    nearest_traj_z[
        start:end
    ] = tz[
        nearest_index
    ]


# =============================================================================
# HEIGHT RELATIONSHIP
# =============================================================================

delta_z = (
    struct_z
    - nearest_traj_z
)

abs_delta_z = np.abs(
    delta_z
)


# =============================================================================
# REPORT HEADER
# =============================================================================

print(
    "=" * 96
)

print(
    "PHASE D2 : HEIGHT-AWARE OCCUPANCY CANDIDATE MODEL"
)

print(
    "=" * 96
)


print(
    "\nLOCKED INPUT CONTRACT"
)

print(
    "-" * 96
)

print(
    "Grid                     :",
    structural.shape,
)

print(
    "Resolution               :",
    RESOLUTION,
    "m/cell",
)

print(
    "Direct observed cells    :",
    np.count_nonzero(
        observed
    ),
)

print(
    "N4 inferred cells        :",
    np.count_nonzero(
        inferred
    ),
)

print(
    "Structural cells         :",
    np.count_nonzero(
        structural
    ),
)

print(
    "Authoritative FREE cells :",
    np.count_nonzero(
        free
    ),
)

print(
    "Direct cells with Z      :",
    len(xs),
)

print(
    "Simulation association   : TRUSTED"
)

print(
    "Distance reliability gate: DISABLED"
)


# =============================================================================
# GLOBAL HEIGHT DIAGNOSTIC
# =============================================================================

print(
    "\nHEIGHT RELATIONSHIP"
)

print(
    "-" * 96
)

print(
    "Definition                : structural_Z - nearest_trajectory_Z"
)


for p in [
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
        f"{p:3d}% |dZ|              : "
        f"{np.percentile(abs_delta_z, p):10.6f} m"
    )


# =============================================================================
# SAVE COMMON DIAGNOSTIC ARRAYS
# =============================================================================

np.save(
    OUTPUT / "direct_structural_mask.npy",
    direct_z_mask,
)

np.save(
    OUTPUT / "nearest_trajectory_distance.npy",
    nearest_distance,
)

np.save(
    OUTPUT / "nearest_trajectory_z.npy",
    nearest_traj_z,
)

np.save(
    OUTPUT / "delta_z.npy",
    delta_z,
)

np.save(
    OUTPUT / "abs_delta_z.npy",
    abs_delta_z,
)


# =============================================================================
# CANDIDATE GENERATION
# =============================================================================

summary = []


print(
    "\n" + "=" * 96
)

print(
    "HEIGHT-WINDOW CANDIDATES"
)

print(
    "=" * 96
)


for window in HEIGHT_WINDOWS:

    # -------------------------------------------------------------------------
    # Candidate only applies to DIRECT observations with actual Z.
    # -------------------------------------------------------------------------

    relevant_vector = (
        abs_delta_z
        <= window
    )


    candidate = np.zeros(
        structural.shape,
        dtype=bool,
    )


    candidate[
        ys[
            relevant_vector
        ],
        xs[
            relevant_vector
        ],
    ] = True


    # -------------------------------------------------------------------------
    # FREE has authoritative priority.
    #
    # In a correct world model this should already produce zero conflict,
    # because FREE never overlaps structural evidence.
    #
    # We nevertheless enforce it explicitly.
    # -------------------------------------------------------------------------

    conflict_before_protection = int(
        np.count_nonzero(
            candidate
            & free
        )
    )


    candidate_protected = (
        candidate
        & ~free
    )


    # -------------------------------------------------------------------------
    # Provenance
    #
    # 0 = not candidate
    # 1 = direct observed + height relevant
    #
    # N4 is intentionally NOT inserted here.
    # -------------------------------------------------------------------------

    provenance = np.zeros(
        structural.shape,
        dtype=np.uint8,
    )


    provenance[
        candidate_protected
    ] = 1


    # -------------------------------------------------------------------------
    # Confidence field
    #
    # Candidate confidence is inherited ONLY from direct observation
    # confidence.
    #
    # No confidence is fabricated for N4.
    # -------------------------------------------------------------------------

    candidate_confidence = np.zeros(
        structural.shape,
        dtype=np.float32,
    )


    candidate_confidence[
        candidate_protected
    ] = observed_confidence[
        candidate_protected
    ]


    # -------------------------------------------------------------------------
    # Connected-component topology
    # -------------------------------------------------------------------------

    count = int(
        np.count_nonzero(
            candidate_protected
        )
    )


    n_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            candidate_protected.astype(
                np.uint8
            ),
            connectivity=8,
        )
    )


    if n_labels > 1:

        component_sizes = stats[
            1:,
            cv2.CC_STAT_AREA,
        ]

        components = (
            n_labels - 1
        )

        largest_component = int(
            np.max(
                component_sizes
            )
        )

        single_cells = int(
            np.count_nonzero(
                component_sizes == 1
            )
        )

        components_ge_5 = int(
            np.count_nonzero(
                component_sizes >= 5
            )
        )

    else:

        components = 0
        largest_component = 0
        single_cells = 0
        components_ge_5 = 0


    # -------------------------------------------------------------------------
    # Confidence distribution
    # -------------------------------------------------------------------------

    conf_values = candidate_confidence[
        candidate_protected
    ]


    if len(conf_values) > 0:

        conf_median = float(
            np.median(
                conf_values
            )
        )

        conf_p95 = float(
            np.percentile(
                conf_values,
                95,
            )
        )

    else:

        conf_median = np.nan
        conf_p95 = np.nan


    # -------------------------------------------------------------------------
    # Coverage
    # -------------------------------------------------------------------------

    observed_fraction = (
        100.0
        * count
        / np.count_nonzero(
            observed
        )
    )


    structural_fraction = (
        100.0
        * count
        / np.count_nonzero(
            structural
        )
    )


    map_fraction = (
        100.0
        * count
        / structural.size
    )


    # -------------------------------------------------------------------------
    # Save candidate
    # -------------------------------------------------------------------------

    name = (
        f"candidate_dz_{window:.2f}"
        .replace(
            ".",
            "p",
        )
    )


    np.save(
        OUTPUT / f"{name}_mask.npy",
        candidate_protected,
    )


    np.save(
        OUTPUT / f"{name}_provenance.npy",
        provenance,
    )


    np.save(
        OUTPUT / f"{name}_confidence.npy",
        candidate_confidence,
    )


    # -------------------------------------------------------------------------
    # Diagnostic image
    #
    # 0   unknown
    # 80  authoritative FREE
    # 170 N4 structural inference
    # 220 direct structural evidence
    # 255 height-relevant occupancy candidate
    # -------------------------------------------------------------------------

    image = np.zeros(
        structural.shape,
        dtype=np.uint8,
    )


    image[
        free
    ] = 80


    image[
        inferred
    ] = 170


    image[
        observed
    ] = 220


    image[
        candidate_protected
    ] = 255


    image = np.flipud(
        image
    )


    cv2.imwrite(
        str(
            OUTPUT
            / f"{name}.png"
        ),
        image,
    )


    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    print(
        f"\nCANDIDATE : |dZ| <= {window:.2f} m"
    )

    print(
        "-" * 96
    )

    print(
        "Candidate cells          :",
        count,
    )

    print(
        "Direct evidence retained :",
        f"{observed_fraction:.3f}%"
    )

    print(
        "Structural fraction      :",
        f"{structural_fraction:.3f}%"
    )

    print(
        "Whole-map fraction       :",
        f"{map_fraction:.3f}%"
    )

    print(
        "FREE conflicts before protection:",
        conflict_before_protection,
    )

    print(
        "FREE conflicts after protection :",
        np.count_nonzero(
            candidate_protected
            & free
        ),
    )

    print(
        "Connected components     :",
        components,
    )

    print(
        "Single-cell components   :",
        single_cells,
    )

    print(
        "Components >= 5 cells    :",
        components_ge_5,
    )

    print(
        "Largest component        :",
        largest_component,
    )

    print(
        "Median confidence        :",
        conf_median,
    )

    print(
        "95% confidence           :",
        conf_p95,
    )


    summary.append(
        {
            "height_window_m":
                window,

            "candidate_cells":
                count,

            "direct_retained_percent":
                observed_fraction,

            "structural_fraction_percent":
                structural_fraction,

            "map_fraction_percent":
                map_fraction,

            "free_conflict_before_protection":
                conflict_before_protection,

            "components":
                components,

            "single_cell_components":
                single_cells,

            "components_ge_5":
                components_ge_5,

            "largest_component":
                largest_component,

            "median_confidence":
                conf_median,

            "confidence_p95":
                conf_p95,
        }
    )


# =============================================================================
# N4 STATUS
# =============================================================================

print(
    "\n" + "=" * 96
)

print(
    "N4 STATUS"
)

print(
    "=" * 96
)


print(
    "N4 cells                 :",
    np.count_nonzero(
        inferred
    ),
)

print(
    "N4 inserted as OCCUPIED  : NO"
)

print(
    "N4 fabricated Z          : NO"
)

print(
    "N4 discarded             : NO"
)

print(
    "N4 remains               : structural inference layer"
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    summary
)


summary_df.to_csv(
    OUTPUT / "candidate_summary.csv",
    index=False,
)


# =============================================================================
# DESIGN CONTRACT
# =============================================================================

contract = pd.DataFrame(
    [
        [
            "phase",
            "D2",
        ],

        [
            "representation",
            "2D XY metric grid",
        ],

        [
            "resolution_m_per_cell",
            RESOLUTION,
        ],

        [
            "simulation_geometry",
            "trusted",
        ],

        [
            "trajectory_distance_gate",
            "disabled",
        ],

        [
            "free_model",
            "Option C trajectory corridor",
        ],

        [
            "free_radius_m",
            0.25,
        ],

        [
            "direct_confidence_model",
            "1-exp(-support/3)",
        ],

        [
            "n4_semantics",
            "structural inference only",
        ],

        [
            "n4_fake_z",
            False,
        ],

        [
            "structural_equals_occupied",
            False,
        ],

        [
            "height_threshold_selected",
            False,
        ],

        [
            "candidate_windows_m",
            "0.50,0.75,1.00",
        ],

        [
            "unknown_policy",
            "remain unknown",
        ],
    ],
    columns=[
        "parameter",
        "value",
    ],
)


contract.to_csv(
    OUTPUT / "d2_design_contract.csv",
    index=False,
)


# =============================================================================
# FINAL
# =============================================================================

print(
    "\n" + "=" * 96
)

print(
    "COMPARISON SUMMARY"
)

print(
    "=" * 96
)


print(
    summary_df.to_string(
        index=False
    )
)


print(
    "\nOUTPUT"
)

print(
    "-" * 96
)

print(
    OUTPUT.resolve()
)


print(
    "\nSOLIDIFIED SEMANTICS"
)

print(
    "-" * 96
)

print(
    "FREE       : authoritative C / 0.25 m trajectory evidence"
)

print(
    "DIRECT     : real landmark observation with Z + confidence"
)

print(
    "N4         : structural inference; preserved separately"
)

print(
    "CANDIDATE  : direct structure satisfying tested |dZ| window"
)

print(
    "UNKNOWN    : remains unknown"
)


print(
    "\nIMPORTANT"
)

print(
    "-" * 96
)

print(
    "No candidate is authoritative OCCUPIED yet."
)

print(
    "No structural evidence was deleted."
)

print(
    "No N4 cell was assigned fake height."
)

print(
    "No N4 cell was converted into direct observation."
)

print(
    "Authoritative FREE model was not modified."
)

print(
    "No distance reliability gate is used for this simulation."
)

print(
    "No final 600x600 map was generated."
)


print(
    "\n" + "=" * 96
)

print(
    "PHASE D2 CANDIDATE GENERATION COMPLETE"
)

print(
    "=" * 96
)