import numpy as np
import cv2
import csv
from pathlib import Path


# ================================================================
# PHASE C5 : PROVENANCE-FIRST STRUCTURAL WORLD MODEL
# ================================================================

RAW_EVIDENCE_FILE = Path(
    "sim_logs/c4_diagnostics/raw.npy"
)

N4_FILE = Path(
    "sim_logs/c4_structural_smoothing/neighbor_min_4.npy"
)

Z_MEAN_FILE = Path(
    "sim_logs/c4_diagnostics/z_mean.npy"
)

METADATA_FILE = Path(
    "sim_logs/c4_diagnostics/metric_grid_metadata.csv"
)

OUTPUT_DIR = Path(
    "sim_logs/world_model"
)


# ------------------------------------------------
# Locked C5 observed-confidence parameter
# ------------------------------------------------

OBSERVED_CONFIDENCE_K = 3.0


# ================================================================
# OBSERVED CONFIDENCE
# ================================================================

def observed_confidence_from_support(
    evidence,
    k=OBSERVED_CONFIDENCE_K,
):
    """
    Direct-observation confidence.

        C_obs(n) = 1 - exp(-n/k)

    Only directly observed cells receive this confidence.

    Unknown and N4-only cells remain zero here.
    """

    evidence = np.asarray(
        evidence,
        dtype=np.float32,
    )

    confidence = np.zeros_like(
        evidence,
        dtype=np.float32,
    )

    observed = (
        np.isfinite(evidence)
        & (evidence > 0)
    )

    confidence[observed] = (
        1.0
        - np.exp(
            -evidence[observed] / float(k)
        )
    )

    confidence = np.clip(
        confidence,
        0.0,
        1.0,
    )

    return confidence


# ================================================================
# N4 ORIGINAL-NEIGHBOUR SUPPORT
# ================================================================

def compute_n4_support(
    observed_mask,
    inferred_mask,
):
    """
    Count DIRECTLY OBSERVED neighbours around each cell.

    For N4 inferred cells this should be in [4, 8].

    Critically:
        inferred cells do NOT support other inferred cells.

    Therefore N4 remains one-step structural inference from
    original evidence.
    """

    kernel = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    kernel[1, 1] = 0

    neighbour_count = cv2.filter2D(
        observed_mask.astype(np.uint8),
        cv2.CV_16U,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )

    n4_support = np.zeros(
        observed_mask.shape,
        dtype=np.uint8,
    )

    n4_support[inferred_mask] = (
        neighbour_count[inferred_mask]
        .astype(np.uint8)
    )

    return n4_support


# ================================================================
# SAVE IMAGE
# ================================================================

def save_gray(path, array, scale=255.0):

    image = np.clip(
        array.astype(np.float32) * scale,
        0,
        255,
    ).astype(np.uint8)

    # World +Y upwards for visualization.
    image = np.flipud(image)

    cv2.imwrite(
        str(path),
        image,
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 88)
    print("PHASE C5 : PROVENANCE-FIRST STRUCTURAL WORLD MODEL")
    print("=" * 88)

    # ------------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------------

    for path in [
        RAW_EVIDENCE_FILE,
        N4_FILE,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required input missing: {path}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # Load C4 outputs
    # ------------------------------------------------------------

    raw_evidence = np.load(
        RAW_EVIDENCE_FILE
    ).astype(np.float32)

    n4_candidate = np.load(
        N4_FILE
    ).astype(bool)

    if raw_evidence.shape != n4_candidate.shape:
        raise RuntimeError(
            "Shape mismatch between raw evidence and N4 grid: "
            f"{raw_evidence.shape} vs {n4_candidate.shape}"
        )

    # ------------------------------------------------------------
    # DIRECT OBSERVATIONS
    # ------------------------------------------------------------

    observed_mask = (
        np.isfinite(raw_evidence)
        & (raw_evidence > 0)
    )

    # ------------------------------------------------------------
    # N4-ONLY CELLS
    # ------------------------------------------------------------

    inferred_mask = (
        n4_candidate
        & ~observed_mask
    )

    # ------------------------------------------------------------
    # COMPLETE STRUCTURAL SUPPORT
    # ------------------------------------------------------------

    structural_mask = (
        observed_mask
        | inferred_mask
    )

    # ------------------------------------------------------------
    # PROVENANCE
    #
    # 0 = unknown
    # 1 = direct VIO landmark evidence
    # 2 = N4 structural inference
    # ------------------------------------------------------------

    provenance = np.zeros(
        raw_evidence.shape,
        dtype=np.uint8,
    )

    provenance[observed_mask] = 1
    provenance[inferred_mask] = 2

    # ------------------------------------------------------------
    # OBSERVED CONFIDENCE
    # ------------------------------------------------------------

    observed_confidence = (
        observed_confidence_from_support(
            raw_evidence,
            OBSERVED_CONFIDENCE_K,
        )
    )

    # ------------------------------------------------------------
    # N4 SUPPORT
    # ------------------------------------------------------------

    n4_support = compute_n4_support(
        observed_mask,
        inferred_mask,
    )

    # ============================================================
    # INTEGRITY CHECKS
    # ============================================================

    print("\nINTEGRITY CHECKS")
    print("-" * 88)

    # Observed and inferred must never overlap.

    overlap = int(
        np.count_nonzero(
            observed_mask & inferred_mask
        )
    )

    print(
        "Observed/inferred overlap :",
        overlap
    )

    if overlap != 0:
        raise RuntimeError(
            "Observed and inferred masks overlap."
        )

    # Structural mask must equal union.

    expected_structural = (
        observed_mask | inferred_mask
    )

    if not np.array_equal(
        structural_mask,
        expected_structural,
    ):
        raise RuntimeError(
            "Structural mask integrity failure."
        )

    # Provenance must agree with masks.

    if np.any(
        provenance[observed_mask] != 1
    ):
        raise RuntimeError(
            "Observed provenance corruption."
        )

    if np.any(
        provenance[inferred_mask] != 2
    ):
        raise RuntimeError(
            "N4 provenance corruption."
        )

    unknown_mask = ~structural_mask

    if np.any(
        provenance[unknown_mask] != 0
    ):
        raise RuntimeError(
            "Unknown provenance corruption."
        )

    # Observed confidence only belongs to directly observed cells.

    if np.any(
        observed_confidence[~observed_mask] != 0
    ):
        raise RuntimeError(
            "Observed confidence leaked into non-observed cells."
        )

    # N4 support only belongs to inferred cells.

    if np.any(
        n4_support[~inferred_mask] != 0
    ):
        raise RuntimeError(
            "N4 support leaked outside inferred cells."
        )

    # N4 was defined as minimum-four-neighbour inference.

    if np.any(
        n4_support[inferred_mask] < 4
    ):
        bad = int(
            np.count_nonzero(
                n4_support[inferred_mask] < 4
            )
        )

        raise RuntimeError(
            f"N4 integrity failure: {bad} inferred cells "
            "have support < 4."
        )

    if np.any(
        n4_support[inferred_mask] > 8
    ):
        raise RuntimeError(
            "Impossible N4 support > 8 detected."
        )

    print("All integrity checks      : PASS")

    # ============================================================
    # STATISTICS
    # ============================================================

    observed_count = int(
        np.count_nonzero(observed_mask)
    )

    inferred_count = int(
        np.count_nonzero(inferred_mask)
    )

    structural_count = int(
        np.count_nonzero(structural_mask)
    )

    unknown_count = int(
        structural_mask.size
        - structural_count
    )

    print("\nWORLD MODEL")
    print("-" * 88)

    print(
        "Grid                     :",
        structural_mask.shape
    )

    print(
        "Total metric cells       :",
        structural_mask.size
    )

    print(
        "Observed cells           :",
        observed_count
    )

    print(
        "N4 inferred cells        :",
        inferred_count
    )

    print(
        "Structural cells         :",
        structural_count
    )

    print(
        "Unknown cells            :",
        unknown_count
    )

    print(
        "Observed / structural    :",
        f"{100.0 * observed_count / structural_count:.3f}%"
    )

    print(
        "Inferred / structural    :",
        f"{100.0 * inferred_count / structural_count:.3f}%"
    )

    # ------------------------------------------------------------
    # Observed evidence
    # ------------------------------------------------------------

    evidence_values = raw_evidence[
        observed_mask
    ]

    confidence_values = observed_confidence[
        observed_mask
    ]

    print("\nDIRECT OBSERVATION MODEL")
    print("-" * 88)

    print(
        "Confidence model         : "
        "1 - exp(-landmark_support / 3)"
    )

    print(
        "Minimum landmark support :",
        float(np.min(evidence_values))
    )

    print(
        "Median landmark support  :",
        float(np.median(evidence_values))
    )

    print(
        "Maximum landmark support :",
        float(np.max(evidence_values))
    )

    print(
        "Minimum confidence       :",
        float(np.min(confidence_values))
    )

    print(
        "Median confidence        :",
        float(np.median(confidence_values))
    )

    print(
        "95% confidence           :",
        float(np.percentile(
            confidence_values,
            95
        ))
    )

    print(
        "Maximum confidence       :",
        float(np.max(confidence_values))
    )

    # ------------------------------------------------------------
    # N4 support
    # ------------------------------------------------------------

    support_values = n4_support[
        inferred_mask
    ]

    print("\nN4 STRUCTURAL INFERENCE")
    print("-" * 88)

    print(
        "N4 confidence assigned   : NO"
    )

    print(
        "Inference representation : original-neighbour support"
    )

    print(
        "Minimum support          :",
        int(np.min(support_values))
    )

    print(
        "Median support           :",
        float(np.median(support_values))
    )

    print(
        "Maximum support          :",
        int(np.max(support_values))
    )

    for n in range(4, 9):

        count = int(
            np.count_nonzero(
                support_values == n
            )
        )

        pct = (
            100.0 * count / inferred_count
            if inferred_count else 0.0
        )

        print(
            f"Support = {n}             : "
            f"{count:5d} ({pct:7.3f}%)"
        )

    # ============================================================
    # OPTIONAL Z METADATA
    # ============================================================

    z_metadata_saved = False

    if Z_MEAN_FILE.exists():

        z_mean = np.load(
            Z_MEAN_FILE
        ).astype(np.float32)

        if z_mean.shape != raw_evidence.shape:
            raise RuntimeError(
                "z_mean shape does not match metric grid."
            )

        np.save(
            OUTPUT_DIR / "z_mean.npy",
            z_mean,
        )

        z_metadata_saved = True

    # ============================================================
    # SAVE AUTHORITATIVE WORLD-MODEL ARRAYS
    # ============================================================

    np.save(
        OUTPUT_DIR / "metric_evidence.npy",
        raw_evidence,
    )

    np.save(
        OUTPUT_DIR / "observed_mask.npy",
        observed_mask,
    )

    np.save(
        OUTPUT_DIR / "observed_confidence.npy",
        observed_confidence,
    )

    np.save(
        OUTPUT_DIR / "n4_inferred_mask.npy",
        inferred_mask,
    )

    np.save(
        OUTPUT_DIR / "n4_support.npy",
        n4_support,
    )

    np.save(
        OUTPUT_DIR / "structural_mask.npy",
        structural_mask,
    )

    np.save(
        OUTPUT_DIR / "provenance.npy",
        provenance,
    )

    # ============================================================
    # COPY GRID METADATA IF AVAILABLE
    # ============================================================

    if METADATA_FILE.exists():

        text = METADATA_FILE.read_text()

        (
            OUTPUT_DIR
            / "metric_grid_metadata.csv"
        ).write_text(text)

    # ============================================================
    # MACHINE-READABLE MODEL DESCRIPTION
    # ============================================================

    description_file = (
        OUTPUT_DIR
        / "world_model_description.csv"
    )

    with description_file.open(
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "parameter",
            "value",
        ])

        writer.writerow([
            "grid_height_cells",
            structural_mask.shape[0],
        ])

        writer.writerow([
            "grid_width_cells",
            structural_mask.shape[1],
        ])

        writer.writerow([
            "observed_cells",
            observed_count,
        ])

        writer.writerow([
            "n4_inferred_cells",
            inferred_count,
        ])

        writer.writerow([
            "structural_cells",
            structural_count,
        ])

        writer.writerow([
            "observed_confidence_model",
            "1-exp(-n/3)",
        ])

        writer.writerow([
            "n4_rule",
            ">=4 directly-observed neighbours in 8-neighbourhood",
        ])

        writer.writerow([
            "provenance_0",
            "unknown",
        ])

        writer.writerow([
            "provenance_1",
            "directly_observed",
        ])

        writer.writerow([
            "provenance_2",
            "n4_inferred",
        ])

    # ============================================================
    # DIAGNOSTIC IMAGES
    # ================================================================

    save_gray(
        OUTPUT_DIR
        / "observed_confidence.png",
        observed_confidence,
    )

    save_gray(
        OUTPUT_DIR
        / "structural_mask.png",
        structural_mask.astype(
            np.float32
        ),
    )

    # N4 support visualization:
    # support 4..8 -> grayscale
    n4_support_vis = np.zeros_like(
        raw_evidence,
        dtype=np.float32,
    )

    if inferred_count:

        n4_support_vis[
            inferred_mask
        ] = (
            n4_support[
                inferred_mask
            ].astype(np.float32)
            / 8.0
        )

    save_gray(
        OUTPUT_DIR
        / "n4_support.png",
        n4_support_vis,
    )

    # ------------------------------------------------------------
    # Provenance visualization
    #
    # BLACK = unknown
    # WHITE = observed
    # GRAY  = N4 inferred
    # ------------------------------------------------------------

    provenance_vis = np.zeros(
        provenance.shape,
        dtype=np.uint8,
    )

    provenance_vis[
        provenance == 1
    ] = 255

    provenance_vis[
        provenance == 2
    ] = 120

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / "provenance.png"
        ),
        np.flipud(
            provenance_vis
        ),
    )

    # ============================================================
    # FINAL REPORT
    # ================================================================

    print("\nOUTPUT")
    print("-" * 88)

    print(
        OUTPUT_DIR.resolve()
    )

    print("\nAuthoritative arrays:")
    print("  metric_evidence.npy")
    print("  observed_mask.npy")
    print("  observed_confidence.npy")
    print("  n4_inferred_mask.npy")
    print("  n4_support.npy")
    print("  structural_mask.npy")
    print("  provenance.npy")

    if z_metadata_saved:
        print("  z_mean.npy")

    print("\nMetadata:")
    print("  world_model_description.csv")

    if METADATA_FILE.exists():
        print("  metric_grid_metadata.csv")

    print("\nDiagnostics:")
    print("  observed_confidence.png")
    print("  structural_mask.png")
    print("  n4_support.png")
    print("  provenance.png")

    print("\nSEMANTICS")
    print("-" * 88)

    print(
        "observed_confidence = confidence in DIRECT landmark evidence"
    )

    print(
        "n4_support          = strength of LOCAL structural inference"
    )

    print(
        "structural_mask     = observed OR N4-inferred structure"
    )

    print(
        "provenance          = source of each structural cell"
    )

    print("\nIMPORTANT")
    print("-" * 88)

    print(
        "N4 inferred cells were NOT converted into fake observations."
    )

    print(
        "N4 inferred cells were NOT assigned observed confidence."
    )

    print(
        "No structural cells were deleted."
    )

    print(
        "No FREE-space inference was performed."
    )

    print(
        "No occupied/free threshold was applied."
    )

    print(
        "No final 600x600 competition map was generated."
    )

    print("\n" + "=" * 88)
    print("PHASE C5 WORLD MODEL BUILD COMPLETE")
    print("=" * 88)


if __name__ == "__main__":
    main()