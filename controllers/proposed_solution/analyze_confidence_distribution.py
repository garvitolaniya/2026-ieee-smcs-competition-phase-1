import numpy as np
import cv2
from pathlib import Path


# ================================================================
# CONFIGURATION
# ================================================================

RAW_FILE = Path("sim_logs/c4_diagnostics/raw.npy")
N4_FILE = Path(
    "sim_logs/c4_structural_smoothing/neighbor_min_4.npy"
)

OUTPUT_DIR = Path(
    "sim_logs/c5_confidence/distribution"
)

K_VALUES = [2.0, 3.0, 5.0]

# Diagnostic confidence bands only.
BANDS = [
    ("VERY LOW", 0.00, 0.25),
    ("LOW",      0.25, 0.50),
    ("MEDIUM",   0.50, 0.75),
    ("HIGH",     0.75, 0.90),
    ("VERY HIGH",0.90, 1.01),
]


# ================================================================
# HELPERS
# ================================================================

def exp_confidence(evidence, k):

    out = np.zeros_like(
        evidence,
        dtype=np.float32
    )

    mask = evidence > 0

    out[mask] = (
        1.0
        - np.exp(
            -evidence[mask] / float(k)
        )
    )

    return out


def n4_confidence(original, n4):

    kernel = np.ones(
        (3, 3),
        dtype=np.uint8
    )

    kernel[1, 1] = 0

    support = cv2.filter2D(
        original.astype(np.uint8),
        cv2.CV_16U,
        kernel,
        borderType=cv2.BORDER_CONSTANT
    )

    added = n4 & ~original

    conf = np.zeros(
        original.shape,
        dtype=np.float32
    )

    conf[added] = (
        0.45
        + 0.10 * (
            support[added] - 4
        )
    )

    conf = np.clip(
        conf,
        0.0,
        0.85
    )

    return conf, support, added


def print_bands(values):

    total = len(values)

    for name, lo, hi in BANDS:

        count = int(
            np.count_nonzero(
                (values >= lo)
                & (values < hi)
            )
        )

        pct = (
            100.0 * count / total
            if total else 0.0
        )

        print(
            f"{name:10s} "
            f"[{lo:.2f},{hi:.2f}) : "
            f"{count:5d} "
            f"({pct:7.3f}%)"
        )


def print_percentiles(values):

    for q in [
        0, 25, 50, 75,
        90, 95, 99, 100
    ]:

        print(
            f"{q:3d}% : "
            f"{np.percentile(values, q):.6f}"
        )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 86)
    print("PHASE C5B : CONFIDENCE OPERATING-POINT DIAGNOSTIC")
    print("=" * 86)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    evidence = np.load(
        RAW_FILE
    ).astype(np.float32)

    n4 = np.load(
        N4_FILE
    ).astype(bool)

    original = (
        np.isfinite(evidence)
        & (evidence > 0)
    )

    inferred_conf, n4_support, added = (
        n4_confidence(
            original,
            n4
        )
    )

    structural = original | added

    print("\nSTRUCTURAL MAP")
    print("-" * 86)

    print(
        "Observed cells          :",
        np.count_nonzero(original)
    )

    print(
        "N4 inferred cells       :",
        np.count_nonzero(added)
    )

    print(
        "Total structural cells  :",
        np.count_nonzero(structural)
    )

    print(
        "Observed fraction       :",
        f"{100*np.count_nonzero(original)/np.count_nonzero(structural):.3f}%"
    )

    print(
        "Inferred fraction       :",
        f"{100*np.count_nonzero(added)/np.count_nonzero(structural):.3f}%"
    )

    # ============================================================
    # Compare k
    # ============================================================

    summaries = []

    for k in K_VALUES:

        observed_conf = exp_confidence(
            evidence,
            k
        )

        combined = np.zeros_like(
            evidence,
            dtype=np.float32
        )

        # Preserve provenance:
        # observed confidence comes ONLY from measurements.
        combined[original] = observed_conf[original]

        # inferred confidence comes ONLY from N4.
        combined[added] = inferred_conf[added]

        obs_values = combined[original]
        inf_values = combined[added]
        all_values = combined[structural]

        print("\n" + "=" * 86)
        print(f"EXPONENTIAL CONFIDENCE : k={k}")
        print("=" * 86)

        print("\nOBSERVED CELLS")
        print("-" * 86)
        print_percentiles(obs_values)

        print("\nObserved confidence bands")
        print("-" * 86)
        print_bands(obs_values)

        print("\nN4 INFERRED CELLS")
        print("-" * 86)
        print_percentiles(inf_values)

        print("\nN4 confidence bands")
        print("-" * 86)
        print_bands(inf_values)

        print("\nCOMPLETE STRUCTURAL MAP")
        print("-" * 86)
        print_percentiles(all_values)

        print("\nComplete-map confidence bands")
        print("-" * 86)
        print_bands(all_values)

        # --------------------------------------------------------
        # Direct vs inferred ordering diagnostics
        # --------------------------------------------------------

        obs_single = observed_conf[
            original & (evidence == 1)
        ]

        obs_two = observed_conf[
            original & (evidence == 2)
        ]

        obs_three = observed_conf[
            original & (evidence == 3)
        ]

        print("\nDIRECT-vs-INFERRED ORDERING")
        print("-" * 86)

        if len(obs_single):
            print(
                "1-observation confidence :",
                float(obs_single[0])
            )

        if len(obs_two):
            print(
                "2-observation confidence :",
                float(obs_two[0])
            )

        if len(obs_three):
            print(
                "3-observation confidence :",
                float(obs_three[0])
            )

        print(
            "N4 minimum confidence    :",
            float(np.min(inf_values))
        )

        print(
            "N4 median confidence     :",
            float(np.median(inf_values))
        )

        print(
            "N4 maximum confidence    :",
            float(np.max(inf_values))
        )

        # --------------------------------------------------------
        # How many structural cells remain weak?
        # --------------------------------------------------------

        below_025 = np.count_nonzero(
            all_values < 0.25
        )

        below_050 = np.count_nonzero(
            all_values < 0.50
        )

        above_075 = np.count_nonzero(
            all_values >= 0.75
        )

        total = len(all_values)

        summaries.append(
            (
                k,
                float(np.median(obs_values)),
                float(np.median(all_values)),
                100.0 * below_025 / total,
                100.0 * below_050 / total,
                100.0 * above_075 / total,
            )
        )

        # --------------------------------------------------------
        # Save candidate field
        # --------------------------------------------------------

        np.save(
            OUTPUT_DIR
            / f"combined_k{k:g}.npy",
            combined
        )

        img = np.clip(
            combined * 255,
            0,
            255
        ).astype(np.uint8)

        cv2.imwrite(
            str(
                OUTPUT_DIR
                / f"combined_k{k:g}.png"
            ),
            np.flipud(img)
        )

    # ============================================================
    # SUMMARY
    # ============================================================

    print("\n" + "=" * 86)
    print("OPERATING-POINT COMPARISON")
    print("=" * 86)

    print(
        f"{'k':>6}"
        f"{'Obs median':>14}"
        f"{'Map median':>14}"
        f"{'<0.25 %':>12}"
        f"{'<0.50 %':>12}"
        f"{'>=0.75 %':>12}"
    )

    print("-" * 70)

    for row in summaries:

        k, obs_med, map_med, p25, p50, p75 = row

        print(
            f"{k:6.1f}"
            f"{obs_med:14.4f}"
            f"{map_med:14.4f}"
            f"{p25:12.3f}"
            f"{p50:12.3f}"
            f"{p75:12.3f}"
        )

    # ============================================================
    # PROVENANCE MAP
    # ============================================================

    provenance = np.zeros(
        original.shape,
        dtype=np.uint8
    )

    provenance[original] = 1
    provenance[added] = 2

    np.save(
        OUTPUT_DIR / "provenance.npy",
        provenance
    )

    print("\nPROVENANCE")
    print("-" * 86)
    print("0 = unknown")
    print("1 = directly observed")
    print("2 = N4 inferred")

    print("\nIMPORTANT")
    print("-" * 86)

    print(
        "Confidence bands are diagnostic only."
    )

    print(
        "No occupancy threshold has been selected."
    )

    print(
        "No structural cells are removed by this test."
    )

    print(
        "k=3 remains a candidate until this output is reviewed."
    )

    print(
        "No FREE-space inference has been performed."
    )

    print(
        "No final 600x600 map has been generated."
    )

    print("\nOUTPUT")
    print("-" * 86)
    print(OUTPUT_DIR.resolve())

    print("\n" + "=" * 86)
    print("PHASE C5B COMPLETE")
    print("=" * 86)


if __name__ == "__main__":
    main()