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
    "sim_logs/c5_confidence"
)

# Saturating exponential candidates.
EXP_K_VALUES = [2.0, 3.0, 5.0]


# ================================================================
# VISUALIZATION
# ================================================================

def save_field(path, field):
    """
    Save confidence field as grayscale diagnostic.

    0.0 -> black
    1.0 -> white

    World +Y displayed upward.
    """

    image = np.clip(
        field * 255.0,
        0,
        255,
    ).astype(np.uint8)

    image = np.flipud(image)

    cv2.imwrite(
        str(path),
        image,
    )


# ================================================================
# CONFIDENCE FUNCTIONS
# ================================================================

def log_confidence(evidence):
    """
    C = log(1+n) / log(1+n_max)
    """

    result = np.zeros_like(
        evidence,
        dtype=np.float32,
    )

    mask = evidence > 0

    if not np.any(mask):
        return result

    nmax = float(np.max(evidence[mask]))

    result[mask] = (
        np.log1p(evidence[mask])
        / np.log1p(nmax)
    )

    return result


def sqrt_confidence(evidence):
    """
    C = sqrt(n / n_max)
    """

    result = np.zeros_like(
        evidence,
        dtype=np.float32,
    )

    mask = evidence > 0

    if not np.any(mask):
        return result

    nmax = float(np.max(evidence[mask]))

    result[mask] = np.sqrt(
        evidence[mask] / nmax
    )

    return result


def exponential_confidence(evidence, k):
    """
    C = 1 - exp(-n/k)
    """

    result = np.zeros_like(
        evidence,
        dtype=np.float32,
    )

    mask = evidence > 0

    result[mask] = (
        1.0
        - np.exp(
            -evidence[mask] / float(k)
        )
    )

    return result


# ================================================================
# N4 CONFIDENCE
# ================================================================

def build_n4_confidence(
    original_mask,
    n4_mask,
):
    """
    Compute confidence for N4 inferred cells from the amount of
    ORIGINAL local support.

    N4 rule guarantees >=4 original neighbours.

    Mapping:

        4 neighbours -> 0.45
        5 neighbours -> 0.55
        6 neighbours -> 0.65
        7 neighbours -> 0.75
        8 neighbours -> 0.85

    These values are diagnostic candidates, not yet final.
    """

    binary = original_mask.astype(np.uint8)

    kernel = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    kernel[1, 1] = 0

    neighbour_count = cv2.filter2D(
        binary,
        cv2.CV_16U,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )

    added = (
        n4_mask
        & ~original_mask
    )

    inferred = np.zeros(
        original_mask.shape,
        dtype=np.float32,
    )

    # Linear local-support mapping.
    inferred[added] = (
        0.45
        + 0.10
        * (
            neighbour_count[added]
            - 4
        )
    )

    inferred = np.clip(
        inferred,
        0.0,
        0.85,
    )

    return inferred, neighbour_count


# ================================================================
# REPORTING
# ================================================================

def report_field(
    name,
    observed_conf,
    inferred_conf,
    original_mask,
    added_mask,
):
    """
    Print confidence statistics separately for directly observed
    and inferred cells.
    """

    obs = observed_conf[original_mask]
    inf = inferred_conf[added_mask]

    print(f"\n{name}")
    print("-" * 80)

    print("OBSERVED")

    if len(obs):
        print(
            "  min     :",
            float(np.min(obs))
        )
        print(
            "  median  :",
            float(np.median(obs))
        )
        print(
            "  75%     :",
            float(np.percentile(obs, 75))
        )
        print(
            "  95%     :",
            float(np.percentile(obs, 95))
        )
        print(
            "  max     :",
            float(np.max(obs))
        )

    print("INFERRED N4")

    if len(inf):
        print(
            "  min     :",
            float(np.min(inf))
        )
        print(
            "  median  :",
            float(np.median(inf))
        )
        print(
            "  75%     :",
            float(np.percentile(inf, 75))
        )
        print(
            "  95%     :",
            float(np.percentile(inf, 95))
        )
        print(
            "  max     :",
            float(np.max(inf))
        )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 84)
    print("PHASE C5A : STRUCTURAL CONFIDENCE FIELD DIAGNOSTIC")
    print("=" * 84)

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Missing {RAW_FILE}"
        )

    if not N4_FILE.exists():
        raise FileNotFoundError(
            f"Missing {N4_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # LOAD
    # ------------------------------------------------------------

    evidence = np.load(
        RAW_FILE
    ).astype(np.float32)

    n4_mask = np.load(
        N4_FILE
    ).astype(bool)

    original_mask = (
        np.isfinite(evidence)
        & (evidence > 0)
    )

    added_mask = (
        n4_mask
        & ~original_mask
    )

    print("\nINPUT")
    print("-" * 84)

    print(
        "Grid                    :",
        evidence.shape
    )

    print(
        "Observed cells          :",
        int(np.count_nonzero(original_mask))
    )

    print(
        "N4 inferred cells       :",
        int(np.count_nonzero(added_mask))
    )

    print(
        "Maximum landmark support:",
        float(np.max(evidence))
    )

    # ------------------------------------------------------------
    # RAW SUPPORT DISTRIBUTION
    # ------------------------------------------------------------

    support = evidence[original_mask]

    print("\nRAW OBSERVATION SUPPORT")
    print("-" * 84)

    for q in [
        0,
        25,
        50,
        75,
        90,
        95,
        99,
        100,
    ]:

        print(
            f"{q:3d}% :",
            float(np.percentile(support, q))
        )

    for threshold in [
        1,
        2,
        3,
        5,
        10,
        20,
        50,
    ]:

        count = int(
            np.count_nonzero(
                support >= threshold
            )
        )

        print(
            f"support >= {threshold:2d} : "
            f"{count:5d} "
            f"({100.0 * count / len(support):7.3f}%)"
        )

    # ------------------------------------------------------------
    # N4 confidence
    # ------------------------------------------------------------

    inferred_conf, neighbour_count = (
        build_n4_confidence(
            original_mask,
            n4_mask,
        )
    )

    # ------------------------------------------------------------
    # OPTION A : LOG
    # ------------------------------------------------------------

    log_conf = log_confidence(
        evidence
    )

    combined_log = np.maximum(
        log_conf,
        inferred_conf,
    )

    save_field(
        OUTPUT_DIR / "confidence_log.png",
        combined_log,
    )

    np.save(
        OUTPUT_DIR / "confidence_log.npy",
        combined_log,
    )

    report_field(
        "OPTION A : LOGARITHMIC",
        log_conf,
        inferred_conf,
        original_mask,
        added_mask,
    )

    # ------------------------------------------------------------
    # OPTION B : SQRT
    # ------------------------------------------------------------

    sqrt_conf = sqrt_confidence(
        evidence
    )

    combined_sqrt = np.maximum(
        sqrt_conf,
        inferred_conf,
    )

    save_field(
        OUTPUT_DIR / "confidence_sqrt.png",
        combined_sqrt,
    )

    np.save(
        OUTPUT_DIR / "confidence_sqrt.npy",
        combined_sqrt,
    )

    report_field(
        "OPTION B : SQUARE ROOT",
        sqrt_conf,
        inferred_conf,
        original_mask,
        added_mask,
    )

    # ------------------------------------------------------------
    # OPTION C : EXPONENTIAL
    # ------------------------------------------------------------

    for k in EXP_K_VALUES:

        exp_conf = exponential_confidence(
            evidence,
            k,
        )

        combined_exp = np.maximum(
            exp_conf,
            inferred_conf,
        )

        tag = str(k).replace(".", "p")

        save_field(
            OUTPUT_DIR
            / f"confidence_exp_k_{tag}.png",
            combined_exp,
        )

        np.save(
            OUTPUT_DIR
            / f"confidence_exp_k_{tag}.npy",
            combined_exp,
        )

        report_field(
            f"OPTION C : EXPONENTIAL k={k}",
            exp_conf,
            inferred_conf,
            original_mask,
            added_mask,
        )

    # ------------------------------------------------------------
    # REFERENCE TABLE
    # ------------------------------------------------------------

    print("\n" + "=" * 84)
    print("REFERENCE : CONFIDENCE BY LANDMARK SUPPORT")
    print("=" * 84)

    levels = np.array(
        [1, 2, 3, 5, 10, 20, 50, 100, 342],
        dtype=np.float32,
    )

    nmax = float(
        np.max(evidence)
    )

    print(
        f"{'n':>6}"
        f"{'LOG':>12}"
        f"{'SQRT':>12}"
        f"{'EXP k2':>12}"
        f"{'EXP k3':>12}"
        f"{'EXP k5':>12}"
    )

    print("-" * 66)

    for n in levels:

        log_v = (
            np.log1p(n)
            / np.log1p(nmax)
        )

        sqrt_v = np.sqrt(
            n / nmax
        )

        exp2 = 1 - np.exp(-n / 2.0)
        exp3 = 1 - np.exp(-n / 3.0)
        exp5 = 1 - np.exp(-n / 5.0)

        print(
            f"{int(n):6d}"
            f"{log_v:12.4f}"
            f"{sqrt_v:12.4f}"
            f"{exp2:12.4f}"
            f"{exp3:12.4f}"
            f"{exp5:12.4f}"
        )

    # ------------------------------------------------------------
    # FINAL
    # ------------------------------------------------------------

    print("\nOUTPUT")
    print("-" * 84)

    print(
        OUTPUT_DIR.resolve()
    )

    print("\nGenerated confidence candidates:")
    print("  confidence_log")
    print("  confidence_sqrt")
    print("  confidence_exp_k_2p0")
    print("  confidence_exp_k_3p0")
    print("  confidence_exp_k_5p0")

    print("\nIMPORTANT")
    print("-" * 84)

    print(
        "No confidence formulation has been selected."
    )

    print(
        "N4 inferred cells remain separate from direct observations."
    )

    print(
        "No FREE-space inference has been performed."
    )

    print(
        "No final 600x600 map has been generated."
    )

    print("\n" + "=" * 84)
    print("PHASE C5A DIAGNOSTIC COMPLETE")
    print("=" * 84)


if __name__ == "__main__":
    main()
    