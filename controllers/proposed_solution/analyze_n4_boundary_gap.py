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
    "sim_logs/c4_structural_smoothing/n4_boundary_gap"
)

RESOLUTION_M = 0.25


# ================================================================
# HELPERS
# ================================================================

def count_directional_support(mask):
    """
    For every cell, determine whether ORIGINAL evidence exists
    in the four principal directions around that cell.

    Directions:
        left
        right
        up
        down

    Only immediate 8-connected neighbourhood is examined.
    """

    m = mask.astype(bool)

    up = np.zeros_like(m)
    down = np.zeros_like(m)
    left = np.zeros_like(m)
    right = np.zeros_like(m)

    up[1:, :] = m[:-1, :]
    down[:-1, :] = m[1:, :]
    left[:, 1:] = m[:, :-1]
    right[:, :-1] = m[:, 1:]

    return up, down, left, right


def neighbour_count_8(mask):
    binary = mask.astype(np.uint8)

    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0

    return cv2.filter2D(
        binary,
        cv2.CV_16U,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 84)
    print("PHASE C4D : N4 BOUNDARY-vs-GAP DIAGNOSTIC")
    print("=" * 84)

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Missing raw evidence file: {RAW_FILE}"
        )

    if not N4_FILE.exists():
        raise FileNotFoundError(
            f"Missing N4 file: {N4_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # LOAD
    # ------------------------------------------------------------

    raw = np.load(RAW_FILE)

    original = (
        np.isfinite(raw)
        & (raw > 0)
    )

    n4 = np.load(N4_FILE).astype(bool)

    if original.shape != n4.shape:
        raise RuntimeError(
            f"Shape mismatch: original={original.shape}, N4={n4.shape}"
        )

    added = n4 & ~original

    original_count = int(np.count_nonzero(original))
    added_count = int(np.count_nonzero(added))

    print("\nINPUT")
    print("-" * 84)
    print("Grid                    :", original.shape)
    print("Resolution              :", RESOLUTION_M, "m/cell")
    print("Original evidence cells :", original_count)
    print("N4 added cells          :", added_count)

    # ------------------------------------------------------------
    # 8-NEIGHBOUR SUPPORT
    # ------------------------------------------------------------

    support8 = neighbour_count_8(original)

    added_support = support8[added]

    print("\nN4 LOCAL SUPPORT")
    print("-" * 84)

    if added_count:

        print(
            "Minimum support         :",
            int(np.min(added_support))
        )

        print(
            "Median support          :",
            float(np.median(added_support))
        )

        print(
            "95% support             :",
            float(np.percentile(added_support, 95))
        )

        print(
            "Maximum support         :",
            int(np.max(added_support))
        )

        for n in range(4, 9):

            count = int(
                np.count_nonzero(added_support == n)
            )

            pct = (
                100.0 * count / added_count
                if added_count else 0.0
            )

            print(
                f"Exactly {n} neighbours   : "
                f"{count:5d} ({pct:7.3f}%)"
            )

    # ------------------------------------------------------------
    # DIRECTIONAL SUPPORT
    # ------------------------------------------------------------

    up, down, left, right = count_directional_support(
        original
    )

    # Strong gap condition:
    #
    # evidence exists on BOTH sides along X
    # OR
    # evidence exists on BOTH sides along Y
    #
    # This means the new cell lies directly between observed
    # structure in at least one principal direction.
    #
    horizontal_gap = left & right
    vertical_gap = up & down

    axis_gap = added & (
        horizontal_gap | vertical_gap
    )

    # Very strong enclosure:
    #
    # evidence on both sides horizontally AND vertically.
    cross_enclosed = added & (
        horizontal_gap & vertical_gap
    )

    # ------------------------------------------------------------
    # DIAGONAL SUPPORT
    # ------------------------------------------------------------

    ul = np.zeros_like(original)
    ur = np.zeros_like(original)
    dl = np.zeros_like(original)
    dr = np.zeros_like(original)

    ul[1:, 1:] = original[:-1, :-1]
    ur[1:, :-1] = original[:-1, 1:]
    dl[:-1, 1:] = original[1:, :-1]
    dr[:-1, :-1] = original[1:, 1:]

    diagonal_gap_a = ul & dr
    diagonal_gap_b = ur & dl

    diagonal_gap = added & (
        diagonal_gap_a | diagonal_gap_b
    )

    # ------------------------------------------------------------
    # GAP CLASSIFICATION
    # ------------------------------------------------------------

    #
    # Tier A:
    # Directly enclosed across X/Y.
    #
    tier_a = axis_gap

    #
    # Tier B:
    # Not Tier A, but enclosed diagonally.
    #
    tier_b = (
        added
        & ~tier_a
        & diagonal_gap
    )

    #
    # Tier C:
    # Added by N4 due to >=4 neighbours,
    # but not demonstrably between opposite observations.
    #
    # These are the cells most likely to represent outward
    # thickening/boundary growth.
    #
    boundary_like = (
        added
        & ~tier_a
        & ~tier_b
    )

    count_a = int(np.count_nonzero(tier_a))
    count_b = int(np.count_nonzero(tier_b))
    count_boundary = int(
        np.count_nonzero(boundary_like)
    )

    count_cross = int(
        np.count_nonzero(cross_enclosed)
    )

    def pct(n):
        if added_count == 0:
            return 0.0

        return 100.0 * n / added_count

    print("\nGAP / BOUNDARY CLASSIFICATION")
    print("-" * 84)

    print(
        "Tier A axis-gap         :",
        f"{count_a:5d}",
        f"({pct(count_a):7.3f}%)"
    )

    print(
        "  cross-enclosed subset:",
        f"{count_cross:5d}",
        f"({pct(count_cross):7.3f}%)"
    )

    print(
        "Tier B diagonal-gap     :",
        f"{count_b:5d}",
        f"({pct(count_b):7.3f}%)"
    )

    print(
        "Boundary-like / other   :",
        f"{count_boundary:5d}",
        f"({pct(count_boundary):7.3f}%)"
    )

    total_classified = (
        count_a
        + count_b
        + count_boundary
    )

    print(
        "Classification total    :",
        total_classified
    )

    # ------------------------------------------------------------
    # SAFE-GAP MASK
    # ------------------------------------------------------------

    #
    # Diagnostic-only alternative:
    #
    # Keep all ORIGINAL evidence.
    # Keep N4 additions only when classified as
    # Tier A or Tier B.
    #
    # Do NOT select this automatically.
    #

    gap_only_added = tier_a | tier_b

    safe_gap_candidate = (
        original
        | gap_only_added
    )

    safe_added_count = int(
        np.count_nonzero(gap_only_added)
    )

    print("\nDIAGNOSTIC GAP-ONLY VARIANT")
    print("-" * 84)

    print(
        "N4 additions retained   :",
        safe_added_count,
        "/",
        added_count
    )

    print(
        "N4 additions retained % :",
        f"{pct(safe_added_count):.3f}%"
    )

    print(
        "Boundary-like excluded  :",
        count_boundary
    )

    # ------------------------------------------------------------
    # PHYSICAL SCALE
    # ------------------------------------------------------------

    print("\nPHYSICAL INTERPRETATION")
    print("-" * 84)

    print(
        "One grid cell           :",
        f"{RESOLUTION_M:.3f} m"
    )

    print(
        "Diagonal neighbour      :",
        f"{RESOLUTION_M * np.sqrt(2):.3f} m"
    )

    print(
        "N4 therefore operates only within the immediate "
        "local metric neighbourhood."
    )

    # ------------------------------------------------------------
    # SAVE VISUALIZATIONS
    # ------------------------------------------------------------

    #
    # Classification image:
    #
    # channel convention for OpenCV:
    #
    # original      = white
    # Tier A        = green
    # Tier B        = yellow
    # boundary-like = red
    #

    vis = np.zeros(
        (*original.shape, 3),
        dtype=np.uint8,
    )

    vis[original] = (255, 255, 255)

    # Green
    vis[tier_a] = (0, 255, 0)

    # Yellow
    vis[tier_b] = (0, 255, 255)

    # Red
    vis[boundary_like] = (0, 0, 255)

    vis = np.flipud(vis)

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / "n4_gap_boundary_classification.png"
        ),
        vis,
    )

    # ------------------------------------------------------------
    # Original vs complete N4
    # ------------------------------------------------------------

    n4_vis = np.zeros(
        (*original.shape, 3),
        dtype=np.uint8,
    )

    n4_vis[original] = (255, 255, 255)

    # Added = cyan-ish
    n4_vis[added] = (255, 255, 0)

    n4_vis = np.flipud(n4_vis)

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / "n4_all_additions.png"
        ),
        n4_vis,
    )

    # ------------------------------------------------------------
    # Gap-only diagnostic
    # ------------------------------------------------------------

    gap_vis = np.zeros(
        (*original.shape, 3),
        dtype=np.uint8,
    )

    gap_vis[original] = (255, 255, 255)

    gap_vis[gap_only_added] = (0, 255, 0)

    gap_vis = np.flipud(gap_vis)

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / "n4_gap_only_candidate.png"
        ),
        gap_vis,
    )

    np.save(
        OUTPUT_DIR / "n4_tier_a_axis_gap.npy",
        tier_a,
    )

    np.save(
        OUTPUT_DIR / "n4_tier_b_diagonal_gap.npy",
        tier_b,
    )

    np.save(
        OUTPUT_DIR / "n4_boundary_like.npy",
        boundary_like,
    )

    np.save(
        OUTPUT_DIR / "n4_gap_only_candidate.npy",
        safe_gap_candidate,
    )

    # ------------------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------------------

    print("\nOUTPUT")
    print("-" * 84)

    print(OUTPUT_DIR.resolve())

    print("\nGenerated:")
    print("  n4_gap_boundary_classification.png")
    print("  n4_all_additions.png")
    print("  n4_gap_only_candidate.png")
    print("  classification .npy files")

    print("\nIMPORTANT")
    print("-" * 84)

    print("This script does NOT modify neighbor_min_4.npy.")
    print("This script does NOT modify the VIO output.")
    print("This script does NOT generate the final map.")
    print("The gap-only variant is diagnostic only.")

    print("\n" + "=" * 84)
    print("PHASE C4D DIAGNOSTIC COMPLETE")
    print("=" * 84)


if __name__ == "__main__":
    main()