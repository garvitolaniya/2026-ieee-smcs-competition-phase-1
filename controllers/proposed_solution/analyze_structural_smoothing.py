import numpy as np
import cv2
from pathlib import Path


# ================================================================
# CONFIGURATION
# ================================================================

INPUT_DIR = Path("sim_logs/c4_diagnostics")
OUTPUT_DIR = Path("sim_logs/c4_structural_smoothing")

RAW_FILE = INPUT_DIR / "raw.npy"

# Candidate minimum number of occupied neighbours required before
# an empty cell is allowed to receive structural evidence.
NEIGHBOR_THRESHOLDS = [2, 3, 4]

# Small closing kernels only.
CLOSING_KERNELS = [3, 5]


# ================================================================
# HELPERS
# ================================================================

def save_binary_preview(path, mask):
    """
    Save map with +Y pointing upward.
    """
    image = (mask.astype(np.uint8) * 255)
    image = np.flipud(image)
    cv2.imwrite(str(path), image)


def analyze_candidate(name, candidate_mask, original_mask):
    """
    Measure:
      - original evidence retention
      - evidence loss
      - artificial expansion
      - distance of added cells from real/original evidence
    """

    original_count = int(np.count_nonzero(original_mask))
    candidate_count = int(np.count_nonzero(candidate_mask))

    retained = int(
        np.count_nonzero(candidate_mask & original_mask)
    )

    lost = original_count - retained

    added_mask = candidate_mask & ~original_mask
    added = int(np.count_nonzero(added_mask))

    loss_pct = (
        100.0 * lost / original_count
        if original_count else 0.0
    )

    expansion_pct = (
        100.0 * added / original_count
        if original_count else 0.0
    )

    # ------------------------------------------------------------
    # Distance transform:
    #
    # Distance of every empty cell from the nearest ORIGINAL
    # structural-evidence cell.
    # ------------------------------------------------------------

    inverse_original = (~original_mask).astype(np.uint8)

    distance_cells = cv2.distanceTransform(
        inverse_original,
        cv2.DIST_L2,
        5,
    )

    added_distances = distance_cells[added_mask]

    if len(added_distances):
        median_distance = float(np.median(added_distances))
        p95_distance = float(np.percentile(added_distances, 95))
        max_distance = float(np.max(added_distances))
    else:
        median_distance = 0.0
        p95_distance = 0.0
        max_distance = 0.0

    print(f"\n{name}")
    print("-" * 78)
    print("Candidate cells       :", candidate_count)
    print("Original retained     :", retained)
    print("Original lost         :", lost)
    print("Evidence loss         :", f"{loss_pct:.4f}%")
    print("Added cells           :", added)
    print("Expansion/original    :", f"{expansion_pct:.4f}%")
    print("Added-distance median :", f"{median_distance:.4f} cells")
    print("Added-distance 95%    :", f"{p95_distance:.4f} cells")
    print("Added-distance max    :", f"{max_distance:.4f} cells")

    return {
        "name": name,
        "candidate_cells": candidate_count,
        "retained": retained,
        "lost": lost,
        "loss_pct": loss_pct,
        "added": added,
        "expansion_pct": expansion_pct,
        "median_distance_cells": median_distance,
        "p95_distance_cells": p95_distance,
        "max_distance_cells": max_distance,
    }


# ================================================================
# NEIGHBOR-CONDITIONED EXPANSION
# ================================================================

def neighbor_conditioned_expansion(
    original_mask,
    min_neighbors,
):
    """
    Expand structural evidence only into empty cells which have
    sufficient ORIGINAL evidence in their immediate 3x3
    neighbourhood.

    Critical properties:

      1. Original evidence is always preserved.
      2. Expansion is calculated from ORIGINAL evidence only.
      3. Newly-created cells cannot recursively create more cells.
      4. Therefore expansion is bounded to one-cell neighbourhood.
    """

    binary = original_mask.astype(np.uint8)

    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0

    neighbor_count = cv2.filter2D(
        binary,
        ddepth=cv2.CV_16U,
        kernel=kernel,
        borderType=cv2.BORDER_CONSTANT,
    )

    eligible = (
        (~original_mask)
        & (neighbor_count >= min_neighbors)
    )

    result = original_mask | eligible

    return result, neighbor_count


# ================================================================
# MORPHOLOGICAL CLOSING
# ================================================================

def morphological_closing(
    original_mask,
    kernel_size,
):
    """
    Standard closing:
        dilation -> erosion

    Used only as comparison against the neighbor-conditioned
    method.

    Original evidence is OR-ed back into the result so the
    diagnostic cannot accidentally delete measured evidence.
    """

    binary = (
        original_mask.astype(np.uint8) * 255
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    closed = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
    )

    result = closed > 0

    # Never remove an original observation.
    result |= original_mask

    return result


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 82)
    print("PHASE C4C : STRUCTURE-AWARE 2D SMOOTHING")
    print("=" * 82)

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Missing {RAW_FILE}. "
            "Run analyze_evidence_grid.py first."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    evidence = np.load(RAW_FILE)

    if evidence.ndim != 2:
        raise RuntimeError(
            f"Expected 2D evidence grid, got shape {evidence.shape}"
        )

    original_mask = (
        np.isfinite(evidence)
        & (evidence > 0)
    )

    original_count = int(
        np.count_nonzero(original_mask)
    )

    print("\nINPUT")
    print("-" * 82)
    print("Evidence grid          :", evidence.shape)
    print("Original evidence cells:", original_count)
    print("Maximum support        :", float(np.nanmax(evidence)))

    save_binary_preview(
        OUTPUT_DIR / "original.png",
        original_mask,
    )

    results = []

    # ============================================================
    # A. NEIGHBOR-CONDITIONED EXPANSION
    # ============================================================

    print("\n" + "=" * 82)
    print("A : NEIGHBOR-CONDITIONED EXPANSION")
    print("=" * 82)

    for threshold in NEIGHBOR_THRESHOLDS:

        candidate, neighbor_count = (
            neighbor_conditioned_expansion(
                original_mask,
                threshold,
            )
        )

        name = f"neighbor_min_{threshold}"

        result = analyze_candidate(
            name,
            candidate,
            original_mask,
        )

        results.append(result)

        np.save(
            OUTPUT_DIR / f"{name}.npy",
            candidate,
        )

        save_binary_preview(
            OUTPUT_DIR / f"{name}.png",
            candidate,
        )

    # ============================================================
    # B. MORPHOLOGICAL CLOSING
    # ============================================================

    print("\n" + "=" * 82)
    print("B : MORPHOLOGICAL CLOSING")
    print("=" * 82)

    for kernel_size in CLOSING_KERNELS:

        candidate = morphological_closing(
            original_mask,
            kernel_size,
        )

        name = f"closing_{kernel_size}x{kernel_size}"

        result = analyze_candidate(
            name,
            candidate,
            original_mask,
        )

        results.append(result)

        np.save(
            OUTPUT_DIR / f"{name}.npy",
            candidate,
        )

        save_binary_preview(
            OUTPUT_DIR / f"{name}.png",
            candidate,
        )

    # ============================================================
    # SUMMARY
    # ============================================================

    print("\n" + "=" * 82)
    print("COMPARISON SUMMARY")
    print("=" * 82)

    print(
        f"{'Method':<26}"
        f"{'Loss %':>10}"
        f"{'Added':>10}"
        f"{'Expand %':>12}"
        f"{'P95 dist':>12}"
        f"{'Max dist':>12}"
    )

    print("-" * 82)

    for r in results:

        print(
            f"{r['name']:<26}"
            f"{r['loss_pct']:>10.3f}"
            f"{r['added']:>10d}"
            f"{r['expansion_pct']:>12.3f}"
            f"{r['p95_distance_cells']:>12.3f}"
            f"{r['max_distance_cells']:>12.3f}"
        )

    # ============================================================
    # Constraint checks
    # ============================================================

    print("\nCONSTRAINT CHECK")
    print("-" * 82)

    print(
        "Target: original evidence loss must remain <= 8%."
    )

    valid = [
        r for r in results
        if r["loss_pct"] <= 8.0
    ]

    for r in valid:
        print(
            f"PASS : {r['name']} "
            f"(loss={r['loss_pct']:.4f}%)"
        )

    print("\nIMPORTANT")
    print("-" * 82)
    print("This diagnostic does NOT select the final smoothing method.")
    print("Original evidence is preserved in every candidate.")
    print("No FREE-space inference was performed.")
    print("No final 600x600 map was generated.")

    print("\nOUTPUT DIRECTORY")
    print("-" * 82)
    print(OUTPUT_DIR.resolve())

    print("\n" + "=" * 82)
    print("PHASE C4C COMPLETE")
    print("=" * 82)


if __name__ == "__main__":
    main()