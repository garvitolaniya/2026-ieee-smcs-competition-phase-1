from pathlib import Path
import csv

import cv2
import numpy as np


# =============================================================================
# PHASE D3
# AUTHORITATIVE OCCUPANCY / NAVIGATION MODEL FINALIZATION
# =============================================================================

WORLD_DIR = Path("sim_logs/world_model")
D2_DIR = Path("sim_logs/d2_occupancy_candidates")

# ---------------------------------------------------------------------------
# LOCKED DESIGN CONTRACT
# ---------------------------------------------------------------------------

OCCUPIED_HEIGHT_WINDOW_M = 0.50

NAV_UNKNOWN = np.uint8(0)
NAV_FREE = np.uint8(1)
NAV_OCCUPIED = np.uint8(2)

OCC_PROV_NONE = np.uint8(0)
OCC_PROV_DIRECT_HEIGHT = np.uint8(1)


def load_required(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return np.load(path)


def save_mask_image(path: Path, mask: np.ndarray):
    image = (mask.astype(np.uint8) * 255)
    cv2.imwrite(str(path), image)


def main():

    print("=" * 92)
    print("PHASE D3 FINAL : AUTHORITATIVE OCCUPANCY / NAVIGATION MODEL")
    print("=" * 92)

    # =====================================================================
    # LOAD LOCKED WORLD MODEL
    # =====================================================================

    observed_mask = load_required(
        WORLD_DIR / "observed_mask.npy"
    ).astype(bool)

    n4_mask = load_required(
        WORLD_DIR / "n4_inferred_mask.npy"
    ).astype(bool)

    structural_mask = load_required(
        WORLD_DIR / "structural_mask.npy"
    ).astype(bool)

    free_mask = load_required(
        WORLD_DIR / "free_mask.npy"
    ).astype(bool)

    z_mean = load_required(
        WORLD_DIR / "z_mean.npy"
    )

    # =====================================================================
    # LOAD SELECTED / TESTED D2 CANDIDATE
    # =====================================================================

    selected_candidate = load_required(
        D2_DIR / "candidate_dz_0p50_mask.npy"
    ).astype(bool)

    selected_confidence = load_required(
        D2_DIR / "candidate_dz_0p50_confidence.npy"
    )

    selected_provenance = load_required(
        D2_DIR / "candidate_dz_0p50_provenance.npy"
    )

    direct_structural_mask = load_required(
        D2_DIR / "direct_structural_mask.npy"
    ).astype(bool)

    # =====================================================================
    # SHAPE INTEGRITY
    # =====================================================================

    shape = structural_mask.shape

    arrays_to_check = {
        "observed_mask": observed_mask,
        "n4_inferred_mask": n4_mask,
        "free_mask": free_mask,
        "z_mean": z_mean,
        "selected_candidate": selected_candidate,
        "selected_confidence": selected_confidence,
        "selected_provenance": selected_provenance,
        "direct_structural_mask": direct_structural_mask,
    }

    for name, array in arrays_to_check.items():
        if array.shape != shape:
            raise RuntimeError(
                f"Shape mismatch for {name}: "
                f"{array.shape} != {shape}"
            )

    # =====================================================================
    # VERIFY PREVIOUS WORLD-MODEL CONTRACT
    # =====================================================================

    reconstructed_structural = observed_mask | n4_mask

    if not np.array_equal(
        reconstructed_structural,
        structural_mask
    ):
        raise RuntimeError(
            "structural_mask != observed_mask OR n4_inferred_mask"
        )

    observed_n4_overlap = int(
        np.count_nonzero(observed_mask & n4_mask)
    )

    if observed_n4_overlap != 0:
        raise RuntimeError(
            f"Observed/N4 overlap detected: {observed_n4_overlap}"
        )

    # =====================================================================
    # VERIFY SELECTED D2 CANDIDATE SEMANTICS
    # =====================================================================

    # OCCUPIED is allowed ONLY from direct structural observations.
    invalid_candidate = selected_candidate & ~direct_structural_mask
    invalid_candidate_count = int(np.count_nonzero(invalid_candidate))

    if invalid_candidate_count != 0:
        raise RuntimeError(
            "Selected D2 candidate contains non-direct structural cells: "
            f"{invalid_candidate_count}"
        )

    # Candidate must also be part of the observed layer.
    candidate_not_observed = selected_candidate & ~observed_mask
    candidate_not_observed_count = int(
        np.count_nonzero(candidate_not_observed)
    )

    if candidate_not_observed_count != 0:
        raise RuntimeError(
            "Selected candidate contains cells outside observed_mask: "
            f"{candidate_not_observed_count}"
        )

    # N4 must never become authoritative OCCUPIED.
    n4_candidate_overlap = int(
        np.count_nonzero(selected_candidate & n4_mask)
    )

    if n4_candidate_overlap != 0:
        raise RuntimeError(
            "N4 cells entered authoritative OCCUPIED candidate: "
            f"{n4_candidate_overlap}"
        )

    # =====================================================================
    # AUTHORITATIVE OCCUPIED LAYER
    # =====================================================================

    occupied_mask = selected_candidate.copy()

    # FREE has already been locked as authoritative.
    #
    # We do NOT silently resolve conflicts here. A conflict would mean
    # an upstream semantic inconsistency and should stop finalization.
    free_occupied_overlap = int(
        np.count_nonzero(free_mask & occupied_mask)
    )

    if free_occupied_overlap != 0:
        raise RuntimeError(
            "Authoritative FREE/OCCUPIED conflict detected: "
            f"{free_occupied_overlap} cells"
        )

    # =====================================================================
    # OCCUPANCY PROVENANCE
    # =====================================================================

    occupancy_provenance = np.full(
        shape,
        OCC_PROV_NONE,
        dtype=np.uint8
    )

    occupancy_provenance[occupied_mask] = OCC_PROV_DIRECT_HEIGHT

    # Preserve the selected D2 confidence as occupancy confidence.
    occupancy_confidence = np.zeros(
        shape,
        dtype=np.float32
    )

    occupancy_confidence[occupied_mask] = (
        selected_confidence[occupied_mask].astype(np.float32)
    )

    # =====================================================================
    # NAVIGATION STATE
    #
    # 0 = UNKNOWN
    # 1 = FREE
    # 2 = OCCUPIED
    #
    # N4 does NOT directly modify this state.
    # =====================================================================

    navigation_state = np.full(
        shape,
        NAV_UNKNOWN,
        dtype=np.uint8
    )

    navigation_state[free_mask] = NAV_FREE
    navigation_state[occupied_mask] = NAV_OCCUPIED

    # =====================================================================
    # FINAL COUNTS
    # =====================================================================

    total_cells = int(np.prod(shape))

    observed_cells = int(np.count_nonzero(observed_mask))
    n4_cells = int(np.count_nonzero(n4_mask))
    structural_cells = int(np.count_nonzero(structural_mask))

    free_cells = int(np.count_nonzero(free_mask))
    occupied_cells = int(np.count_nonzero(occupied_mask))

    known_navigation = free_cells + occupied_cells
    unknown_cells = total_cells - known_navigation

    n4_as_free = int(np.count_nonzero(n4_mask & free_mask))
    n4_as_occupied = int(np.count_nonzero(n4_mask & occupied_mask))

    nav_free_count = int(
        np.count_nonzero(navigation_state == NAV_FREE)
    )

    nav_occupied_count = int(
        np.count_nonzero(navigation_state == NAV_OCCUPIED)
    )

    nav_unknown_count = int(
        np.count_nonzero(navigation_state == NAV_UNKNOWN)
    )

    # =====================================================================
    # FINAL INTEGRITY CHECKS
    # =====================================================================

    if nav_free_count != free_cells:
        raise RuntimeError("Navigation FREE count mismatch.")

    if nav_occupied_count != occupied_cells:
        raise RuntimeError("Navigation OCCUPIED count mismatch.")

    if nav_unknown_count != unknown_cells:
        raise RuntimeError("Navigation UNKNOWN count mismatch.")

    if (
        nav_free_count
        + nav_occupied_count
        + nav_unknown_count
        != total_cells
    ):
        raise RuntimeError(
            "Navigation-state partition does not cover the complete grid."
        )

    # N4 may geometrically coincide with FREE because structural evidence is
    # not equivalent to obstacle evidence.
    #
    # But N4 must NEVER be promoted to OCCUPIED by this finalizer.
    if n4_as_occupied != 0:
        raise RuntimeError(
            f"N4 incorrectly promoted to OCCUPIED: {n4_as_occupied}"
        )

    # =====================================================================
    # SAVE AUTHORITATIVE ARRAYS
    # =====================================================================

    np.save(
        WORLD_DIR / "occupied_mask.npy",
        occupied_mask
    )

    np.save(
        WORLD_DIR / "occupancy_confidence.npy",
        occupancy_confidence
    )

    np.save(
        WORLD_DIR / "occupancy_provenance.npy",
        occupancy_provenance
    )

    np.save(
        WORLD_DIR / "navigation_state.npy",
        navigation_state
    )

    # =====================================================================
    # SAVE DIAGNOSTIC IMAGES
    # =====================================================================

    save_mask_image(
        WORLD_DIR / "occupied_mask.png",
        occupied_mask
    )

    # Navigation image:
    #
    # UNKNOWN  -> 127
    # FREE     -> 255
    # OCCUPIED -> 0
    #
    # This is diagnostic visualization only.
    nav_image = np.full(
        shape,
        127,
        dtype=np.uint8
    )

    nav_image[navigation_state == NAV_FREE] = 255
    nav_image[navigation_state == NAV_OCCUPIED] = 0

    cv2.imwrite(
        str(WORLD_DIR / "navigation_state.png"),
        nav_image
    )

    # =====================================================================
    # SAVE AUTHORITATIVE DESIGN CONTRACT
    # =====================================================================

    contract_path = WORLD_DIR / "occupancy_model_description.csv"

    rows = [
        ("phase", "D3_FINAL"),
        ("occupancy_status", "AUTHORITATIVE"),
        ("occupied_source", "DIRECT_OBSERVATION_ONLY"),
        ("height_rule", "ABS_DELTA_Z_LE_0.50_M"),
        ("height_window_m", OCCUPIED_HEIGHT_WINDOW_M),
        ("n4_role", "STRUCTURAL_ONLY"),
        ("n4_to_occupied", "DISABLED"),
        ("n4_to_free", "DISABLED_BY_D3"),
        ("free_model", "OPTION_C_TRAJECTORY_CORRIDOR"),
        ("free_corridor_radius_m", 0.25),
        ("navigation_unknown_value", int(NAV_UNKNOWN)),
        ("navigation_free_value", int(NAV_FREE)),
        ("navigation_occupied_value", int(NAV_OCCUPIED)),
        ("occupied_provenance_none", int(OCC_PROV_NONE)),
        (
            "occupied_provenance_direct_height",
            int(OCC_PROV_DIRECT_HEIGHT)
        ),
    ]

    with open(contract_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        writer.writerows(rows)

    # =====================================================================
    # REPORT
    # =====================================================================

    print("\nLOCKED CONFIGURATION")
    print("-" * 92)
    print(
        f"Metric grid              : {shape}"
    )
    print(
        f"OCCUPIED source          : DIRECT observations only"
    )
    print(
        f"Height rule              : |dZ| <= "
        f"{OCCUPIED_HEIGHT_WINDOW_M:.2f} m"
    )
    print(
        f"N4 role                  : STRUCTURAL ONLY"
    )
    print(
        f"FREE model               : Option C / 0.25 m corridor"
    )

    print("\nAUTHORITATIVE OCCUPANCY")
    print("-" * 92)
    print(
        f"Direct observed cells    : {observed_cells}"
    )
    print(
        f"Direct structural cells  : "
        f"{int(np.count_nonzero(direct_structural_mask))}"
    )
    print(
        f"Authoritative OCCUPIED   : {occupied_cells}"
    )
    print(
        f"Observed retained        : "
        f"{100.0 * occupied_cells / observed_cells:.3f}%"
    )
    print(
        f"Whole-map OCCUPIED       : "
        f"{100.0 * occupied_cells / total_cells:.3f}%"
    )

    if occupied_cells > 0:
        occ_conf = occupancy_confidence[occupied_mask]

        print(
            f"Median OCC confidence    : "
            f"{float(np.median(occ_conf))}"
        )
        print(
            f"95% OCC confidence       : "
            f"{float(np.percentile(occ_conf, 95))}"
        )

    print("\nN4 SEMANTIC ISOLATION")
    print("-" * 92)
    print(
        f"N4 structural cells      : {n4_cells}"
    )
    print(
        f"N4 -> OCCUPIED           : {n4_as_occupied}"
    )
    print(
        f"N4 geometrically in FREE : {n4_as_free}"
    )
    print(
        "N4 navigation authority : NONE"
    )

    print("\nNAVIGATION STATE")
    print("-" * 92)
    print(
        f"FREE cells               : {nav_free_count}"
    )
    print(
        f"OCCUPIED cells           : {nav_occupied_count}"
    )
    print(
        f"UNKNOWN cells            : {nav_unknown_count}"
    )
    print(
        f"Known navigation cells   : {known_navigation}"
    )
    print(
        f"Known navigation fraction: "
        f"{100.0 * known_navigation / total_cells:.3f}%"
    )

    print("\nSTRUCTURAL AUXILIARY LAYER")
    print("-" * 92)
    print(
        f"Observed structural      : {observed_cells}"
    )
    print(
        f"N4 inferred structural   : {n4_cells}"
    )
    print(
        f"Total structural         : {structural_cells}"
    )
    print(
        "Structural != OCCUPIED   : ENFORCED"
    )

    print("\nINTEGRITY CHECKS")
    print("-" * 92)
    print(
        f"Observed/N4 overlap      : {observed_n4_overlap}"
    )
    print(
        f"D2 non-direct candidates : {invalid_candidate_count}"
    )
    print(
        f"D2 candidates outside obs: {candidate_not_observed_count}"
    )
    print(
        f"N4/OCCUPIED overlap      : {n4_as_occupied}"
    )
    print(
        f"FREE/OCCUPIED overlap    : {free_occupied_overlap}"
    )
    print(
        "Navigation partition    : PASS"
    )
    print(
        "All D3 integrity checks : PASS"
    )

    print("\nOUTPUT")
    print("-" * 92)
    print(
        f"{WORLD_DIR.resolve()}"
    )
    print()
    print("New authoritative artifacts:")
    print("  occupied_mask.npy")
    print("  occupancy_confidence.npy")
    print("  occupancy_provenance.npy")
    print("  navigation_state.npy")
    print("  occupancy_model_description.csv")
    print()
    print("Diagnostics:")
    print("  occupied_mask.png")
    print("  navigation_state.png")

    print("\nFINAL SEMANTICS")
    print("-" * 92)
    print("UNKNOWN  = no authoritative navigation classification")
    print("FREE     = confirmed Option-C trajectory evidence")
    print("OCCUPIED = direct observed structure satisfying |dZ| <= 0.50 m")
    print("N4       = auxiliary structural information only")

    print("\nIMPORTANT")
    print("-" * 92)
    print("N4 was NOT converted into OCCUPIED.")
    print("N4 was NOT converted into FREE by D3.")
    print("N4 was NOT assigned fabricated height.")
    print("No UNKNOWN space was globally classified.")
    print("The locked FREE-space model was not modified.")
    print("The selected D2 0.50 m candidate was reused, not regenerated.")
    print("No final 600x600 competition map was generated.")

    print("\n" + "=" * 92)
    print("PHASE D3 AUTHORITATIVE OCCUPANCY FINALIZATION COMPLETE")
    print("=" * 92)


if __name__ == "__main__":
    main()