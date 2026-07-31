import numpy as np
import pandas as pd
import cv2
from pathlib import Path


# ================================================================
# CONFIGURATION
# ================================================================

TRAJECTORY_FILE = Path("sim_logs/vio_trajectory.csv")
WORLD_POINTS_FILE = Path("sim_logs/vio_world_points.csv")

GRID_RESOLUTION_M = 0.25
MAPPING_EVIDENCE_RADIUS_M = 30.0

OUTPUT_DIR = Path("sim_logs/c4_diagnostics")


# ================================================================
# HELPERS
# ================================================================

def nearest_trajectory_distance(points, trajectory, chunk_size=500):
    nearest = np.empty(len(points), dtype=np.float64)

    for start in range(0, len(points), chunk_size):
        end = min(start + chunk_size, len(points))

        P = points[start:end]

        d2 = np.sum(
            (P[:, None, :] - trajectory[None, :, :]) ** 2,
            axis=2,
        )

        nearest[start:end] = np.sqrt(np.min(d2, axis=1))

    return nearest


def normalize_image(array):
    arr = np.asarray(array, dtype=np.float64)

    if np.max(arr) <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    # Log compression prevents very strong cells from hiding weak evidence.
    arr = np.log1p(arr)

    arr = arr / np.max(arr)

    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def evidence_statistics(name, field, original_mask):
    eps = 1e-12

    support_mask = field > eps

    original_cells = int(np.count_nonzero(original_mask))
    supported_cells = int(np.count_nonzero(support_mask))

    retained_original = int(
        np.count_nonzero(support_mask & original_mask)
    )

    lost_original = original_cells - retained_original

    expansion_cells = int(
        np.count_nonzero(support_mask & ~original_mask)
    )

    if original_cells:
        loss_percent = 100.0 * lost_original / original_cells
        expansion_percent = 100.0 * expansion_cells / original_cells
    else:
        loss_percent = 0.0
        expansion_percent = 0.0

    print(f"\n{name}")
    print("-" * 72)
    print("Supported cells       :", supported_cells)
    print("Original retained     :", retained_original)
    print("Original lost         :", lost_original)
    print("Evidence loss         :", f"{loss_percent:.4f}%")
    print("Expansion cells       :", expansion_cells)
    print("Expansion/original    :", f"{expansion_percent:.4f}%")

    return {
        "name": name,
        "supported_cells": supported_cells,
        "retained_original": retained_original,
        "lost_original": lost_original,
        "loss_percent": loss_percent,
        "expansion_cells": expansion_cells,
        "expansion_percent": expansion_percent,
    }


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 82)
    print("PHASE C4B : 2D STRUCTURAL EVIDENCE / SMOOTHING DIAGNOSTIC")
    print("=" * 82)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Load source data
    # ------------------------------------------------------------

    traj_df = pd.read_csv(TRAJECTORY_FILE)
    pts_df = pd.read_csv(WORLD_POINTS_FILE)

    trajectory = traj_df[["x", "y", "z"]].to_numpy(
        dtype=np.float64
    )

    world_points = pts_df[["x", "y", "z"]].to_numpy(
        dtype=np.float64
    )

    finite_points = np.isfinite(world_points).all(axis=1)
    world_points = world_points[finite_points]

    print("\nINPUT")
    print("-" * 82)
    print("Trajectory poses       :", len(trajectory))
    print("Finite world landmarks :", len(world_points))
    print("Evidence radius        :", MAPPING_EVIDENCE_RADIUS_M, "m")
    print("Metric resolution      :", GRID_RESOLUTION_M, "m/cell")

    # ------------------------------------------------------------
    # 30 m evidence gate
    # ------------------------------------------------------------

    nearest = nearest_trajectory_distance(
        world_points,
        trajectory,
    )

    accepted_mask = (
        np.isfinite(nearest)
        & (nearest <= MAPPING_EVIDENCE_RADIUS_M)
    )

    accepted = world_points[accepted_mask]

    print("\n30 M MAPPING EVIDENCE GATE")
    print("-" * 82)
    print("Input landmarks        :", len(world_points))
    print("Accepted landmarks     :", len(accepted))
    print("Rejected landmarks     :", len(world_points) - len(accepted))
    print(
        "Retention             :",
        f"{100.0 * len(accepted) / len(world_points):.4f}%"
    )

    # ------------------------------------------------------------
    # XY projection
    #
    # Z is NOT used as a map coordinate.
    # Original 3D source data remains untouched.
    # ------------------------------------------------------------

    X = accepted[:, 0]
    Y = accepted[:, 1]
    Z = accepted[:, 2]

    xmin = float(np.min(X))
    xmax = float(np.max(X))

    ymin = float(np.min(Y))
    ymax = float(np.max(Y))

    nx = int(np.floor((xmax - xmin) / GRID_RESOLUTION_M)) + 1
    ny = int(np.floor((ymax - ymin) / GRID_RESOLUTION_M)) + 1

    print("\n2D METRIC WORLD")
    print("-" * 82)
    print(f"X bounds               : {xmin:.6f} -> {xmax:.6f}")
    print(f"Y bounds               : {ymin:.6f} -> {ymax:.6f}")
    print(f"X span                 : {xmax-xmin:.6f} m")
    print(f"Y span                 : {ymax-ymin:.6f} m")
    print(f"Grid                    : {nx} x {ny}")
    print(f"Total cells             : {nx * ny}")

    # ------------------------------------------------------------
    # Rasterize evidence
    # ------------------------------------------------------------

    ix = np.floor(
        (X - xmin) / GRID_RESOLUTION_M
    ).astype(np.int64)

    iy = np.floor(
        (Y - ymin) / GRID_RESOLUTION_M
    ).astype(np.int64)

    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)

    evidence = np.zeros(
        (ny, nx),
        dtype=np.float32,
    )

    # Preserve every accepted landmark.
    np.add.at(
        evidence,
        (iy, ix),
        1.0,
    )

    original_mask = evidence > 0

    original_cells = int(
        np.count_nonzero(original_mask)
    )

    print("\nRAW 2D EVIDENCE")
    print("-" * 82)
    print("Projected landmarks     :", len(accepted))
    print("Non-empty cells         :", original_cells)
    print(
        "Grid coverage          :",
        f"{100.0 * original_cells / evidence.size:.6f}%"
    )
    print("Maximum cell support    :", float(np.max(evidence)))

    # ------------------------------------------------------------
    # Preserve Z statistics as metadata.
    #
    # These are NOT used to generate the 2D map at this stage.
    # ------------------------------------------------------------

    z_sum = np.zeros((ny, nx), dtype=np.float64)
    z_count = np.zeros((ny, nx), dtype=np.int32)

    np.add.at(z_sum, (iy, ix), Z)
    np.add.at(z_count, (iy, ix), 1)

    z_mean = np.full(
        (ny, nx),
        np.nan,
        dtype=np.float32,
    )

    valid_z = z_count > 0

    z_mean[valid_z] = (
        z_sum[valid_z] / z_count[valid_z]
    ).astype(np.float32)

    # ------------------------------------------------------------
    # Smoothing candidates
    #
    # Important:
    # These DO NOT delete original evidence.
    # ------------------------------------------------------------

    candidates = {}

    candidates["raw"] = evidence.copy()

    candidates["gaussian_3x3"] = cv2.GaussianBlur(
        evidence,
        (3, 3),
        0,
    )

    candidates["gaussian_5x5"] = cv2.GaussianBlur(
        evidence,
        (5, 5),
        0,
    )

    candidates["gaussian_7x7"] = cv2.GaussianBlur(
        evidence,
        (7, 7),
        0,
    )

    # ------------------------------------------------------------
    # Critical preservation step:
    #
    # Smoothed representation must never become weaker than the
    # original evidence at an observed cell.
    # ------------------------------------------------------------

    for name in list(candidates.keys()):
        if name == "raw":
            continue

        candidates[name] = np.maximum(
            candidates[name],
            evidence,
        )

    # ------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------

    print("\nSMOOTHING COMPARISON")
    print("=" * 82)

    stats = []

    for name, field in candidates.items():
        result = evidence_statistics(
            name,
            field,
            original_mask,
        )

        stats.append(result)

        image = normalize_image(field)

        # Image coordinate convention:
        # world +Y is displayed upward.
        image = np.flipud(image)

        cv2.imwrite(
            str(OUTPUT_DIR / f"{name}.png"),
            image,
        )

        np.save(
            OUTPUT_DIR / f"{name}.npy",
            field,
        )

    # ------------------------------------------------------------
    # Save metric metadata
    # ------------------------------------------------------------

    metadata = pd.DataFrame(
        [{
            "resolution_m_per_cell": GRID_RESOLUTION_M,
            "xmin": xmin,
            "xmax": xmax,
            "ymin": ymin,
            "ymax": ymax,
            "grid_width": nx,
            "grid_height": ny,
            "accepted_landmarks": len(accepted),
            "raw_evidence_cells": original_cells,
        }]
    )

    metadata.to_csv(
        OUTPUT_DIR / "metric_grid_metadata.csv",
        index=False,
    )

    np.save(
        OUTPUT_DIR / "z_mean.npy",
        z_mean,
    )

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    print("\nOUTPUT DIRECTORY")
    print("-" * 82)
    print(OUTPUT_DIR.resolve())

    print("\nGenerated:")
    print("  raw.png")
    print("  gaussian_3x3.png")
    print("  gaussian_5x5.png")
    print("  gaussian_7x7.png")
    print("  corresponding .npy evidence fields")
    print("  z_mean.npy")
    print("  metric_grid_metadata.csv")

    print("\nIMPORTANT")
    print("-" * 82)
    print("No VIO data was modified.")
    print("No landmarks were removed after the 30 m evidence gate.")
    print("Z was preserved as metadata.")
    print("The mapping representation is 2D XY.")
    print("No FREE space has been inferred.")
    print("No hard OCCUPIED threshold has been applied.")
    print("No final 600x600 competition map has been generated.")

    print("\n" + "=" * 82)
    print("PHASE C4B DIAGNOSTIC COMPLETE")
    print("=" * 82)


if __name__ == "__main__":
    main()