from pathlib import Path
import csv
import numpy as np


WORLD = Path("sim_logs/world_model")

TARGET_W = 600
TARGET_H = 600


def load_required(name):
    path = WORLD / name
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path)


def read_metadata():
    """
    Read metric-grid metadata if available.
    Falls back only to the already-established C4 geometry.
    """
    candidates = [
        WORLD / "metric_grid_metadata.csv",
        Path("sim_logs/c4_diagnostics/metric_grid_metadata.csv"),
    ]

    values = {}

    for path in candidates:
        if not path.exists():
            continue

        with open(path, newline="") as f:
            rows = list(csv.reader(f))

        for row in rows:
            if len(row) < 2:
                continue

            key = row[0].strip().lower()
            value = row[1].strip()

            try:
                values[key] = float(value)
            except ValueError:
                pass

        if values:
            break

    def find(keys, fallback):
        for key in keys:
            if key in values:
                return values[key], False
        return fallback, True

    resolution, res_fallback = find(
        ["resolution", "resolution_m", "metric_resolution"],
        0.25
    )

    x_min, x_fallback = find(
        ["x_min", "xmin", "x minimum", "x_minimum"],
        -43.660635
    )

    y_min, y_fallback = find(
        ["y_min", "ymin", "y minimum", "y_minimum"],
        -18.158509
    )

    return (
        resolution,
        x_min,
        y_min,
        res_fallback,
        x_fallback,
        y_fallback,
    )


def bbox(mask):
    ys, xs = np.nonzero(mask)

    if len(xs) == 0:
        return None

    return {
        "col_min": int(xs.min()),
        "col_max": int(xs.max()),
        "row_min": int(ys.min()),
        "row_max": int(ys.max()),
        "width_cells": int(xs.max() - xs.min() + 1),
        "height_cells": int(ys.max() - ys.min() + 1),
    }


def print_bbox(name, box, resolution, x_min, y_min):
    print(f"\n{name}")
    print("-" * 88)

    if box is None:
        print("No cells.")
        return

    x0 = x_min + box["col_min"] * resolution
    x1 = x_min + (box["col_max"] + 1) * resolution

    y0 = y_min + box["row_min"] * resolution
    y1 = y_min + (box["row_max"] + 1) * resolution

    print(
        f"Grid bbox          : "
        f"cols {box['col_min']} -> {box['col_max']}, "
        f"rows {box['row_min']} -> {box['row_max']}"
    )

    print(
        f"Cell dimensions    : "
        f"{box['width_cells']} x {box['height_cells']}"
    )

    print(
        f"Metric dimensions  : "
        f"{box['width_cells'] * resolution:.3f} x "
        f"{box['height_cells'] * resolution:.3f} m"
    )

    print(
        f"Metric X bounds    : {x0:.3f} -> {x1:.3f}"
    )

    print(
        f"Metric Y bounds    : {y0:.3f} -> {y1:.3f}"
    )


def main():

    print("=" * 88)
    print("PHASE E1 : METRIC WORLD -> 600x600 GEOMETRY DIAGNOSTIC")
    print("=" * 88)

    navigation = load_required("navigation_state.npy")
    structural = load_required("structural_mask.npy").astype(bool)
    observed = load_required("observed_mask.npy").astype(bool)
    n4 = load_required("n4_inferred_mask.npy").astype(bool)
    free = load_required("free_mask.npy").astype(bool)
    occupied = load_required("occupied_mask.npy").astype(bool)

    (
        resolution,
        x_min,
        y_min,
        res_fallback,
        x_fallback,
        y_fallback,
    ) = read_metadata()

    H, W = navigation.shape

    total_cells = H * W

    x_span = W * resolution
    y_span = H * resolution

    x_max = x_min + x_span
    y_max = y_min + y_span

    # ---------------------------------------------------------------------
    # BASIC INTEGRITY
    # ---------------------------------------------------------------------

    expected_shape = navigation.shape

    for name, arr in [
        ("structural", structural),
        ("observed", observed),
        ("n4", n4),
        ("free", free),
        ("occupied", occupied),
    ]:
        if arr.shape != expected_shape:
            raise RuntimeError(
                f"{name} shape {arr.shape} != {expected_shape}"
            )

    free_occ_overlap = int(np.count_nonzero(free & occupied))

    if free_occ_overlap != 0:
        raise RuntimeError(
            f"FREE/OCCUPIED overlap detected: {free_occ_overlap}"
        )

    known = free | occupied

    # ---------------------------------------------------------------------
    # WORLD GEOMETRY
    # ---------------------------------------------------------------------

    print("\nAUTHORITATIVE METRIC WORLD")
    print("-" * 88)

    print(f"Grid                : {W} x {H} cells")
    print(f"Resolution          : {resolution:.6f} m/cell")
    print(f"Metric width        : {x_span:.6f} m")
    print(f"Metric height       : {y_span:.6f} m")
    print(f"Aspect ratio W/H    : {x_span / y_span:.6f}")

    print(f"X                   : {x_min:.6f} -> {x_max:.6f}")
    print(f"Y                   : {y_min:.6f} -> {y_max:.6f}")

    print("\nMETADATA STATUS")
    print("-" * 88)

    print(f"Resolution fallback : {res_fallback}")
    print(f"X minimum fallback  : {x_fallback}")
    print(f"Y minimum fallback  : {y_fallback}")

    # ---------------------------------------------------------------------
    # CURRENT EVIDENCE DISTRIBUTION
    # ---------------------------------------------------------------------

    print("\nEVIDENCE COUNTS")
    print("-" * 88)

    print(f"Total cells         : {total_cells}")
    print(f"Observed structure  : {np.count_nonzero(observed)}")
    print(f"N4 structure        : {np.count_nonzero(n4)}")
    print(f"Structural total    : {np.count_nonzero(structural)}")
    print(f"FREE                : {np.count_nonzero(free)}")
    print(f"OCCUPIED            : {np.count_nonzero(occupied)}")
    print(f"Known navigation    : {np.count_nonzero(known)}")

    # ---------------------------------------------------------------------
    # BOUNDING BOXES
    # ---------------------------------------------------------------------

    print_bbox(
        "KNOWN NAVIGATION BOUNDING BOX",
        bbox(known),
        resolution,
        x_min,
        y_min,
    )

    print_bbox(
        "OCCUPIED BOUNDING BOX",
        bbox(occupied),
        resolution,
        x_min,
        y_min,
    )

    print_bbox(
        "FREE BOUNDING BOX",
        bbox(free),
        resolution,
        x_min,
        y_min,
    )

    print_bbox(
        "STRUCTURAL BOUNDING BOX",
        bbox(structural),
        resolution,
        x_min,
        y_min,
    )

    # ---------------------------------------------------------------------
    # OPTION A
    # FIT COMPLETE METRIC WORLD INTO 600x600 WHILE PRESERVING ASPECT RATIO
    # ---------------------------------------------------------------------

    uniform_scale = min(
        TARGET_W / W,
        TARGET_H / H,
    )

    fit_w = W * uniform_scale
    fit_h = H * uniform_scale

    pad_x = TARGET_W - fit_w
    pad_y = TARGET_H - fit_h

    effective_resolution = resolution / uniform_scale

    print("\n" + "=" * 88)
    print("OPTION A : FULL WORLD / ASPECT-RATIO-PRESERVING FIT")
    print("=" * 88)

    print(f"Uniform pixel scale : {uniform_scale:.6f} px/source-cell")
    print(f"Rendered dimensions : {fit_w:.3f} x {fit_h:.3f} px")
    print(f"Remaining X pixels  : {pad_x:.3f}")
    print(f"Remaining Y pixels  : {pad_y:.3f}")
    print(f"Effective metric res: {effective_resolution:.6f} m/pixel")
    print("Geometric distortion: NONE")

    # ---------------------------------------------------------------------
    # OPTION B
    # FORCE THE COMPLETE WORLD TO 600x600
    # ---------------------------------------------------------------------

    scale_x = TARGET_W / W
    scale_y = TARGET_H / H

    res_x = resolution / scale_x
    res_y = resolution / scale_y

    anisotropy = max(res_x, res_y) / min(res_x, res_y)

    print("\n" + "=" * 88)
    print("OPTION B : FULL WORLD / FORCED 600x600")
    print("=" * 88)

    print(f"X scale             : {scale_x:.6f} px/source-cell")
    print(f"Y scale             : {scale_y:.6f} px/source-cell")
    print(f"Metric X res        : {res_x:.6f} m/pixel")
    print(f"Metric Y res        : {res_y:.6f} m/pixel")
    print(f"Anisotropy ratio    : {anisotropy:.6f}")
    print("Geometric distortion: YES")

    # ---------------------------------------------------------------------
    # OPTION C
    # PRESERVE CURRENT 0.25m RESOLUTION
    # ---------------------------------------------------------------------

    print("\n" + "=" * 88)
    print("OPTION C : PRESERVE CURRENT METRIC RESOLUTION")
    print("=" * 88)

    print(f"Required canvas     : {W} x {H} pixels")
    print(f"Required resolution : {resolution:.6f} m/pixel")

    fits_600 = W <= TARGET_W and H <= TARGET_H

    print(f"Fits inside 600x600 : {fits_600}")

    if not fits_600:
        print(
            f"Width excess        : {max(0, W - TARGET_W)} pixels"
        )
        print(
            f"Height excess       : {max(0, H - TARGET_H)} pixels"
        )

    # ---------------------------------------------------------------------
    # OPTION D
    # KNOWN-EVIDENCE ROI ONLY
    # ---------------------------------------------------------------------

    known_box = bbox(known)

    print("\n" + "=" * 88)
    print("OPTION D : KNOWN-NAVIGATION ROI")
    print("=" * 88)

    if known_box is None:
        print("No known navigation evidence.")

    else:
        roi_w = known_box["width_cells"]
        roi_h = known_box["height_cells"]

        roi_scale = min(
            TARGET_W / roi_w,
            TARGET_H / roi_h,
        )

        roi_render_w = roi_w * roi_scale
        roi_render_h = roi_h * roi_scale

        roi_res = resolution / roi_scale

        print(f"ROI source size     : {roi_w} x {roi_h} cells")
        print(
            f"ROI metric size     : "
            f"{roi_w * resolution:.3f} x "
            f"{roi_h * resolution:.3f} m"
        )
        print(f"Uniform pixel scale : {roi_scale:.6f}")
        print(
            f"Rendered dimensions : "
            f"{roi_render_w:.3f} x {roi_render_h:.3f} px"
        )
        print(f"Effective metric res: {roi_res:.6f} m/pixel")
        print("Geometric distortion: NONE")
        print("World context loss  : YES — outside ROI omitted")

    # ---------------------------------------------------------------------
    # REFERENCE: METRIC COVERAGE OF A 600x600 CANVAS
    # ---------------------------------------------------------------------

    print("\n" + "=" * 88)
    print("REFERENCE : 600x600 CANVAS AT CANDIDATE METRIC RESOLUTIONS")
    print("=" * 88)

    for r in [
        0.10,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
    ]:
        coverage = TARGET_W * r

        print(
            f"{r:>5.2f} m/px -> "
            f"{coverage:>7.2f} m x {coverage:>7.2f} m"
        )

    # ---------------------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------------------

    print("\n" + "=" * 88)
    print("INTERPRETATION")
    print("=" * 88)

    print("""
This diagnostic deliberately does NOT generate a competition PNG.

A = complete metric world, uniform scaling, no geometric distortion.
B = complete metric world, but X/Y are scaled independently.
C = retain the existing 0.25 m/cell metric discretization.
D = crop to current known navigation evidence before uniform scaling.

No option is selected here.

Competition-specific constraints such as:
  - required wall thickness,
  - exact PNG semantics,
  - required colors,
  - unknown/free/occupied encoding,
  - map orientation,
  - mandatory borders,
  - pixel-space obstacle rules

have NOT yet been applied.

Those constraints must be evaluated separately before the final
600x600 representation is locked.
""")

    print("=" * 88)
    print("PHASE E1 GEOMETRY DIAGNOSTIC COMPLETE")
    print("=" * 88)


if __name__ == "__main__":
    main()