import cv2
import numpy as np

occ = np.load("sim_logs/world_model/occupied_mask.npy").astype(bool)

n, labels, stats, _ = cv2.connectedComponentsWithStats(
    occ.astype(np.uint8), 8
)

# ------------------------------------------------------------
# Strong wall seeds: components larger than 3 cells
# ------------------------------------------------------------

strong = np.zeros_like(occ, dtype=np.uint8)

for i in range(1, n):

    x, y, w, h, area = stats[i]

    if area <= 3:
        continue

    pts = np.column_stack(np.where(labels == i))

    elong = max(w, h) / max(1, min(w, h))

    if len(pts) >= 2:
        cov = np.cov(pts.T)
        eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
        linearity = eig[0] / max(eig[1], 1e-12)
    else:
        linearity = 0.0

    if area >= 8 or elong >= 2.0 or linearity >= 5.0:
        strong[labels == i] = 1


# ------------------------------------------------------------
# 2–3 cell components
# ------------------------------------------------------------

small = np.zeros_like(occ, dtype=bool)

small_components = []

for i in range(1, n):

    area = stats[i, cv2.CC_STAT_AREA]

    if area in (2, 3):

        mask = labels == i

        small |= mask

        small_components.append(i)


total_cells = int(small.sum())
total_components = len(small_components)

print("=" * 80)
print("2-3 CELL WALL SUPPORT DIAGNOSTIC")
print("=" * 80)

print("Total OCC cells          :", int(occ.sum()))
print("2-3 cell components      :", total_components)
print("Cells in these components:", total_cells)

print(
    "Share of total OCC       :",
    f"{100 * total_cells / occ.sum():.3f}%"
)

print("Strong wall seed cells   :", int(strong.sum()))
print()


for radius in [1, 2, 3, 4, 5]:

    k = 2 * radius + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (k, k)
    )

    neighbourhood = cv2.dilate(strong, kernel) > 0

    supported_cells = small & neighbourhood

    # Component qualifies if ANY cell in component
    # reaches the strong-wall neighbourhood.

    supported_components = 0
    supported_component_cells = 0

    for i in small_components:

        mask = labels == i

        if np.any(mask & neighbourhood):

            supported_components += 1
            supported_component_cells += int(mask.sum())


    unsupported_components = (
        total_components - supported_components
    )

    unsupported_cells = (
        total_cells - supported_component_cells
    )

    print(
        f"Radius {radius:>2} cells "
        f"({radius*0.25:>4.2f} m)"
    )

    print(
        f"  supported components   : "
        f"{supported_components}/{total_components}"
    )

    print(
        f"  retained cells         : "
        f"{supported_component_cells}/{total_cells}"
    )

    print(
        f"  unsupported components : "
        f"{unsupported_components}"
    )

    print(
        f"  unsupported cells      : "
        f"{unsupported_cells}"
    )

    print(
        f"  unsupported / total OCC: "
        f"{100 * unsupported_cells / occ.sum():.3f}%"
    )

    print()


print("NO FILTERING HAS BEEN APPLIED.")
print("=" * 80)