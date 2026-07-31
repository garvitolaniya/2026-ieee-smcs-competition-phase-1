import cv2
import numpy as np

occ = np.load("sim_logs/world_model/occupied_mask.npy").astype(bool)

n, labels, stats, _ = cv2.connectedComponentsWithStats(
    occ.astype(np.uint8), 8
)

# Strong non-singleton wall candidates.
strong = np.zeros_like(occ, dtype=np.uint8)

for i in range(1, n):
    x, y, w, h, area = stats[i]

    if area <= 1:
        continue

    pts = np.column_stack(np.where(labels == i))

    elong = max(w, h) / max(1, min(w, h))

    if len(pts) >= 2:
        cov = np.cov(pts.T)
        eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
        linearity = eig[0] / max(eig[1], 1e-12)
    else:
        linearity = 0

    # deliberately inclusive wall seed
    if area >= 8 or elong >= 2.0 or linearity >= 5.0:
        strong[labels == i] = 1


# Test support radii separately.
single_mask = np.zeros_like(occ, dtype=bool)

for i in range(1, n):
    if stats[i, cv2.CC_STAT_AREA] == 1:
        single_mask[labels == i] = True

print("=" * 80)
print("SINGLE-CELL WALL SUPPORT DIAGNOSTIC")
print("=" * 80)

total_single = int(single_mask.sum())

print("Total occupied cells       :", int(occ.sum()))
print("Single-cell evidence       :", total_single)
print("Single-cell OCC percentage :",
      f"{100 * total_single / occ.sum():.3f}%")
print("Strong wall seed cells     :", int(strong.sum()))
print()

for radius in [1, 2, 3, 4, 5]:
    k = 2 * radius + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (k, k)
    )

    neighbourhood = cv2.dilate(strong, kernel) > 0

    supported = single_mask & neighbourhood

    count = int(supported.sum())
    pct_single = 100 * count / max(total_single, 1)
    pct_occ = 100 * count / max(int(occ.sum()), 1)

    print(
        f"Radius {radius:>2} cells "
        f"({radius*0.25:>4.2f} m): "
        f"{count:>4}/{total_single} supported "
        f"= {pct_single:>6.2f}% of singles "
        f"= {pct_occ:>6.2f}% of OCC"
    )

print()
print("NO CELLS WERE REMOVED OR PROMOTED.")
print("=" * 80)