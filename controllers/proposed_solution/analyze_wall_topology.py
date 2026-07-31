import cv2
import numpy as np
from pathlib import Path

P = Path("sim_logs/world_model/occupied_mask.npy")

occ = np.load(P).astype(bool)

print("=" * 80)
print("E3 WALL / TOPOLOGY DIAGNOSTIC")
print("=" * 80)

print("Grid                 :", occ.shape)
print("Occupied evidence    :", int(occ.sum()))

n, labels, stats, centroids = cv2.connectedComponentsWithStats(
    occ.astype(np.uint8), 8
)

rows = []

for i in range(1, n):
    x, y, w, h, area = stats[i]

    elongation = max(w, h) / max(1, min(w, h))
    density = area / (w * h)

    pts = np.column_stack(np.where(labels == i))

    if len(pts) >= 2:
        cov = np.cov(pts.T)
        eig = np.linalg.eigvalsh(cov)
        eig = np.sort(eig)[::-1]

        linearity = (
            eig[0] / max(eig[1], 1e-12)
            if len(eig) > 1 else np.inf
        )
    else:
        linearity = 0.0

    rows.append(
        (i, area, w, h, elongation, density, linearity)
    )

rows.sort(key=lambda z: z[1], reverse=True)

print("Connected components :", n - 1)
print()

print(
    f"{'ID':>5} {'AREA':>7} {'W':>5} {'H':>5} "
    f"{'ELONG':>10} {'DENSITY':>10} {'LINEARITY':>12}"
)

print("-" * 65)

for r in rows[:50]:
    print(
        f"{r[0]:5d} {r[1]:7d} {r[2]:5d} {r[3]:5d} "
        f"{r[4]:10.3f} {r[5]:10.3f} {r[6]:12.3f}"
    )

single = sum(r[1] == 1 for r in rows)
small = sum(r[1] <= 3 for r in rows)
medium = sum(4 <= r[1] <= 10 for r in rows)
large = sum(r[1] > 10 for r in rows)

print()
print("Single-cell components :", single)
print("Components <= 3 cells  :", small)
print("Components 4..10 cells :", medium)
print("Components > 10 cells  :", large)

largest = rows[0][1] if rows else 0
print("Largest component      :", largest)

print()
print("NO FILTERING HAS BEEN APPLIED.")
print("=" * 80)