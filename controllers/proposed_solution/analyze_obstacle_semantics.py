import numpy as np
import pandas as pd
from pathlib import Path

WORLD = Path("sim_logs/world_model")
TRAJ_FILE = Path("sim_logs/vio_trajectory.csv")

structural = np.load(WORLD / "structural_mask.npy").astype(bool)
observed = np.load(WORLD / "observed_mask.npy").astype(bool)
inferred = np.load(WORLD / "n4_inferred_mask.npy").astype(bool)
z_mean = np.load(WORLD / "z_mean.npy")

traj = pd.read_csv(TRAJ_FILE)

# Current authoritative metric-grid parameters.
RESOLUTION = 0.25
X_MIN = -43.660635
Y_MIN = -18.158509

H, W = structural.shape

print("=" * 92)
print("PHASE D1A : STRUCTURAL OCCUPANCY SEMANTICS DIAGNOSTIC")
print("=" * 92)

# ---------------------------------------------------------------------
# Trajectory -> grid
# ---------------------------------------------------------------------

tx = traj["x"].to_numpy(float)
ty = traj["y"].to_numpy(float)
tz = traj["z"].to_numpy(float)

gx = np.floor((tx - X_MIN) / RESOLUTION).astype(int)
gy = np.floor((ty - Y_MIN) / RESOLUTION).astype(int)

valid = (
    (gx >= 0) & (gx < W) &
    (gy >= 0) & (gy < H) &
    np.isfinite(tz)
)

gx = gx[valid]
gy = gy[valid]
tz = tz[valid]

# ---------------------------------------------------------------------
# Build local trajectory-height reference
# ---------------------------------------------------------------------

traj_z_sum = np.zeros((H, W), dtype=np.float64)
traj_z_count = np.zeros((H, W), dtype=np.int32)

for x, y, z in zip(gx, gy, tz):
    traj_z_sum[y, x] += z
    traj_z_count[y, x] += 1

traj_z_mean = np.full((H, W), np.nan, dtype=np.float64)

mask = traj_z_count > 0
traj_z_mean[mask] = traj_z_sum[mask] / traj_z_count[mask]

# ---------------------------------------------------------------------
# Structural cells with direct Z metadata
# ---------------------------------------------------------------------

usable_structural = structural & np.isfinite(z_mean)

ys, xs = np.where(usable_structural)

print("\nINPUT")
print("-" * 92)
print("Grid                       :", structural.shape)
print("Structural cells           :", np.count_nonzero(structural))
print("Observed cells             :", np.count_nonzero(observed))
print("N4 inferred cells          :", np.count_nonzero(inferred))
print("Structural cells with Z    :", len(xs))

# ---------------------------------------------------------------------
# Nearest trajectory pose in XY
#
# Chunked to avoid huge allocation.
# ---------------------------------------------------------------------

traj_xy = np.column_stack((tx[valid], ty[valid]))
traj_z_valid = tz

struct_xy = np.column_stack((
    X_MIN + (xs + 0.5) * RESOLUTION,
    Y_MIN + (ys + 0.5) * RESOLUTION,
))

nearest_distance = np.empty(len(struct_xy), dtype=np.float64)
nearest_traj_z = np.empty(len(struct_xy), dtype=np.float64)

chunk = 500

for start in range(0, len(struct_xy), chunk):

    end = min(start + chunk, len(struct_xy))

    P = struct_xy[start:end]

    d2 = np.sum(
        (P[:, None, :] - traj_xy[None, :, :]) ** 2,
        axis=2
    )

    idx = np.argmin(d2, axis=1)

    nearest_distance[start:end] = np.sqrt(
        d2[np.arange(len(P)), idx]
    )

    nearest_traj_z[start:end] = traj_z_valid[idx]

struct_z = z_mean[ys, xs]

delta_z = struct_z - nearest_traj_z
abs_delta_z = np.abs(delta_z)

print("\nSTRUCTURAL -> NEAREST TRAJECTORY XY")
print("-" * 92)

for p in [0, 25, 50, 75, 90, 95, 99, 100]:
    print(
        f"{p:3d}% XY distance : "
        f"{np.percentile(nearest_distance, p):10.6f} m"
    )

print("\nSIGNED HEIGHT DIFFERENCE")
print("-" * 92)
print("Definition: structural_Z - nearest_trajectory_Z")

for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
    print(
        f"{p:3d}% : "
        f"{np.percentile(delta_z, p):12.6f} m"
    )

print("\nABSOLUTE HEIGHT DIFFERENCE")
print("-" * 92)

for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
    print(
        f"{p:3d}% : "
        f"{np.percentile(abs_delta_z, p):12.6f} m"
    )

print("\nHEIGHT BANDS")
print("-" * 92)

bands = [
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
    1.50,
    2.00,
    3.00,
    5.00,
]

for threshold in bands:

    count = np.count_nonzero(
        abs_delta_z <= threshold
    )

    pct = 100.0 * count / len(abs_delta_z)

    print(
        f"|dZ| <= {threshold:4.2f} m : "
        f"{count:5d} / {len(abs_delta_z):5d} "
        f"({pct:7.3f}%)"
    )

# ---------------------------------------------------------------------
# Separate direct observation from N4.
#
# N4 has no direct Z observation, therefore this diagnostic must not
# fabricate one.
# ---------------------------------------------------------------------

observed_with_z = observed & np.isfinite(z_mean)

print("\nPROVENANCE / HEIGHT AVAILABILITY")
print("-" * 92)

print(
    "Direct observations with Z :",
    np.count_nonzero(observed_with_z)
)

print(
    "N4 inferred cells          :",
    np.count_nonzero(inferred)
)

print(
    "N4 direct Z measurements   : 0"
)

# ---------------------------------------------------------------------
# Candidate obstacle-height windows
#
# Diagnostic ONLY.
# No threshold is selected.
# ---------------------------------------------------------------------

print("\nCANDIDATE HEIGHT-RELEVANCE WINDOWS")
print("-" * 92)

windows = [
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
    1.50,
]

for window in windows:

    relevant = abs_delta_z <= window

    print(
        f"±{window:4.2f} m : "
        f"{np.count_nonzero(relevant):5d} cells "
        f"({100.0*np.mean(relevant):7.3f}%)"
    )

print("\nIMPORTANT")
print("-" * 92)

print("This diagnostic does NOT classify OCCUPIED cells.")
print("No structural evidence was removed.")
print("No height threshold has been selected.")
print("N4 cells were NOT assigned fabricated Z values.")
print("FREE-space model C/0.25m remains unchanged.")
print("UNKNOWN remains UNKNOWN.")
print("No final 600x600 map was generated.")

print("\n" + "=" * 92)
print("PHASE D1A DIAGNOSTIC COMPLETE")
print("=" * 92)