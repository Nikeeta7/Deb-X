# phase3_full_vectorized.py
import csv
from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from skyfield.api import load, utc, EarthSatellite

# -------------------------
# Parameters
# -------------------------
DURATION_HOURS = 24
STEP_MINUTES   = 10
SCREEN_KM      = 10.0
HIGHRISK_KM    = 5.0
MAX_SATS       = 50

# -------------------------
# Load satellites from gp.php
# -------------------------
ts = load.timescale()
name_to_sat = {}
with open("tle_cache/gp.php", "r") as f:
    lines = f.readlines()

i = 0
while i < len(lines) and len(name_to_sat) < MAX_SATS:
    name = lines[i].strip()
    line1 = lines[i+1].strip()
    line2 = lines[i+2].strip()
    name_to_sat[name.upper()] = EarthSatellite(line1, line2, name, ts)
    i += 3
print(f"Loaded {len(name_to_sat)} satellites from gp.php")

# -------------------------
# Match selected satellites
# -------------------------
tle_names = [
    "CALSPHERE 1", "CALSPHERE 2", "LCS 1", "TEMPSAT 1",
    "CALSPHERE 4A", "OPS 5712 (P/L 160)", "LES-5", "SURCAL 159"
]

selected = []
missing = []
for n in tle_names:
    n_upper = n.upper()
    if n_upper in name_to_sat:
        selected.append(name_to_sat[n_upper])
    else:
        missing.append(n)
print(f"Matched {len(selected)} TLEs; {len(missing)} missing.")
if len(selected) < 2:
    raise RuntimeError("Need at least 2 matched satellites.")

# -------------------------
# Build time grid
# -------------------------
t0 = datetime.now(utc)
times = [t0 + timedelta(minutes=m) for m in range(0, DURATION_HOURS*60 + 1, STEP_MINUTES)]
ts_array = ts.utc([t.year for t in times],
                  [t.month for t in times],
                  [t.day for t in times],
                  [t.hour for t in times],
                  [t.minute for t in times],
                  [t.second for t in times])
N = len(times)
print(f"Time samples: {N}")

# -------------------------
# Precompute positions (vectorized)
# -------------------------
print("Propagating orbits...")
sat_names = [s.name for s in selected]
sat_positions_array = np.array([s.at(ts_array).position.km.T for s in selected])  # (M,N,3)
M = len(sat_names)

# -------------------------
# Compute all pairwise distances (vectorized)
# -------------------------
print("Computing pairwise min distances (vectorized)...")
diff = sat_positions_array[:, None, :, :] - sat_positions_array[None, :, :, :]  # (M,M,N,3)
distances = np.linalg.norm(diff, axis=-1)  # (M,M,N)
min_distances = np.min(distances, axis=2)  # (M,M)
min_indices = np.argmin(distances, axis=2)  # (M,M)

# -------------------------
# Prepare results
# -------------------------
results = []
conjunction_rows = []
for i in range(M):
    for j in range(i+1, M):
        dmin = float(min_distances[i,j])
        k = int(min_indices[i,j])
        A, B = sat_names[i], sat_names[j]
        results.append((A, B, dmin, k))
        if dmin <= SCREEN_KM:
            risk = "HIGH" if dmin <= HIGHRISK_KM else "SCREEN"
            conjunction_rows.append({
                "sat_a": A, "sat_b": B,
                "closest_distance_km": f"{dmin:.3f}",
                "utc_time": times[k].strftime("%Y-%m-%d %H:%M:%S"),
                "risk": risk
            })

results.sort(key=lambda x: x[2])
conjunction_rows.sort(key=lambda r: float(r["closest_distance_km"]))

# -------------------------
# CSV outputs
# -------------------------
with open("min_distances.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sat_a", "sat_b", "closest_distance_km", "utc_time_index"])
    for a, b, dmin, k in results:
        w.writerow([a, b, f"{dmin:.6f}", k])

with open("conjunctions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["sat_a","sat_b","closest_distance_km","utc_time","risk"])
    w.writeheader()
    for row in conjunction_rows:
        w.writerow(row)

closest_neighbor = []
for i in range(M):
    row = min_distances[i,:]
    valid = [(sat_names[j], row[j]) for j in range(M) if j != i]
    neighbor, dist = min(valid, key=lambda x: x[1])
    closest_neighbor.append({"sat": sat_names[i], "closest_neighbor": neighbor, "distance_km": f"{dist:.6f}"})

with open("closest_neighbor.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["sat","closest_neighbor","distance_km"])
    w.writeheader()
    for r in closest_neighbor:
        w.writerow(r)

print("Saved: min_distances.csv, conjunctions.csv, closest_neighbor.csv")

# -------------------------
# Heatmap visualization
# -------------------------
plt.figure(figsize=(10, 8))
im = plt.imshow(min_distances, cmap="viridis_r", norm=None)
plt.colorbar(im, label="Min distance (km)")
plt.title("Min Pairwise Distances (km) — matrix of satellites")
plt.xticks(ticks=np.arange(M), labels=[n[:10] for n in sat_names], rotation=90, fontsize=6)
plt.yticks(ticks=np.arange(M), labels=[n[:10] for n in sat_names], fontsize=6)
plt.tight_layout()
plt.savefig("heatmap_min_distances.png", dpi=200)
plt.close()

# -------------------------
# Timeline for closest pair
# -------------------------
if results:
    A, B, dmin, k = results[0]
    pa = sat_positions_array[sat_names.index(A)]
    pb = sat_positions_array[sat_names.index(B)]
    d_over_time = np.linalg.norm(pa - pb, axis=1)

    plt.figure(figsize=(10,4))
    plt.plot(times, d_over_time, '-k')
    plt.axhline(SCREEN_KM, color='orange', linestyle='--', label=f"Screen {SCREEN_KM} km")
    plt.axhline(HIGHRISK_KM, color='red', linestyle='--', label=f"HighRisk {HIGHRISK_KM} km")
    plt.scatter([times[k]], [dmin], color='red', zorder=5)
    plt.title(f"Separation vs Time: {A} ↔ {B}")
    plt.ylabel("Distance (km)")
    plt.xlabel("UTC Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"timeline_{A.replace(' ','_')}_{B.replace(' ','_')}.png", dpi=200)
    plt.close()

# -------------------------
# 3D plot for closest pair
# -------------------------
fig = plt.figure(figsize=(9,9))
ax3 = fig.add_subplot(111, projection='3d')
ax3.set_title("3D Orbits — Closest Pair Highlighted")

Re = 6371.0
u = np.linspace(0, 2*np.pi, 60)
v = np.linspace(0, np.pi, 30)
x = Re * np.outer(np.cos(u), np.sin(v))
y = Re * np.outer(np.sin(u), np.sin(v))
z = Re * np.outer(np.ones_like(u), np.cos(v))
ax3.plot_surface(x, y, z, alpha=0.15, linewidth=0)

pa = sat_positions_array[sat_names.index(A)]
pb = sat_positions_array[sat_names.index(B)]
ax3.plot(pa[:,0], pa[:,1], pa[:,2], label=A, linewidth=1.2)
ax3.plot(pb[:,0], pb[:,1], pb[:,2], label=B, linewidth=1.2)
ax3.scatter(pa[k,0], pa[k,1], pa[k,2], s=80, color='red')
ax3.scatter(pb[k,0], pb[k,1], pb[k,2], s=80, color='red')
ax3.plot([pa[k,0], pb[k,0]], [pa[k,1], pb[k,1]], [pa[k,2], pb[k,2]], color='red', linewidth=1.5)
ax3.text2D(0.05, 0.92, f"Closest pair: {A} ↔ {B}\nMin: {dmin:.3f} km\nUTC: {times[k].strftime('%Y-%m-%d %H:%M:%S')}", transform=ax3.transAxes)

lims = np.array([ax3.get_xlim3d(), ax3.get_ylim3d(), ax3.get_zlim3d()])
span = (lims[:,1] - lims[:,0]).max()
mid = lims.mean(axis=1)
ax3.set_xlim(mid[0]-span/2, mid[0]+span/2)
ax3.set_ylim(mid[1]-span/2, mid[1]+span/2)
ax3.set_zlim(mid[2]-span/2, mid[2]+span/2)

ax3.set_xlabel("X (km)")
ax3.set_ylabel("Y (km)")
ax3.set_zlabel("Z (km)")
ax3.legend(loc="upper right")
plt.show()

print("\nALL DONE. Outputs generated:")
print(" - min_distances.csv")
print(" - conjunctions.csv")
print(" - closest_neighbor.csv")
print(" - heatmap_min_distances.png")
print(" - timeline_<closest_pair>.png")
print(" - 3D plot displayed")
