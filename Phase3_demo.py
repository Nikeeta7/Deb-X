# phase3.py (FAST DEMO MODE)
import json, os
import csv
from datetime import datetime, timedelta
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from skyfield.api import load, utc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "datasets")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# Parameters (FAST DEMO MODE)
# -------------------------
DURATION_HOURS = 2        # was 24, now only 2 hours
STEP_MINUTES   = 30       # was 10, now coarser sampling
SCREEN_KM      = 10.0
HIGHRISK_KM    = 5.0
MAX_SATS       = 5        # was 50, now fewer sats for speed

# -------------------------
# Load dataset (names)
# -------------------------
DATA_FILE = os.path.join(DATA_DIR, "dataset_bundle.json") 
with open(DATA_FILE, "r") as f: 
    dataset = json.load(f)

tle_names = [s.split(" catalog")[0] for s in dataset["tle_data"]][:MAX_SATS]
print(f"Using {len(tle_names)} satellites from dataset_bundle.json")

# -------------------------
# Fetch live TLEs and map names
# -------------------------
ts = load.timescale()
stations_url = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'
print("Fetching live TLEs (FAST mode)...")
live_sats = load.tle_file(stations_url, reload=True)
name_to_sat = {sat.name: sat for sat in live_sats}

selected = []
missing = []
for n in tle_names:
    if n in name_to_sat:
        selected.append(name_to_sat[n])
    else:
        missing.append(n)

print(f"Matched {len(selected)} live TLEs; {len(missing)} missing.")
if missing:
    print("Missing examples:", ", ".join(missing[:5]), ("..." if len(missing) > 5 else ""))

if len(selected) < 2:
    raise RuntimeError("Need at least 2 matched satellites to compute conjunctions.")

# -------------------------
# Build time grid (UTC aware)
# -------------------------
t0 = datetime.now(utc)
times = [t0 + timedelta(minutes=m) for m in range(0, DURATION_HOURS * 60 + 1, STEP_MINUTES)]
ts_array = ts.utc([t.year for t in times],
                  [t.month for t in times],
                  [t.day for t in times],
                  [t.hour for t in times],
                  [t.minute for t in times],
                  [t.second for t in times])
N = len(times)
print(f"Time samples: {N}")

# -------------------------
# Precompute ECI positions (km) for each sat
# -------------------------
print("Propagating orbits on grid (FAST)...")
sat_positions = {}
sat_names = [s.name for s in selected]
for sat in selected:
    g = sat.at(ts_array)
    pos = g.position.km.T
    sat_positions[sat.name] = pos

# -------------------------
# Pairwise closest approach
# -------------------------
print("Computing pairwise min distances...")
results = []
conjunction_rows = []
M = len(sat_names)
min_matrix = np.full((M, M), np.nan)

for i, j in combinations(range(M), 2):
    A = sat_names[i]; B = sat_names[j]
    pa = sat_positions[A]; pb = sat_positions[B]
    d = np.linalg.norm(pa - pb, axis=1)
    k = int(np.argmin(d))
    dmin = float(d[k])
    results.append((A, B, dmin, k))
    min_matrix[i, j] = dmin
    min_matrix[j, i] = dmin

    if dmin <= SCREEN_KM:
        when = times[k]
        risk = "HIGH" if dmin <= HIGHRISK_KM else "SCREEN"
        conjunction_rows.append({
            "sat_a": A, "sat_b": B,
            "closest_distance_km": f"{dmin:.3f}",
            "utc_time": when.strftime("%Y-%m-%d %H:%M:%S"),
            "risk": risk
        })

results.sort(key=lambda x: x[2])
conjunction_rows.sort(key=lambda r: float(r["closest_distance_km"]))

# -------------------------
# Write CSVs
# -------------------------
print("Writing CSV outputs...")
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
for idx, name in enumerate(sat_names):
    row = min_matrix[idx, :]
    valid = [(sat_names[j], row[j]) for j in range(M) if j != idx and not np.isnan(row[j])]
    if not valid:
        continue
    neighbor, dist = min(valid, key=lambda x: x[1])
    closest_neighbor.append({"sat": name, "closest_neighbor": neighbor, "distance_km": f"{dist:.6f}"})

with open("closest_neighbor.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["sat","closest_neighbor","distance_km"])
    w.writeheader()
    for r in closest_neighbor:
        w.writerow(r)

print("Saved: min_distances.csv, conjunctions.csv, closest_neighbor.csv")

# -------------------------
# Heatmap
# -------------------------
print("Saving heatmap_min_distances.png ...")
plt.figure(figsize=(6, 5))  # smaller figure
im = plt.imshow(min_matrix, cmap="viridis_r")
plt.colorbar(im, label="Min distance (km)")
plt.title("Min Pairwise Distances (FAST DEMO)")
plt.xticks(ticks=np.arange(M), labels=[n[:8] for n in sat_names], rotation=90, fontsize=6)
plt.yticks(ticks=np.arange(M), labels=[n[:8] for n in sat_names], fontsize=6)
plt.tight_layout()
plt.savefig("heatmap_min_distances.png", dpi=150)
plt.close()

# -------------------------
# Timeline
# -------------------------
if results:
    A, B, dmin, k = results[0]
    pa = sat_positions[A]; pb = sat_positions[B]
    d_over_time = np.linalg.norm(pa - pb, axis=1)
    print(f"Closest pair: {A} <-> {B}  min={dmin:.3f} km at {times[k]}")
    plt.figure(figsize=(8,3))
    plt.plot(times, d_over_time, '-k')
    plt.axhline(SCREEN_KM, color='orange', linestyle='--', label="Screen")
    plt.axhline(HIGHRISK_KM, color='red', linestyle='--', label="HighRisk")
    plt.scatter([times[k]], [dmin], color='red', zorder=5)
    plt.title(f"Separation vs Time: {A} ↔ {B}")
    plt.ylabel("Distance (km)")
    plt.xlabel("UTC Time")
    plt.legend()
    fname = f"timeline_{A.replace(' ','_')}_{B.replace(' ','_')}.png"
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved: {fname}")

# -------------------------
# 3D plot (lighter resolution)
# -------------------------
print("Rendering 3D plot (FAST)...")
fig = plt.figure(figsize=(7,7))
ax3 = fig.add_subplot(111, projection='3d')
ax3.set_title("3D Orbits — Fast Demo")

# Earth sphere (lower resolution)
Re = 6371.0
u = np.linspace(0, 2*np.pi, 20)
v = np.linspace(0, np.pi, 10)
x = Re * np.outer(np.cos(u), np.sin(v))
y = Re * np.outer(np.sin(u), np.sin(v))
z = Re * np.outer(np.ones_like(u), np.cos(v))
ax3.plot_surface(x, y, z, alpha=0.15, linewidth=0)

if results:
    A, B, dmin, k = results[0]
    pa = sat_positions[A]; pb = sat_positions[B]
    ax3.plot(pa[:,0], pa[:,1], pa[:,2], label=A, linewidth=1.0)
    ax3.plot(pb[:,0], pb[:,1], pb[:,2], label=B, linewidth=1.0)
    ax3.scatter(pa[k,0], pa[k,1], pa[k,2], s=60, color='red')
    ax3.scatter(pb[k,0], pb[k,1], pb[k,2], s=60, color='red')
    ax3.plot([pa[k,0], pb[k,0]], [pa[k,1], pb[k,1]], [pa[k,2], pb[k,2]], color='red', linewidth=1)

ax3.set_xlabel("X (km)")
ax3.set_ylabel("Y (km)")
ax3.set_zlabel("Z (km)")
ax3.legend(loc="upper right")
plt.show()

print("\nALL DONE (FAST MODE). Outputs generated quickly.")
