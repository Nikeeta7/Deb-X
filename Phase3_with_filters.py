# Phase3_with_filters.py (EKF/UKF + Pc + corridor + summary report)
"""
Phase 3 (Extended): EKF/UKF + Probability of Collision + ISRO Protected Orbit Check

- Uses Phase5_filters.py for EKF/UKF propagation (toggle inside that file)
- Each satellite propagated with covariance
- Computes pairwise closest approaches + Probability of Collision (Pc)
- Adds Protected Orbit check: flags if any sat enters 375–420 km (Gaganyaan corridor)
- Outputs:
    - conjunctions_with_pc{_test}.csv
    - protected_risks{_test}.csv
    - protected_risks_timeline{_test}.png
    - protected_risks_orbits{_test}.png
    - summary_report{_test}.md and .csv
"""
import os
import glob
import json
import csv
from datetime import datetime, timedelta
from itertools import combinations
import numpy as np
from skyfield.api import load, utc

# Import EKF/UKF framework (assumed present)
# Phase5_filters.py must define:
#   get_filter(x0) -> filter object with .x (6,), .P (6x6), .predict(dt)
#   compute_pc(PA3x3, PB3x3, r_rel) -> scalar
#   check_protected_orbit(x) -> bool (True if x intrudes 375-420 km)
from Phase5_filters import get_filter, compute_pc, check_protected_orbit

# -------------------------
# Parameters (tweakable)
# -------------------------
DURATION_HOURS = 24        # propagation window
STEP_MINUTES   = 10        # time resolution
SCREEN_KM      = 10.0      # screening threshold (km)
MAX_SATS       = 20        # use fewer for demo (increase if needed)

# -------------------------
# Config: Corridor Debug Flag & test cleanup
# -------------------------
TEST_CORRIDOR = True   # set True to force wide corridor for testing visuals
tag = "_test" if TEST_CORRIDOR else ""  # suffix for filenames

# Auto-clean old test files if running test mode
if TEST_CORRIDOR:
    patterns = [
        f"*{tag}.csv",
        f"*{tag}.png",
        f"*{tag}.md"
    ]
    removed = 0
    for p in patterns:
        for fn in glob.glob(p):
            try:
                os.remove(fn)
                removed += 1
                print(f"🗑️ Removed old test file: {fn}")
            except Exception:
                pass
    if removed:
        print(f"🗑️ Cleaned up {removed} old test files.")

# -------------------------
# Load dataset (names)
# -------------------------
# Load dataset
with open("dataset_bundle.json", "r") as f:
    dataset = json.load(f)

tle_names = [s.split(" catalog")[0] for s in dataset["tle_data"]][:MAX_SATS]
print(f"Using {len(tle_names)} satellites from dataset_bundle.json")

# -------------------------
# Fetch live TLEs with fallback to cached tle_cache/gp.php
# -------------------------
ts = load.timescale()
stations_url = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'
cached_path = os.path.join("tle_cache", "gp.php")

print("Fetching live TLEs (may take a moment)...")
live_sats = None
try:
    live_sats = load.tle_file(stations_url, reload=True)
    print("✅ Live TLEs downloaded.")
except Exception as e:
    print(f"⚠️ Could not fetch live TLEs ({e}). Trying local cache '{cached_path}'...")
    if os.path.exists(cached_path):
        try:
            live_sats = load.tle_file(cached_path)
            print(f"✅ Loaded cached TLEs from '{cached_path}'.")
        except Exception as e2:
            raise RuntimeError(f"Failed to load cached TLEs from '{cached_path}': {e2}")
    else:
        raise RuntimeError(
            f"Could not download live TLEs and cached file '{cached_path}' was not found. "
            "Place a cached TLE file at tle_cache/gp.php or ensure internet access."
        )

# Map names -> skyfield Satellite objects
name_to_sat = {sat.name: sat for sat in live_sats}

# Select satellites matching names from dataset
selected = []
for n in tle_names:
    if n in name_to_sat:
        selected.append(name_to_sat[n])
    else:
        print(f" - Warning: '{n}' not found in TLE list (skipping)")

if len(selected) < 2:
    raise RuntimeError("Need at least 2 matched satellites from dataset_bundle.json and TLE source.")

print(f"Selected {len(selected)} satellites for propagation.")

# -------------------------
# Time grid
# -------------------------
t0 = datetime.now(utc)
times = [t0 + timedelta(minutes=m) for m in range(0, DURATION_HOURS*60+1, STEP_MINUTES)]
ts_array = ts.utc([t.year for t in times],
                  [t.month for t in times],
                  [t.day for t in times],
                  [t.hour for t in times],
                  [t.minute for t in times],
                  [t.second for t in times])
N = len(times)

# -------------------------
# Initialize filters for each sat
# -------------------------
print("Initializing filters...")
sat_filters = {}
for sat in selected:
    g = sat.at(ts_array[0])
    r0 = g.position.km
    v0 = g.velocity.km_per_s
    x0 = np.hstack((r0, v0))
    filt = get_filter(x0)  # EKF or UKF depending on toggle inside Phase5_filters.py
    sat_filters[sat.name] = filt

# -------------------------
# Propagate & store states + corridor checks
# -------------------------
print("Propagating with filters...")
sat_states = {name: [] for name in sat_filters}  # lists of (x,P)
protected_hits = []  # store corridor intrusions

for t_idx in range(1, N):
    dt = STEP_MINUTES * 60.0  # seconds per step
    current_time = times[t_idx]

    for sat in selected:
        filt = sat_filters[sat.name]
        # Predict should update filter.x and filter.P in place
        filt.predict(dt)
        x = filt.x.copy()
        P = filt.P.copy()
        sat_states[sat.name].append((x, P))

        # Corridor check: use real or test band depending on flag
        try:
            alt_km = np.linalg.norm(x[:3]) - 6378.137  # WGS-84 equatorial radius approx
            if TEST_CORRIDOR:
                # Wide band for testing (guarantees hits for visualization)
                intrude = 0 <= alt_km <= 2000  #   intrude = 700 <= alt_km <= 1200
            else:
                intrude = check_protected_orbit(x)

            if intrude:
                protected_hits.append({
                    "sat": sat.name,
                    "utc_time": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "alt_km": alt_km
                })
        except Exception as e:
            # Don't crash if check_protected_orbit misbehaves
            print(f"Warning: check_protected_orbit failed for {sat.name} at {current_time}: {e}")

# -------------------------
# Save protected hits (if any)
# -------------------------
filenames_generated = []

if protected_hits:
    pr_fn = f"protected_risks{tag}.csv"
    with open(pr_fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sat", "utc_time", "alt_km"])
        w.writeheader()
        for row in protected_hits:
            w.writerow(row)
    filenames_generated.append(pr_fn)
    print(f"Saved {pr_fn} ✅")
else:
    print("No corridor intrusions detected.")

# -------------------------
# Pairwise closest approaches with Pc
# -------------------------
print("Computing Pc values...")
conjunctions_pc = []

names = list(sat_states.keys())
for i, j in combinations(range(len(names)), 2):
    A, B = names[i], names[j]
    states_A = sat_states[A]
    states_B = sat_states[B]

    # If one of the sats has no states (shouldn't happen), skip
    if len(states_A) == 0 or len(states_B) == 0:
        continue

    dmins = []
    pcs = []
    # Loop up to min length to avoid indexing issues if unequal
    L = min(len(states_A), len(states_B))
    for k in range(L):
        xA, PA = states_A[k]
        xB, PB = states_B[k]
        r_rel = xA[:3] - xB[:3]
        d = np.linalg.norm(r_rel)
        try:
            pc = compute_pc(PA[:3, :3], PB[:3, :3], r_rel)
        except Exception:
            pc = 0.0
        dmins.append(d)
        pcs.append(pc)

    if not dmins:
        continue

    kmin = int(np.argmin(dmins))
    dmin = dmins[kmin]
    pc_val = pcs[kmin]
    # times in sat_states start at times[1] -> k index 0 corresponds to times[1]
    when = times[kmin + 1] if (kmin + 1) < len(times) else times[-1]

    if dmin <= SCREEN_KM:
        conjunctions_pc.append({
            "sat_a": A,
            "sat_b": B,
            "closest_distance_km": f"{dmin:.3f}",
            "utc_time": when.strftime("%Y-%m-%d %H:%M:%S"),
            "Pc_est": f"{pc_val:.3e}"
        })

# Save conjunctions (tagged)
con_fn = f"conjunctions_with_pc{tag}.csv"
with open(con_fn, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["sat_a", "sat_b", "closest_distance_km", "utc_time", "Pc_est"])
    w.writeheader()
    for row in conjunctions_pc:
        w.writerow(row)
filenames_generated.append(con_fn)
print(f"Saved {con_fn} ✅")

# -------------------------
# Protected orbit plots (only when we have intrusions)
# -------------------------
if protected_hits:
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        from matplotlib.dates import DateFormatter

        # Timeline
        timeline_fn = f"protected_risks_timeline{tag}.png"
        print(f"Saving {timeline_fn} ...")
        sats = sorted(set(hit["sat"] for hit in protected_hits))

        plt.figure(figsize=(10, 6))
        for sat in sats:
            sat_times = [row["utc_time"] for row in protected_hits if row["sat"] == sat]
            sat_alts = [row["alt_km"] for row in protected_hits if row["sat"] == sat]
            sat_times_dt = [datetime.strptime(t, "%Y-%m-%d %H:%M:%S") for t in sat_times]
            plt.plot(sat_times_dt, sat_alts, marker="o", label=sat)

        # Shade Gaganyaan corridor (375–420 km)
        plt.axhspan(375, 420, alpha=0.2, label="Gaganyaan Corridor")
        plt.title("Protected Orbit Intrusions (Alt vs Time)")
        plt.xlabel("UTC Time")
        plt.ylabel("Altitude (km)")
        plt.legend(fontsize=8)
        plt.gca().xaxis.set_major_formatter(DateFormatter("%Y-%m-%d %H:%M"))
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(timeline_fn, dpi=200)
        plt.close()
        filenames_generated.append(timeline_fn)
        print(f"Saved {timeline_fn} ✅")

        # 3D plot
        orbits_fn = f"protected_risks_orbits{tag}.png"
        print(f"Rendering 3D plot ({orbits_fn})...")
        fig = plt.figure(figsize=(9, 9))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title("3D Orbits — Protected Orbit Intrusions Highlighted")

        # Earth sphere (equatorial radius consistent with earlier alt calc)
        Re = 6378.137
        u = np.linspace(0, 2 * np.pi, 60)
        v = np.linspace(0, np.pi, 30)
        xs = Re * np.outer(np.cos(u), np.sin(v))
        ys = Re * np.outer(np.sin(u), np.sin(v))
        zs = Re * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(xs, ys, zs, alpha=0.15, linewidth=0)

        intruders = sorted(set(hit["sat"] for hit in protected_hits))
        for sat in intruders:
            states = sat_states.get(sat, [])
            if len(states) == 0:
                continue
            traj = np.array([xP for (xP, _) in states])
            if traj.size == 0:
                continue
            # plot ECEF-like positions
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=sat, linewidth=1.2)

            rmag = np.linalg.norm(traj[:, :3], axis=1) - Re
            mask = (rmag >= 375) & (rmag <= 420)
            if mask.any():
                ax.scatter(traj[mask, 0], traj[mask, 1], traj[mask, 2],
                           s=30, label=f"{sat} intrusion")

        # Set equal aspect (best-effort)
        try:
            lims = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
            span = (lims[:, 1] - lims[:, 0]).max()
            mid = lims.mean(axis=1)
            ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
            ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
            ax.set_zlim(mid[2] - span / 2, mid[2] + span / 2)
        except Exception:
            pass

        ax.set_xlabel("X (km)")
        ax.set_ylabel("Y (km)")
        ax.set_zlabel("Z (km)")
        ax.legend(loc="upper right", fontsize=7)
        plt.tight_layout()
        plt.savefig(orbits_fn, dpi=200)
        plt.close()
        filenames_generated.append(orbits_fn)
        print(f"Saved {orbits_fn} ✅")

    except Exception as e:
        print(f"Warning: plotting failed: {e}")

# -------------------------
# Summary report (markdown + csv)
# -------------------------
summary_md = f"summary_report{tag}.md"
summary_csv = f"summary_report{tag}.csv"

num_sats = len(selected)
num_conjunctions = len(conjunctions_pc)
num_intrusions = len(protected_hits)

# Write markdown summary
try:
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(f"# Phase 3 Summary Report {'(TEST)' if TEST_CORRIDOR else ''}\n\n")
        f.write(f"- Run time (UTC): {datetime.now(utc).strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- Satellites propagated: {num_sats}\n")
        f.write(f"- Conjunctions detected (<= {SCREEN_KM} km): {num_conjunctions}\n")
        f.write(f"- Protected corridor intrusions: {num_intrusions}\n\n")
        f.write("## Filenames generated\n\n")
        for fn in filenames_generated:
            f.write(f"- {fn}\n")
    filenames_generated.append(summary_md)
    print(f"Saved {summary_md} ✅")
except Exception as e:
    print(f"Warning: could not write {summary_md}: {e}")

# Write CSV summary (one-row)
try:
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_utc", "test_mode", "satellites", "conjunctions", "intrusions", "files"])
        w.writerow([
            datetime.now(utc).strftime("%Y-%m-%d %H:%M:%S"),
            str(TEST_CORRIDOR),
            num_sats,
            num_conjunctions,
            num_intrusions,
            ";".join(filenames_generated)
        ])
    filenames_generated.append(summary_csv)
    print(f"Saved {summary_csv} ✅")
except Exception as e:
    print(f"Warning: could not write {summary_csv}: {e}")

print("Phase3_with_filters complete 🚀")
