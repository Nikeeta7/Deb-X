# phase4_real_corrected.py
"""
Phase 4 (REAL): Debris breakup + propagation with NRLMSISE-00 (pymsis), J2, SRP, drag, and mitigation.
Inputs required: min_distances.csv (from Phase3), space_weather.json (from Phase1).
Outputs (integrated one-pass run):
  - fragments_real_baseline_integrated.csv
  - fragments_real_nudge_integrated.csv
  - fragments_real_sail_integrated.csv
  - mitigation_comparison_real_integrated.png
  - debris_cloud_real.png
  - fragment_altitude_time_real.npy
  - fragment_altitude_time_real.png
"""

import os, csv, math, time, json
from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
from skyfield.api import load, utc, EarthSatellite
import pymsis
from pymsis import calculate, Variable

# -------------------------
# USER TUNABLES
# -------------------------
N_FRAGMENTS = 1200
PROP_DAYS   = 7
DT          = 60.0  # seconds
REENTRY_ALT_KM = 120.0

MU = 398600.4418  # km^3/s^2
Re = 6371.0       # km
J2 = 1.08263e-3

NUDGE_DOWN_MS        = 5.0
DRAG_SAIL_FACTOR     = 8.0
MITIGATION_TOP_PERCENT  = 5.0
MITIGATION_SAIL_PERCENT = 5.0

MIN_CSV = "min_distances.csv"
SPACE_WEATHER_FILE = "space_weather.json"

# -------------------------
# 0. sanity
# -------------------------
if not os.path.exists(MIN_CSV):
    raise FileNotFoundError("Run Phase 3 first to produce min_distances.csv")

# -------------------------
# 1. read min_distances.csv and pick closest pair
# -------------------------
pairs = []
with open(MIN_CSV, "r", newline="") as f:
    r = csv.reader(f)
    header = next(r)
    for row in r:
        sat_a, sat_b, dmin_s, idx_s = row
        pairs.append((sat_a, sat_b, float(dmin_s), int(idx_s)))
pairs.sort(key=lambda x: x[2])
satA, satB, dmin_km, idx_time = pairs[0]
print("Closest pair chosen:", satA, "<->", satB, f"min {dmin_km:.3f} km index {idx_time}")

# -------------------------
# 2. rebuild Phase3 time-grid
# -------------------------
DURATION_HOURS = 24
STEP_MINUTES = 10
ts = load.timescale()
t0 = datetime.now(utc)

times_dt = [t0 + timedelta(minutes=i*STEP_MINUTES)
            for i in range(0, int(DURATION_HOURS * 60 / STEP_MINUTES) + 1)]

ts_array = ts.utc([dt.year for dt in times_dt],
                  [dt.month for dt in times_dt],
                  [dt.day for dt in times_dt],
                  [dt.hour for dt in times_dt],
                  [dt.minute for dt in times_dt],
                  [dt.second for dt in times_dt])

# -------------------------
# 3. fetch TLEs (try cache first, then live)
# -------------------------
tle_cache_file = "tle_cache/gp.php"  # local cache

if os.path.exists(tle_cache_file):
    print(f"Loading TLEs from local cache: {tle_cache_file}")
    with open(tle_cache_file, "r") as f:
        lines = f.readlines()
    sats = []
    for i in range(0, len(lines), 3):
        try:
            sat = EarthSatellite(lines[i+1], lines[i+2], lines[i].strip(), ts)
            sats.append(sat)
        except Exception as e:
            print(f"TLE parse error: {e}")
    name_to_sat = {sat.name: sat for sat in sats}
else:
    print("Fetching live TLEs from CelesTrak...")
    url = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'
    live_sats = load.tle_file(url, reload=True)
    name_to_sat = {sat.name: sat for sat in live_sats}

if satA not in name_to_sat or satB not in name_to_sat:
    raise RuntimeError("Closest pair not found in TLE dataset.")

sat_obj_A = name_to_sat[satA]
sat_obj_B = name_to_sat[satB]
idx_time = max(0, min(idx_time, len(ts_array)-1))
t_coll = ts_array[idx_time]

stateA = sat_obj_A.at(t_coll)
stateB = sat_obj_B.at(t_coll)
rA = stateA.position.km
vA = stateA.velocity.km_per_s
rB = stateB.position.km
vB = stateB.velocity.km_per_s
r_col = 0.5 * (rA + rB)
v_rel = vA - vB
v_rel_mag = np.linalg.norm(v_rel)
print("Collision epoch:", t_coll.utc_strftime(), "rel_speed (m/s):", v_rel_mag*1000.0)

# -------------------------
# 4. read space weather
# -------------------------
if os.path.exists(SPACE_WEATHER_FILE):
    with open(SPACE_WEATHER_FILE, "r") as f:
        sw = json.load(f)
    latest_f107 = float(sw.get("solar_flux", [{"flux":140.0}])[-1]["flux"])
    latest_kp   = float(sw.get("kp_index", [{"kp_index":0.0}])[-1]["kp_index"])
else:
    latest_f107 = 140.0
    latest_kp = 0.0
latest_ap = max(0.0, latest_kp * 2.0)
print("Using F10.7=", latest_f107, "Ap~", latest_ap)

# -------------------------
# 5. realistic density function via pymsis
# -------------------------
def nrlmsise_density(alt_km, lat_deg, lon_deg, dt_utc, f107=None, ap=None):
    try:
        times_np = np.array([np.datetime64(dt_utc)])
        alts = np.array([alt_km])
        lats = np.array([lat_deg])
        lons = np.array([lon_deg])
        f107_arr = np.array([f107]) if f107 is not None else None
        ap_arr   = np.array([ap]) if ap is not None else None
        out = calculate(times_np, lons, lats, alts, f107_arr, ap_arr, version=2.1)
        rho = float(out[0, Variable.MASS_DENSITY])
    except Exception as e:
        print(f"pymsis failed, returning 0 density: {e}")
        rho = 0.0
    return max(rho, 0.0)

# -------------------------
# 6. fragment generation (SBM-inspired)
# -------------------------
def generate_fragments_sbm(n, vrel_m_s):
    np.random.seed(0)
    m_min, m_max = 0.001, 500.0
    alpha = 1.8
    u = np.random.rand(n)
    def inv_pow(u, a, xmin, xmax):
        if a == 1.0:
            return xmin * (xmax/xmin)**u
        else:
            return ((xmax**(1.0-a) - xmin**(1.0-a))*u + xmin**(1.0-a))**(1.0/(1.0-a))
    masses = inv_pow(u, alpha, m_min, m_max)
    rho_mat = 2000.0
    radii_m = ((3.0 * masses) / (4.0 * math.pi * rho_mat)) ** (1.0/3.0)
    areas_m2 = math.pi * radii_m**2
    A_over_m = areas_m2 / masses
    dv = 0.1 * vrel_m_s * (m_max / (masses + 1.0))**0.2 * np.random.exponential(scale=1.0, size=n)
    dv = np.clip(dv, 0.01, 2000.0)
    phi = np.random.uniform(0, 2*np.pi, n)
    costheta = np.random.uniform(-1, 1, n)
    theta = np.arccos(costheta)
    ux = np.sin(theta) * np.cos(phi)
    uy = np.sin(theta) * np.sin(phi)
    uz = np.cos(theta)
    uvecs = np.vstack((ux, uy, uz)).T
    return masses, areas_m2, A_over_m, dv, uvecs

masses, areas, A_over_m, dv_m_s, uvecs = generate_fragments_sbm(N_FRAGMENTS, v_rel_mag*1000.0)
print("Generated", N_FRAGMENTS, "fragments (SBM-inspired)")

# initial conditions
r0s = np.tile(r_col, (N_FRAGMENTS, 1))
v_base = 0.5 * (vA + vB)
v0s = v_base + (dv_m_s / 1000.0)[:, None] * uvecs
Cd = np.clip(2.0 * np.ones(N_FRAGMENTS) * (1.0 + 0.1*np.random.randn(N_FRAGMENTS)), 1.2, 3.0)
AoverM_arr = A_over_m.copy()
Cd_arr = Cd.copy()

# -------------------------
# 7. accelerations (gravity + J2 + SRP + drag)
# -------------------------
eph = load('de421.bsp')
sun = eph['sun']
earth = eph['earth']

def sun_direction_at_time(dt_utc):
    t_sky = ts.utc(dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour, dt_utc.minute, dt_utc.second)
    sunpos = earth.at(t_sky).observe(sun).apparent().position.km
    vec = np.array(sunpos)
    return vec / (np.linalg.norm(vec) + 1e-12)

omega_earth = 7.2921159e-5  # rad/s

def accel_total_real(r_vec, v_vec, A_over_m_local, Cd_local, dt_utc):
    rnorm = np.linalg.norm(r_vec)
    a_grav = -MU * r_vec / (rnorm**3)
    z2 = r_vec[2]**2
    r2 = rnorm**2
    fac = 1.5 * J2 * MU * (Re**2) / (rnorm**5)
    ax = fac * r_vec[0] * (5.0 * z2 / r2 - 1.0)
    ay = fac * r_vec[1] * (5.0 * z2 / r2 - 1.0)
    az = fac * r_vec[2] * (5.0 * z2 / r2 - 3.0)
    a_j2 = np.array([ax, ay, az])

    sun_dir = sun_direction_at_time(dt_utc)
    Cr = 1.2
    P0 = 4.56e-6
    a_srp_m_s2 = P0 * Cr * A_over_m_local
    a_srp = (a_srp_m_s2 / 1000.0) * sun_dir

    alt_km = rnorm - Re
    lat = math.degrees(math.asin(r_vec[2] / (rnorm + 1e-12)))
    lon = math.degrees(math.atan2(r_vec[1], r_vec[0]))
    rho = nrlmsise_density(max(0.0, alt_km), lat, lon, dt_utc, latest_f107, latest_ap)

    v_atm = np.cross([0,0,omega_earth], r_vec*1000.0) / 1000.0
    v_rel = v_vec - v_atm
    vrel_norm = np.linalg.norm(v_rel)
    a_drag_m_s2 = 0.5 * rho * Cd_local * A_over_m_local * (vrel_norm**2)
    a_drag = - (a_drag_m_s2 / 1000.0) * (v_rel / (vrel_norm + 1e-12))
    return a_grav + a_j2 + a_srp + a_drag

# -------------------------
# 8. Scalar RK4 (kept for reference; vectorized is used)
# -------------------------
def rk4_step(r, v, A_over_m_local, Cd_local, dt, t_curr):
    k1v = accel_total_real(r, v, A_over_m_local, Cd_local, t_curr)
    k1r = v
    k2r = v + 0.5 * dt * k1v
    k2v = accel_total_real(r + 0.5*dt*k1r, v + 0.5*dt*k1v, A_over_m_local, Cd_local, t_curr)
    k3r = v + 0.5 * dt * k2v
    k3v = accel_total_real(r + 0.5*dt*k2r, v + 0.5*dt*k2v, A_over_m_local, Cd_local, t_curr)
    k4r = v + dt * k3v
    k4v = accel_total_real(r + dt*k3r, v + dt*k3v, A_over_m_local, Cd_local, t_curr)
    r_next = r + dt * (k1r + 2*k2r + 2*k3r + k4r) / 6.0
    v_next = v + dt * (k1v + 2*k2v + 2*k3v + k4v) / 6.0
    return r_next, v_next

# -------------------------
# 8b. Vectorized RK4 for all fragments
# -------------------------
def rk4_step_vec(rs, vs, A_over_m_arr, Cd_arr, dt, t_curr):
    def accel_all(r_vecs, v_vecs):
        rnorms = np.linalg.norm(r_vecs, axis=1)[:, None]  # (N,1)
        a_grav = -MU * r_vecs / (rnorms**3)

        # J2 perturbation (component-wise)
        z = r_vecs[:, 2:3]
        r2 = (rnorms**2)  # (N,1)
        fac = 1.5 * J2 * MU * (Re**2) / (rnorms**5)  # (N,1)
        ax = fac[:,0] * r_vecs[:,0] * (5.0 * (z[:,0]**2)/r2[:,0] - 1.0)
        ay = fac[:,0] * r_vecs[:,1] * (5.0 * (z[:,0]**2)/r2[:,0] - 1.0)
        az = fac[:,0] * r_vecs[:,2] * (5.0 * (z[:,0]**2)/r2[:,0] - 3.0)
        a_j2 = np.stack([ax, ay, az], axis=1)

        # SRP (use same sun dir for batch at this t)
        sun_dir = sun_direction_at_time(t_curr)
        a_srp = (4.56e-6 * 1.2 * A_over_m_arr[:, None] / 1000.0) * sun_dir[None, :]

        # Drag
        alt_km = rnorms[:,0] - Re
        lat = np.degrees(np.arcsin(r_vecs[:,2] / (rnorms[:,0] + 1e-12)))
        lon = np.degrees(np.arctan2(r_vecs[:,1], r_vecs[:,0]))
        rho = np.array([nrlmsise_density(alt, la, lo, t_curr, latest_f107, latest_ap)
                        for alt, la, lo in zip(alt_km, lat, lon)])
        v_atm = np.cross(np.array([0,0,omega_earth]), r_vecs*1000.0) / 1000.0
        v_rel = v_vecs - v_atm
        vrel_norm = np.linalg.norm(v_rel, axis=1)[:, None]
        a_drag = -0.5 * (rho * Cd_arr * A_over_m_arr)[:, None] * vrel_norm * (v_rel / (vrel_norm + 1e-12)) / 1000.0

        return a_grav + a_j2 + a_srp + a_drag

    k1v = accel_all(rs, vs)
    k1r = vs

    k2r = vs + 0.5*dt*k1v
    k2v = accel_all(rs + 0.5*dt*k1r, vs + 0.5*dt*k1v)

    k3r = vs + 0.5*dt*k2v
    k3v = accel_all(rs + 0.5*dt*k2r, vs + 0.5*dt*k2v)

    k4r = vs + dt*k3v
    k4v = accel_all(rs + dt*k3r, vs + dt*k3v)

    rs_next = rs + dt*(k1r + 2*k2r + 2*k3r + k4r)/6.0
    vs_next = vs + dt*(k1v + 2*k2v + 2*k3v + k4v)/6.0

    return rs_next, vs_next

# -------------------------
# 13. Integrated One-Pass Propagation (baseline + nudge + sail)
# -------------------------
print("Starting integrated one-pass propagation (baseline + nudge + sail)...")
steps = int((PROP_DAYS * 24 * 3600) / DT) + 1

# copies of initial states
rs_baseline, vs_baseline = r0s.copy(), v0s.copy()
rs_nudge,    vs_nudge    = r0s.copy(), v0s.copy()
rs_sail,     vs_sail     = r0s.copy(), v0s.copy()

# choose indices once
n_nudge = max(1, int(N_FRAGMENTS * MITIGATION_TOP_PERCENT / 100.0))
n_sail  = max(1, int(N_FRAGMENTS * MITIGATION_SAIL_PERCENT / 100.0))
nudge_idx = np.argsort(-masses)[:n_nudge]       # heaviest
sail_idx  = np.argsort(-A_over_m)[:n_sail]      # largest A/m

# apply nudge to top-mass fragments (slight retrograde along velocity)
v_dirs = vs_nudge / (np.linalg.norm(vs_nudge, axis=1)[:, None] + 1e-12)
vs_nudge[nudge_idx] -= (NUDGE_DOWN_MS / 1000.0) * v_dirs[nudge_idx]

# apply sail to top-A/m fragments
AoverM_sail = A_over_m.copy()
Cd_sail = Cd.copy()
AoverM_sail[sail_idx] *= DRAG_SAIL_FACTOR
Cd_sail[sail_idx]     *= 1.2

# allocate altitude histories (save baseline for heatmap/NPY)
alts_time_baseline = np.zeros((N_FRAGMENTS, steps), dtype=np.float32)
alts_time_nudge    = np.zeros((N_FRAGMENTS, steps), dtype=np.float32)
alts_time_sail     = np.zeros((N_FRAGMENTS, steps), dtype=np.float32)

t_start = time.time()
for s in range(steps):
    t_curr = t_coll.utc_datetime().replace(tzinfo=None) + timedelta(seconds=s*DT)

    alts_time_baseline[:, s] = np.linalg.norm(rs_baseline, axis=1) - Re
    alts_time_nudge[:, s]    = np.linalg.norm(rs_nudge,    axis=1) - Re
    alts_time_sail[:, s]     = np.linalg.norm(rs_sail,     axis=1) - Re

    rs_baseline, vs_baseline = rk4_step_vec(rs_baseline, vs_baseline, AoverM_arr,    Cd_arr,    DT, t_curr)
    rs_nudge,    vs_nudge    = rk4_step_vec(rs_nudge,    vs_nudge,    AoverM_arr,    Cd_arr,    DT, t_curr)
    rs_sail,     vs_sail     = rk4_step_vec(rs_sail,     vs_sail,     AoverM_sail,   Cd_sail,   DT, t_curr)

    if s % max(1, steps//10) == 0:
        print(f"Integrated loop progress {s}/{steps}")

print("Integrated propagation done in {:.1f}s".format(time.time()-t_start))

# final altitudes
final_alts_baseline = np.linalg.norm(rs_baseline, axis=1) - Re
final_alts_nudge    = np.linalg.norm(rs_nudge,    axis=1) - Re
final_alts_sail     = np.linalg.norm(rs_sail,     axis=1) - Re

# reentry checks
reentered_baseline = final_alts_baseline < REENTRY_ALT_KM
reentered_nudge    = final_alts_nudge    < REENTRY_ALT_KM
reentered_sail     = final_alts_sail     < REENTRY_ALT_KM

print(f"Integrated reentries: baseline={reentered_baseline.sum()}, "
      f"nudge={reentered_nudge.sum()}, sail={reentered_sail.sum()}")

# save CSVs
def save_fragments_csv(filename, mode, final_alts, reentered):
    with open(filename, "w", newline="") as f:
        w = csv.writer(f)
        if mode=="baseline":
            w.writerow(["frag_id","mass_kg","area_m2","A_over_m","dv_m_s","final_alt_km","reentered"])
            for i in range(N_FRAGMENTS):
                w.writerow([i, masses[i], areas[i], A_over_m[i], dv_m_s[i],
                            float(final_alts[i]), int(reentered[i])])
        elif mode=="nudge":
            w.writerow(["frag_id","mass_kg","dv_m_s","final_alt_km","reentered"])
            for i in range(N_FRAGMENTS):
                w.writerow([i, masses[i], dv_m_s[i], float(final_alts[i]), int(reentered[i])])
        elif mode=="sail":
            w.writerow(["frag_id","mass_kg","A_over_m","final_alt_km","reentered"])
            for i in range(N_FRAGMENTS):
                w.writerow([i, masses[i], A_over_m[i], float(final_alts[i]), int(reentered[i])])

save_fragments_csv("fragments_real_baseline_integrated.csv", "baseline",
                   final_alts_baseline, reentered_baseline)
save_fragments_csv("fragments_real_nudge_integrated.csv", "nudge",
                   final_alts_nudge, reentered_nudge)
save_fragments_csv("fragments_real_sail_integrated.csv", "sail",
                   final_alts_sail, reentered_sail)

print("Integrated CSVs saved: baseline, nudge, sail")

# -------------------------
# Plots (integrated results)
# -------------------------
# bar chart
labels = ["Baseline","Nudge","Sail"]
vals = [int(reentered_baseline.sum()), int(reentered_nudge.sum()), int(reentered_sail.sum())]
plt.figure(figsize=(6,4))
plt.bar(labels, vals)
plt.ylabel("Fragments reentered (count)")
plt.title(f"Integrated run: Reentries in {PROP_DAYS} days")
plt.tight_layout()
plt.savefig("mitigation_comparison_real_integrated.png", dpi=200)
plt.close()
print("Saved mitigation_comparison_real_integrated.png")

# 3D debris cloud (baseline final snapshot)
try:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, projection='3d')
    xyz = rs_baseline
    ax.scatter(xyz[:,0], xyz[:,1], xyz[:,2], s=1, alpha=0.6)
    u = np.linspace(0, 2*np.pi, 60); v = np.linspace(0, np.pi, 30)
    x = Re * np.outer(np.cos(u), np.sin(v))
    y = Re * np.outer(np.sin(u), np.sin(v))
    z = Re * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color='lightgray', alpha=0.2, linewidth=0)
    ax.set_title("Debris cloud baseline (final snapshot)")
    ax.set_xlabel("X (km)"); ax.set_ylabel("Y (km)"); ax.set_zlabel("Z (km)")
    plt.tight_layout()
    plt.savefig("debris_cloud_real.png", dpi=200)
    plt.close()
    print("Saved debris_cloud_real.png")
except Exception as e:
    print("3D scatter failed:", e)

# Save altitude-time array (baseline) and heatmap
np.save("fragment_altitude_time_real.npy", alts_time_baseline)
subset = min(200, N_FRAGMENTS)
plt.figure(figsize=(8,6))
# subsample time for readability (max ~500 columns)
subsample = max(1, steps//500)
plt.imshow(alts_time_baseline[:subset, ::subsample], aspect='auto', origin='lower', cmap='plasma',
           extent=[0, PROP_DAYS, 0, subset])
plt.colorbar(label="Altitude (km)")
plt.xlabel("Days since collision"); plt.ylabel("Fragment index (subset)")
plt.title("Fragment altitude vs time (subset) - baseline")
plt.tight_layout()
plt.savefig("fragment_altitude_time_real.png", dpi=200)
plt.close()
print("Saved fragment_altitude_time_real.png")

print("Phase4_real complete.")
