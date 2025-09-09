import json
from skyfield.api import EarthSatellite, load, wgs84, utc
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np

# ======================================================
# 1) Load dataset with TLEs + space weather parameters
# ======================================================
with open("dataset_bundle.json", "r") as f:
    dataset = json.load(f)

tle_data = dataset["tle_data"]
space_weather = dataset["space_weather"]

print(f"Loaded {len(tle_data)} satellites from dataset_bundle.json")
print(f"Space Weather Keys: {list(space_weather.keys())}")

# ======================================================
# 2) Pick satellites:
#    - HST (Hubble, ~550 km → feels drag)
#    - LAGEOS 1 (~5900 km → drag negligible)
# ======================================================
sample_sats = [s for s in tle_data if "HST" in s or "LAGEOS 1" in s]
if len(sample_sats) < 2:
    sample_sats = tle_data[:2]  # fallback if missing

print("\nSelected Satellites:")
for s in sample_sats:
    print(" -", s)

# ======================================================
# 3) Load live TLEs from CelesTrak (so they’re up to date)
# ======================================================
ts = load.timescale()
stations_url = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'
satellites = load.tle_file(stations_url)
sat_dict = {sat.name: sat for sat in satellites}

selected = []
for s in sample_sats:
    sat_name = s.split(" catalog")[0]  # keep only name
    if sat_name in sat_dict:
        selected.append(sat_dict[sat_name])

if not selected:
    raise ValueError("❌ No matching satellites found in current TLE set")

# ======================================================
# 4) Simple drag model
# ======================================================
def drag_decay_factor(alt_km, flux, kp):
    """
    Approximate how much drag increases with Solar Flux + Kp.
    
    - base_density: reference atmospheric density at ~400 km
    - flux_scale: higher solar radiation → hotter atmosphere → expands upward
    - kp_scale: geomagnetic storms (Kp index) stir up atmosphere
    - alt_scale: exponential falloff, drag only matters <1000 km
    """
    base_density = 1e-12
    flux_scale = (flux - 70) / 100.0
    kp_scale = kp / 9.0
    alt_scale = np.exp(-(alt_km - 400) / 50.0) if alt_km < 1000 else 0
    return base_density * (1 + flux_scale + kp_scale) * alt_scale

# ======================================================
# 5) Plot ground tracks with & without drag
# ======================================================
fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_title("Satellite Ground Tracks (With vs Without Drag)", fontsize=14)

# Add map features
ax.add_feature(cfeature.LAND, facecolor='lightgray')
ax.add_feature(cfeature.OCEAN, facecolor='lightblue')
ax.add_feature(cfeature.BORDERS, linestyle='--', alpha=0.5)
ax.add_feature(cfeature.COASTLINE)

colors = ["r", "b"]       # solid → no drag
drag_colors = ["g", "c"]  # dashed → with drag

# Use latest space weather values
latest_flux = space_weather["solar_flux"][-1]["flux"]
latest_kp = space_weather["kp_index"][-1]["kp_index"]

print(f"\n☀️ Using Solar Flux={latest_flux}, Kp={latest_kp} for drag adjustment")

# Store decay estimates
decay_report = {}

for idx, sat in enumerate(selected):
    lats, lons = [], []
    lats_drag, lons_drag = [], []

    # Start time → timezone aware
    t0 = datetime.now(utc)

    # Approx altitude (distance from Earth center - radius Earth)
    alt_km = sat.at(ts.utc(t0)).distance().km - 6371.0

    # Compute drag effect for this satellite
    drag_factor = drag_decay_factor(alt_km, latest_flux, latest_kp)

    for minute in range(0, 24 * 60, 5):  # propagate every 5 min for 24h
        # --- No drag propagation ---
        t = ts.utc(t0 + timedelta(minutes=minute))
        geocentric = sat.at(t)
        subpoint = wgs84.subpoint(geocentric)
        lats.append(subpoint.latitude.degrees)
        lons.append(subpoint.longitude.degrees)

        # --- With drag propagation (simplified) ---
        alt_loss = drag_factor * (minute / 1440.0) * 100
        decayed_alt = max(200, alt_km - alt_loss)  # clamp ≥200 km
        lon_drift = -alt_loss * 0.05  # westward shift

        lats_drag.append(subpoint.latitude.degrees)
        lons_drag.append(subpoint.longitude.degrees + lon_drift)

    # Plot both tracks
    ax.plot(lons, lats, colors[idx], label=f"{sat.name} (No Drag)", transform=ccrs.Geodetic())
    ax.plot(lons_drag, lats_drag, drag_colors[idx], linestyle="--",
            label=f"{sat.name} (With Drag)", transform=ccrs.Geodetic())

    # Estimate daily decay in altitude
    daily_decay_m = drag_factor * 1000  # scale factor → meters/day
    decay_report[sat.name] = (alt_km, daily_decay_m)

ax.legend()
plt.show()

# ======================================================
# 6) Print results
# ======================================================
print("\n📡 Latest Space Weather Context:")
print("Kp Index:", space_weather["kp_index"][-1])
print("Solar Flux:", space_weather["solar_flux"][-1])

print("\n📉 Estimated Daily Orbit Decay:")
for sat_name, (alt_km, decay_m) in decay_report.items():
    print(f" - {sat_name}: Altitude ~{alt_km:.0f} km → loses ~{decay_m:.2f} m/day")