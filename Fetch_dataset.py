import os
import requests
import json
from skyfield.api import Loader

# File names
TLE_FILE = "tle_data.txt"
BUNDLE_FILE = "dataset_bundle.json"

# Create loader for caching
load = Loader('./tle_cache')

# -----------------------------
# Part 1: Fetch or Load TLE data
# -----------------------------
stations_url = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'

tle_data = []
if not os.path.exists(TLE_FILE):
    satellites = load.tle_file(stations_url, reload=True)
    for sat in satellites:
        tle_data.append(str(sat))
    with open(TLE_FILE, "w") as f:
        f.write("\n".join(tle_data))
    print("✅ TLE data downloaded & saved")
else:
    with open(TLE_FILE, "r") as f:
        tle_data = f.read().splitlines()
    print("📂 Using cached TLE data")

# -----------------------------
# Part 2: Fetch or Load NOAA Space Weather data
# -----------------------------
NOAA_KP_URL = "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json"  # updated URL
NOAA_SOLAR_URL = "https://services.swpc.noaa.gov/json/f107_cm_flux.json"

space_weather = {}

try:
    kp_data = requests.get(NOAA_KP_URL).json()
    space_weather["kp_index"] = kp_data[-10:]
except Exception as e:
    print("⚠️ Kp index fetch failed:", e)

try:
    solar_data = requests.get(NOAA_SOLAR_URL).json()
    space_weather["solar_flux"] = solar_data[-10:]
except Exception as e:
    print("⚠️ Solar flux fetch failed:", e)

# -----------------------------
# Part 3: Save Combined Dataset
# -----------------------------
bundle = {
    "tle_data": tle_data[:50],  # save first 50 for debugging (avoid huge files)
    "space_weather": space_weather
}

with open(BUNDLE_FILE, "w") as f:
    json.dump(bundle, f, indent=4)

print(f"📁 Combined dataset saved to {BUNDLE_FILE}")
