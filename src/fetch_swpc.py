#!/usr/bin/env python3
"""
Fetch SWPC JSON -> data/raw/
- Solar wind (1-min):   /json/rtsw/rtsw_wind_1m.json
- Magnetic field (1-min): /json/rtsw/rtsw_mag_1m.json
- Planetary Kp (1-min): /json/planetary_k_index_1m.json
- OVATION Aurora latest: /json/ovation_aurora_latest.json
"""
import pathlib, datetime as dt, requests

BASE = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
BASE.mkdir(parents=True, exist_ok=True)

ENDPOINTS = {
    "rtsw_wind_1m":  "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json",
    "rtsw_mag_1m":   "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json",
    "kp_1m":         "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json",
    "ovation_latest":"https://services.swpc.noaa.gov/json/ovation_aurora_latest.json",
}

def fetch_once(name, url):
    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out = BASE / f"{name}_{ts}.json"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    out.write_text(r.text)
    print("Saved", out)

if __name__ == "__main__":
    for k,u in ENDPOINTS.items():
        try:
            fetch_once(k,u)
        except Exception as e:
            print("Fetch error:", k, e)
