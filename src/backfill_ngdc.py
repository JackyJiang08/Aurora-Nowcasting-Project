import requests
import re
import os
import xarray as xr
import pandas as pd
import json
import time
import argparse
from datetime import datetime, timedelta
import numpy as np

# Config
DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

NGDC_BASE = "https://www.ngdc.noaa.gov/dscovr/data/2025"
GFZ_BASE = "https://kp.gfz.de/app/json"

def fetch_kp(date_str):
    """Fetch Kp from GFZ for a specific date (YYYY-MM-DD)."""
    # GFZ API: start=2025-01-01T00:00:00Z&end=2025-01-01T23:59:59Z
    start = f"{date_str}T00:00:00Z"
    end = f"{date_str}T23:59:59Z"
    url = f"{GFZ_BASE}/?start={start}&end={end}&index=Kp"
    
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        
        # Format for align_features.py: [["time_tag", "Kp"], [t, val], ...]
        # GFZ returns: {"datetime": [...], "Kp": [...]}
        if "datetime" in data and "Kp" in data:
            rows = [["time_tag", "Kp"]]
            for dt, val in zip(data["datetime"], data["Kp"]):
                # Convert 2025-01-01T00:00:00Z to 2025-01-01 00:00:00.000
                dt_clean = dt.replace("T", " ").replace("Z", ".000")
                rows.append([dt_clean, str(val)])
            return rows
    except Exception as e:
        print(f"  [Kp] Error fetching {date_str}: {e}")
    
    return None

def fetch_ngdc_file(url, local_name):
    """Download file if not exists."""
    path = os.path.join(DATA_DIR, local_name)
    if os.path.exists(path):
        return path
        
    print(f"  Downloading {local_name}...")
    try:
        r = requests.get(url, stream=True, timeout=30)
        r.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return path
    except Exception as e:
        print(f"  Error downloading {url}: {e}")
        if os.path.exists(path):
            os.remove(path)
        return None

def process_nc_to_json(nc_path, file_type):
    """Convert NetCDF to JSON format expected by align_features.py."""
    try:
        ds = xr.open_dataset(nc_path)
        df = ds.to_dataframe().reset_index()
        
        # Filter for converting time to string format
        # 2025-01-01 00:00:00
        df["time_tag"] = df["time"].dt.strftime("%Y-%m-%d %H:%M:%S.000")
        
        if file_type == "mag":
            # Needed: time_tag, bz_gsm, bt (align_features uses bz_gsm)
            # Check variable names
            cols = ["time_tag"]
            if "bz_gsm" in df.columns: cols.append("bz_gsm")
            if "bt" in df.columns: cols.append("bt")
            # Also keep others if useful? align_features mostly uses bz_gsm
            
            # Format: list of lists
            # Header
            out_data = [cols]
            # Rows
            # Replace NaN with None (which becomes null in JSON) or string "NaN"
            # align_features uses pd.to_numeric(..., errors='coerce'), so strings are fine.
            
            for _, row in df[cols].iterrows():
                r = []
                for c in cols:
                    val = row[c]
                    if pd.isna(val):
                        r.append(None)
                    else:
                        r.append(str(val))
                out_data.append(r)
            return out_data
            
        elif file_type == "wind":
            # Needed: time_tag, speed (proton_speed), density, temperature
            # align_features checks: ["speed", "proton_speed", "Vx", "vx_kms"]
            cols = ["time_tag"]
            
            # Map NC vars to expected output names if needed, or just use NC names
            # NC has: proton_speed, proton_density, proton_temperature
            
            target_cols = []
            if "proton_speed" in df.columns: target_cols.append("proton_speed")
            if "proton_density" in df.columns: target_cols.append("proton_density")
            if "proton_temperature" in df.columns: target_cols.append("proton_temperature")
            
            final_cols = ["time_tag"] + target_cols
            out_data = [final_cols]
            
            for _, row in df[final_cols].iterrows():
                r = []
                for c in final_cols:
                    val = row[c]
                    if pd.isna(val):
                        r.append(None)
                    else:
                        r.append(str(val))
                out_data.append(r)
            return out_data
            
    except Exception as e:
        print(f"  Error processing {nc_path}: {e}")
        return None

def get_month_listing(year, month):
    url = f"{NGDC_BASE}/{month:02d}/"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            return []
        return r.text
    except:
        return ""

def run(start_date, end_date):
    current = start_date
    
    # Cache month listings
    month_cache = {}
    
    while current <= end_date:
        date_str = current.strftime("%Y-%m-%d")
        ymd_compact = current.strftime("%Y%m%d")
        print(f"Processing {date_str}...")
        
        # 1. Fetch Kp
        kp_data = fetch_kp(date_str)
        if kp_data:
            with open(os.path.join(DATA_DIR, f"kp_1m_{ymd_compact}T235950Z.json"), "w") as f:
                json.dump(kp_data, f)
        
        # 2. Fetch Mag/Wind from NGDC
        year = current.year
        month = current.month
        if month not in month_cache:
            print(f"  Fetching listing for {year}-{month:02d}...")
            month_cache[month] = get_month_listing(year, month)
            
        html = month_cache[month]
        
        # Regex to find files for this day
        # Pattern: oe_m1m_dscovr_s20250101000000_e20250101235959_p...nc.gz
        # Note: sometimes 's' and 'e' times might differ slightly? Usually daily files align with 000000-235959
        
        # Find Mag
        mag_match = re.search(f'href="(oe_m1m_dscovr_s{ymd_compact}000000_e{ymd_compact}235959_p[^"]+\.nc\.gz)"', html)
        if mag_match:
            fname = mag_match.group(1)
            url = f"{NGDC_BASE}/{month:02d}/{fname}"
            nc_path = fetch_ngdc_file(url, fname)
            if nc_path:
                json_data = process_nc_to_json(nc_path, "mag")
                if json_data:
                    with open(os.path.join(DATA_DIR, f"rtsw_mag_1m_{ymd_compact}T235950Z.json"), "w") as f:
                        json.dump(json_data, f)
                os.remove(nc_path) # Cleanup NC file to save space
        else:
            print(f"  [Mag] No file found for {ymd_compact}")

        # Find Wind (Flux)
        flux_match = re.search(f'href="(oe_f1m_dscovr_s{ymd_compact}000000_e{ymd_compact}235959_p[^"]+\.nc\.gz)"', html)
        if flux_match:
            fname = flux_match.group(1)
            url = f"{NGDC_BASE}/{month:02d}/{fname}"
            nc_path = fetch_ngdc_file(url, fname)
            if nc_path:
                json_data = process_nc_to_json(nc_path, "wind")
                if json_data:
                    with open(os.path.join(DATA_DIR, f"rtsw_wind_1m_{ymd_compact}T235950Z.json"), "w") as f:
                        json.dump(json_data, f)
                os.remove(nc_path)
        else:
            print(f"  [Wind] No file found for {ymd_compact}")

        current += timedelta(days=1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2025-10-31")
    args = parser.parse_args()
    
    s = datetime.strptime(args.start, "%Y-%m-%d")
    e = datetime.strptime(args.end, "%Y-%m-%d")
    
    run(s, e)

