#!/usr/bin/env python3
"""
Build 5-min aligned features for aurora nowcasting (NO OVATION LEAK).

IMPORTANT: We do NOT use OVATION probability as a feature because:
1. It would be data leakage (using the answer to predict the answer)
2. The whole point is to predict what OVATION predicts using only solar wind/IMF data

Inputs (data/raw/):
  - kp_1m_*.json          -> Kp index
  - rtsw_mag_1m_*.json    -> Bz (magnetic field)
  - rtsw_wind_1m_*.json   -> Vx (solar wind speed)
  - ovation_latest_*.json -> NOT USED as features (only for weak labeling)

Output:
  - data/clean/features.parquet (DatetimeIndex in UTC, 5-min grid)
"""


import json, glob, pathlib, argparse
import numpy as np
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parents[1]
RAW  = BASE / "data" / "raw"
OUT  = BASE / "data" / "clean"
OUT.mkdir(parents=True, exist_ok=True)

def _read_jsons(pattern: str):
    """Read NOAA JSON format: [[headers], [row1], [row2], ...]"""
    files = sorted(glob.glob(str(RAW / pattern)))
    if not files:
        return pd.DataFrame()
    
    all_dfs = []
    for fp in files:
        try:
            with open(fp) as f:
                data = json.load(f)
            
            # Handle list of lists format (NOAA historical)
            if isinstance(data, list) and len(data) > 1:
                if isinstance(data[0], list):
                    # First row is headers
                    headers = data[0]
                    rows = data[1:]
                    df = pd.DataFrame(rows, columns=headers)
                    all_dfs.append(df)
                elif isinstance(data[0], dict):
                    # Already dict format (realtime API)
                    df = pd.DataFrame(data)
                    all_dfs.append(df)
            
            # Handle dict with "data" key
            elif isinstance(data, dict) and "data" in data:
                rows = data["data"]
                if isinstance(rows, list) and rows:
                    if isinstance(rows[0], list):
                        headers = rows[0]
                        df = pd.DataFrame(rows[1:], columns=headers)
                        all_dfs.append(df)
                    elif isinstance(rows[0], dict):
                        df = pd.DataFrame(rows)
                        all_dfs.append(df)
        
        except Exception as e:
            print(f"  Warning: Could not read {fp}: {e}")
            continue
    
    if not all_dfs:
        return pd.DataFrame()
    
    return pd.concat(all_dfs, ignore_index=True)

def _read_kp():
    """Read Kp index"""
    df = _read_jsons("kp_*.json")
    if df.empty:
        return pd.DataFrame()
    
    # Find Kp column
    kp = None
    for field in ["Kp", "kp", "kp_index", "estimated_kp"]:
        if field in df.columns:
            kp = pd.to_numeric(df[field], errors="coerce")
            break
    
    if kp is None:
        print(f"  Warning: No Kp column found. Available: {list(df.columns)}")
        return pd.DataFrame()
    
    # Find time column
    t = None
    for field in ["time_tag", "time", "timestamp"]:
        if field in df.columns:
            t = pd.to_datetime(df[field], utc=True, errors="coerce")
            break
    
    if t is None:
        print(f"  Warning: No time column found. Available: {list(df.columns)}")
        return pd.DataFrame()
    
    
    result = pd.DataFrame({"kp": kp.values}, index=t)
    return result.dropna().sort_index()

def _read_mag():
    """Read magnetic field (Bz)"""
    df = _read_jsons("rtsw_mag_*.json")
    if df.empty:
        return pd.DataFrame()
    
    # Find Bz column
    bz = None
    for field in ["bz_gsm", "Bz", "bz", "bt_gsm"]:
        if field in df.columns:
            bz = pd.to_numeric(df[field], errors="coerce")
            break
    
    if bz is None:
        print(f"  Warning: No Bz column found. Available: {list(df.columns)}")
        return pd.DataFrame()
    
    # Find time column
    t = None
    for field in ["time_tag", "time", "timestamp"]:
        if field in df.columns:
            t = pd.to_datetime(df[field], utc=True, errors="coerce")
            break
    
    if t is None:
        return pd.DataFrame()
    
    result = pd.DataFrame({"bz_earth": bz.values}, index=t)
    return result.dropna().sort_index()

def _read_wind():
    """Read solar wind speed"""
    df = _read_jsons("rtsw_wind_*.json")
    if df.empty:
        return pd.DataFrame()
    
    # Find speed column
    vx = None
    for field in ["speed", "proton_speed", "Vx", "vx_kms"]:
        if field in df.columns:
            vx = pd.to_numeric(df[field], errors="coerce")
            break
    
    if vx is None:
        print(f"  Warning: No speed column found. Available: {list(df.columns)}")
        return pd.DataFrame()
    
    # Find time column
    t = None
    for field in ["time_tag", "time", "timestamp"]:
        if field in df.columns:
            t = pd.to_datetime(df[field], utc=True, errors="coerce")
            break
    
    if t is None:
        return pd.DataFrame()
    
    result = pd.DataFrame({"vx_kms": vx.values}, index=t)
    return result.dropna().sort_index()

def build(step_min=5, tz="America/Chicago"):
    """Build features"""
    
    print("Reading raw data...")
    kp  = _read_kp()
    mag = _read_mag()
    wnd = _read_wind()
    
    print(f"  Kp points:  {len(kp)}")
    print(f"  Bz points:  {len(mag)}")
    print(f"  Vx points:  {len(wnd)}")
    
    if kp.empty and mag.empty and wnd.empty:
        raise RuntimeError("No usable raw files found in data/raw/.")
    
    # Combine
    df = pd.concat([kp, mag, wnd], axis=1).sort_index()
    if df.empty:
        raise RuntimeError("No data after combining sources.")
    
    print(f"Combined 1-min data: {len(df)} rows")
    
    # Resample to 5-min
    df5 = df.resample(f"{step_min}min").mean()
    print(f"Resampled to {step_min}-min: {len(df5)} rows")
    
    # Feature engineering
    feats = df5.copy()
    
    # Lags and rolling stats
    for col in ["kp", "bz_earth", "vx_kms"]:
        if col not in feats.columns:
            continue
        feats[f"{col}_lag1"] = feats[col].shift(1)
        feats[f"{col}_lag2"] = feats[col].shift(2)
        feats[f"{col}_lag3"] = feats[col].shift(3)
        feats[f"{col}_roll_mean6"] = feats[col].rolling(6, min_periods=1).mean()
        feats[f"{col}_roll_min6"]  = feats[col].rolling(6, min_periods=1).min()
        feats[f"{col}_roll_max6"]  = feats[col].rolling(6, min_periods=1).max()
        feats[f"{col}_roll_std6"]  = feats[col].rolling(6, min_periods=1).std()
    
    # Derived features
    if "bz_earth" in feats.columns and "vx_kms" in feats.columns:
        feats["ey"] = -feats["vx_kms"] * feats["bz_earth"] / 1000.0
        feats["ey_roll_mean6"] = feats["ey"].rolling(6, min_periods=1).mean()
    
    # Time encoding
    local = feats.index.tz_convert(tz)
    feats["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feats["is_night"] = ((local.hour >= 18) | (local.hour < 6)).astype(int)
    
    # Clean
    feats = feats.dropna(how="all")
    feats = feats.ffill(limit=3)
    
    # Save
    out_path = OUT / "features.parquet"
    feats.to_parquet(out_path)
    
    print(f"\n✅ Saved {out_path}")
    print(f"   Rows: {len(feats)}")
    print(f"   Cols: {feats.shape[1]}")
    print(f"   Time range: {feats.index.min()} to {feats.index.max()}")
    print(f"\n⚠️  OVATION is NOT included as a feature to avoid data leakage.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--tz", type=str, default="America/Chicago")
    args = ap.parse_args()
    
    build(args.step, args.tz)