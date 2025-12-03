#!/usr/bin/env python3
"""
Generate WEAK labels for train/validation using physics-based rules.
These are NOT ground truth - just heuristics for training.

Rule: y=1 if (night) AND (Kp >= threshold) AND (Bz < threshold)

Output:
  - data/clean/labels_train.csv
  - data/clean/labels_val.csv
"""

import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'  # Fix Intel MKL warning

import pathlib, argparse
import numpy as np
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parents[1]
OUT  = BASE / "data" / "clean"
OUT.mkdir(parents=True, exist_ok=True)

def _load_feats():
    """Load feature table"""
    f = pd.read_parquet(OUT / "features.parquet")
    f.index = pd.to_datetime(f.index, utc=True)
    return f

def _make_labels(start_iso, end_iso, kp_min, bz_max, require_night):
    """Generate weak labels for a time range using rules"""
    
    f = _load_feats()
    
    # Filter time range
    mask = (f.index >= pd.Timestamp(start_iso, tz="UTC")) & \
           (f.index < pd.Timestamp(end_iso, tz="UTC"))
    X = f[mask].copy()
    
    if X.empty:
        return pd.DataFrame(columns=["start_utc", "end_utc", "y", "src"])
    
    # Initialize labels as 0
    y = pd.Series(0, index=X.index, dtype=int)
    
    # Condition 1: Kp >= threshold
    kp_col = "kp" if "kp" in X.columns else None
    if kp_col:
        cond_kp = (X[kp_col] >= kp_min)
    else:
        print("WARNING: No Kp column found")
        cond_kp = pd.Series(False, index=X.index)
    
    # Condition 2: Bz < threshold (southward)
    bz_col = "bz_earth" if "bz_earth" in X.columns else None
    if bz_col:
        cond_bz = (X[bz_col] <= bz_max)
    else:
        print("WARNING: No Bz column found")
        cond_bz = pd.Series(False, index=X.index)
    
    # Condition 3: Night time
    if require_night and "is_night" in X.columns:
        cond_night = (X["is_night"] == 1)
    else:
        cond_night = pd.Series(True, index=X.index)
    
    # Apply rule: all conditions must be true
    y[cond_kp & cond_bz & cond_night] = 1
    
    # Create output dataframe
    df = pd.DataFrame({
        "start_utc": X.index,
        "end_utc": X.index + pd.Timedelta(minutes=5),
        "y": y.values,
        "src": "weak_rule"
    })
    
    pos_count = df["y"].sum()
    total = len(df)
    print(f"  Range: {start_iso} to {end_iso}")
    print(f"  Total: {total}, Positive: {pos_count} ({100*pos_count/total:.1f}%)")
    
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_start", required=True, help="YYYY-MM-DDTHH:MM")
    ap.add_argument("--train_end", required=True, help="YYYY-MM-DDTHH:MM")
    ap.add_argument("--val_start", required=True, help="YYYY-MM-DDTHH:MM")
    ap.add_argument("--val_end", required=True, help="YYYY-MM-DDTHH:MM")
    ap.add_argument("--kp_min", type=float, default=5.0)
    ap.add_argument("--bz_max", type=float, default=-5.0)
    ap.add_argument("--require_night", action="store_true")
    args = ap.parse_args()
    
    print("\n=== Generating WEAK labels for training ===")
    print(f"Rule: Kp >= {args.kp_min} AND Bz <= {args.bz_max} nT")
    if args.require_night:
        print("      AND night time (18:00-06:00 local)")
    print()
    
    print("Train set:")
    train = _make_labels(
        args.train_start, args.train_end,
        args.kp_min, args.bz_max, args.require_night
    )
    
    print("\nValidation set:")
    val = _make_labels(
        args.val_start, args.val_end,
        args.kp_min, args.bz_max, args.require_night
    )
    
    # Save
    train.to_csv(OUT / "labels_train.csv", index=False)
    val.to_csv(OUT / "labels_val.csv", index=False)
    
    print(f"\n✅ Saved:")
    print(f"   {OUT / 'labels_train.csv'}")
    print(f"   {OUT / 'labels_val.csv'}")
    print(f"\n⚠️  These are WEAK labels for training only!")
    print(f"   Final evaluation will use real observations from observations.csv")