#!/usr/bin/env python3
"""
Final evaluation using REAL observations (not weak labels).

This script evaluates the trained model on observations.csv,
which contains ground truth from actual sky observations.
"""
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'

import pathlib, warnings, joblib, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    precision_recall_fscore_support, accuracy_score,
    confusion_matrix
)

BASE = pathlib.Path(__file__).resolve().parents[1]
OUT  = BASE / "data" / "clean"
MODEL_DIR = BASE / "models"
REPORT_DIR = BASE / "reports"
REPORT_DIR.mkdir(exist_ok=True)

def load_observations():
    """Load real observations"""
    obs_path = BASE / "data" / "observations.csv"
    
    if not obs_path.exists():
        raise FileNotFoundError(
            f"No observations file found at {obs_path}\n"
            "Run: python src/log_observation.py"
        )
    
    obs = pd.read_csv(obs_path)
    if obs.empty:
        raise ValueError("observations.csv is empty")
    
    print(f"Loaded {len(obs)} observations")
    print(f"  Positive (visible): {obs['y'].sum()}")
    print(f"  Negative (not visible): {len(obs) - obs['y'].sum()}")
    
    return obs

def load_features_for_observations(obs):
    """Load features aligned to observation times"""
    feats = pd.read_parquet(OUT / "features.parquet")
    feats.index = pd.to_datetime(feats.index, utc=True)
    
    # Parse observation times
    obs["start_utc"] = pd.to_datetime(obs["start_utc"], utc=True)
    
    # Round to nearest 5-min to match feature grid
    obs_times = obs["start_utc"].dt.round("5min")
    
    # Get features at these times
    X = feats.reindex(obs_times, method="nearest", tolerance=pd.Timedelta("10min"))
    y = obs["y"].values
    
    # Check for missing data
    missing = X.isna().all(axis=1)
    if missing.any():
        print(f"WARNING: {missing.sum()} observations have no matching features")
        X = X[~missing]
        y = y[~missing]
        obs = obs[~missing.values]
    
    return X, y, obs

def rule_baseline(X):
    """Simple rule-based baseline: Kp >= 5 AND Bz <= -5"""
    kp_ok = X.get("kp", pd.Series(0, index=X.index)) >= 5.0
    bz_ok = X.get("bz_earth", pd.Series(0, index=X.index)) <= -5.0
    night_ok = X.get("is_night", pd.Series(1, index=X.index)) == 1
    
    return (kp_ok & bz_ok & night_ok).astype(int).values

def report_metrics(name, y_true, y_prob, y_pred):
    """Compute and print metrics"""
    if len(np.unique(y_true)) < 2:
        print(f"[{name}] WARNING: Only one class in test set")
        return {}
    
    ap = average_precision_score(y_true, y_prob)
    roc = roc_auc_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    print(f"\n[{name}]")
    print(f"  PR-AUC:    {ap:.3f}")
    print(f"  ROC-AUC:   {roc:.3f}")
    print(f"  F1:        {f1:.3f}")
    print(f"  Precision: {p:.3f}")
    print(f"  Recall:    {r:.3f}")
    print(f"  Accuracy:  {acc:.3f}")
    print(f"  TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    
    return {
        "PR_AUC": float(ap),
        "ROC_AUC": float(roc),
        "F1": float(f1),
        "Precision": float(p),
        "Recall": float(r),
        "Accuracy": float(acc),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)
    }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("FINAL EVALUATION ON REAL OBSERVATIONS")
    print("="*60)
    
    # Load observations
    print("\n=== Loading Observations ===")
    obs = load_observations()
    
    # Load features
    print("\n=== Loading Features ===")
    X, y, obs = load_features_for_observations(obs)
    print(f"Feature shape: {X.shape}")
    
    if len(y) < 5:
        print("\n⚠️  WARNING: Very few observations. Results may not be reliable.")
    
    # Load model
    print("\n=== Loading Model ===")
    model_path = MODEL_DIR / "best_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model at {model_path}. Run train_models.py first.")
    
    bundle = joblib.load(model_path)
    model = bundle["model"]
    model_name = bundle["model_name"]
    
    print(f"Loaded: {model_name}")
    
    # Align features
    X = X[bundle["features"]]
    X = X.fillna(method="ffill", limit=2).fillna(method="bfill", limit=2)
    # Fill remaining NaNs with 0 or column mean to avoid crashes
    X = X.fillna(0)
    
    # Evaluate model
    print("\n=== Evaluating Model ===")
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    
    metrics_model = report_metrics(f"ML Model ({model_name})", y, y_prob, y_pred)
    
    # Evaluate baseline
    print("\n=== Evaluating Baseline ===")
    y_base = rule_baseline(X)
    metrics_base = report_metrics("Rule Baseline", y, y_base.astype(float), y_base)
    
    # Save results
    results = {
        "n_observations": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int(len(y) - y.sum()),
        "model": {
            "name": model_name,
            "metrics": metrics_model
        },
        "baseline": {
            "name": "Kp>=5 AND Bz<=-5 AND night",
            "metrics": metrics_base
        },
        "observations": obs[["start_utc", "y", "confidence", "cloud", "notes"]].to_dict(orient="records")
    }
    
    report_path = REPORT_DIR / "final_results.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✅ Saved results to {report_path}")
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)