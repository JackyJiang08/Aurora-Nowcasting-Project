#!/usr/bin/env python3
"""
Train models on weak labels, validate, and save best model.
"""
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'

import pathlib, warnings, joblib
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    precision_recall_fscore_support, accuracy_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
# Enable experimental HistGradientBoostingClassifier for sklearn < 1.0
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

BASE = pathlib.Path(__file__).resolve().parents[1]
OUT  = BASE / "data" / "clean"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

def load_data(label_csv):
    """Load features and labels"""
    feats = pd.read_parquet(OUT / "features.parquet")
    feats.index = pd.to_datetime(feats.index, utc=True)
    
    labels = pd.read_csv(OUT / label_csv)
    labels["start_utc"] = pd.to_datetime(labels["start_utc"], utc=True)
    y = labels.set_index("start_utc")["y"]
    
    # Join features and labels
    df = feats.join(y, how="inner")
    X = df.drop(columns=["y"])
    y = df["y"].astype(int)
    
    # Drop all-NA columns
    X = X.dropna(axis=1, how="all")
    
    # Fill NA (limited)
    X = X.fillna(method="ffill", limit=2).fillna(method="bfill", limit=2)
    
    # Drop any remaining NA rows
    mask = X.isna().any(axis=1)
    if mask.sum() > 0:
        print(f"  WARNING: Dropping {mask.sum()} rows with NA values")
        X = X[~mask]
        y = y[~mask]
    
    print(f"  Shape: {X.shape}, Positive: {y.sum()}/{len(y)} ({100*y.mean():.1f}%)")
    
    return X, y

def report_metrics(name, y_true, y_prob, y_pred):
    """Print evaluation metrics"""
    ap = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    roc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    f1 = f1_score(y_true, y_pred, zero_division=0)
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    
    print(f"[{name:3s}] AP={ap:.3f} ROC={roc:.3f} F1={f1:.3f} P={p:.3f} R={r:.3f} Acc={acc:.3f}")
    return ap

if __name__ == "__main__":
    print("\n=== Loading Data ===")
    print("Train:")
    Xtr, ytr = load_data("labels_train.csv")
    print("Validation:")
    Xval, yval = load_data("labels_val.csv")
    
    if len(np.unique(ytr)) < 2:
        raise RuntimeError("Training set has only one class. Adjust --kp_min or --bz_max.")
    
    print("\n=== Training Models ===\n")
    
    best_model = None
    best_name = None
    best_ap = -1.0
    
    # 1. Logistic Regression
    # print("Training Logistic Regression...")
    # lr = Pipeline([
    #     ("scaler", StandardScaler(with_mean=False)),
    #     ("clf", LogisticRegression(
    #         C=1.0,
    #         class_weight="balanced",
    #         max_iter=300,
    #         random_state=42
    #     ))
    # ])
    # lr.fit(Xtr, ytr)
    # prob = lr.predict_proba(Xval)[:, 1]
    # pred = (prob >= 0.5).astype(int)
    # ap = report_metrics("LR", yval, prob, pred)
    # 
    # if ap > best_ap:
    #     best_ap, best_model, best_name = ap, lr, "LR"
    
    # 2. Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
    rf.fit(Xtr, ytr)
    prob = rf.predict_proba(Xval)[:, 1]
    pred = rf.predict(Xval)
    ap = report_metrics("RF", yval, prob, pred)
    
    if ap > best_ap:
        best_ap, best_model, best_name = ap, rf, "RF"
    
    # 3. Histogram Gradient Boosting
    # print("\nTraining Histogram Gradient Boosting...")
    # hgb = HistGradientBoostingClassifier(
    #     max_depth=5,
    #     learning_rate=0.1,
    #     max_iter=300,
    #     random_state=42
    # )
    # hgb.fit(Xtr, ytr)
    # prob = hgb.predict_proba(Xval)[:, 1]
    # pred = hgb.predict(Xval)
    # ap = report_metrics("HGB", yval, prob, pred)
    # 
    # if ap > best_ap:
    #     best_ap, best_model, best_name = ap, hgb, "HGB"
    
    from sklearn.model_selection import learning_curve
    import matplotlib.pyplot as plt

    # Learning Curve
    print("\n=== Generating Learning Curve ===")
    train_sizes = np.linspace(0.1, 1.0, 5)
    train_sizes_abs, train_scores, val_scores = learning_curve(
        rf, Xtr, ytr, train_sizes=train_sizes, cv=3, scoring='accuracy', n_jobs=-1
    )
    
    mean_train = np.mean(train_scores, axis=1)
    mean_val = np.mean(val_scores, axis=1)
    
    print("\nTraining Progress (Accuracy):")
    print("Size\tTrain\tValidation")
    for s, t, v in zip(train_sizes_abs, mean_train, mean_val):
        print(f"{s}\t{t:.3f}\t{v:.3f}")
        
    # Save best model
    print(f"\n=== Best Model: {best_name} (AP={best_ap:.3f}) ===")
    
    model_path = MODEL_DIR / "best_model.pkl"
    joblib.dump({
        "model": best_model,
        "model_name": best_name,
        "features": list(Xtr.columns),
        "val_ap": best_ap,
        "learning_curve": {
            "sizes": train_sizes_abs,
            "train_scores": mean_train,
            "val_scores": mean_val
        }
    }, model_path)
    
    print(f"\n✅ Saved model to {model_path}")