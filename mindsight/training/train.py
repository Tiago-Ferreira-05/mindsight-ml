"""
train.py
--------
Trains Random Forest and SVM classifiers on the WESAD feature matrix
produced by preprocessing.py.

Strategy:
  - Leave-One-Subject-Out (LOSO) cross-validation → honest estimate of
    generalisation to unseen users
  - class_weight='balanced' to handle stress/non-stress imbalance
  - GridSearchCV for hyperparameter tuning (inner loop, per fold)
  - Final models retrained on ALL data after LOSO evaluation
  - Saves: models/rf_model.pkl, models/svm_model.pkl, models/scaler.pkl
           results/metrics.json, results/loso_results.csv

Usage:
    python -m mindsight.training.train data/processed/wesad_features.npz
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from joblib import dump
from collections import defaultdict

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

# ── Output directories ────────────────────────────────────────────────────────
MODELS_DIR  = "models"
RESULTS_DIR = "results"

# ── Hyperparameter grids ──────────────────────────────────────────────────────
RF_PARAM_GRID = {
    "clf__n_estimators":      [100, 200],
    "clf__max_depth":         [None, 10, 20],
    "clf__min_samples_split": [2, 5],
    "clf__max_features":      ["sqrt", "log2"],
}

SVM_PARAM_GRID = {
    "clf__C":     [0.1, 1.0, 10.0],
    "clf__gamma": ["scale", "auto"],
}


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(npz_path: str):
    """Load the .npz produced by preprocessing.py."""
    data = np.load(npz_path, allow_pickle=True)
    X            = data["X"].astype(np.float32)
    y            = data["y"].astype(np.int8)
    feature_names = list(data["feature_names"])
    subject_ids  = data["subject_ids"]
    print(f"Loaded: {X.shape[0]} windows × {X.shape[1]} features")
    print(f"  Stress: {y.sum()}  |  Non-stress: {(y==0).sum()}")
    print(f"  Subjects: {sorted(set(subject_ids))}\n")
    return X, y, feature_names, subject_ids


# ─────────────────────────────────────────────────────────────────────────────
# 2.  LEAVE-ONE-SUBJECT-OUT EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def loso_evaluate(X, y, subject_ids, model_name: str, pipeline, param_grid: dict):
    """
    LOSO cross-validation with inner GridSearchCV for hyperparameter tuning.
    Returns per-subject results and aggregate metrics.
    """
    subjects   = sorted(set(subject_ids))
    inner_cv   = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    per_subject = []
    all_true, all_pred, all_prob = [], [], []

    print(f"── {model_name}  LOSO evaluation ({len(subjects)} folds) ──")

    for test_subj in subjects:
        train_mask = subject_ids != test_subj
        test_mask  = subject_ids == test_subj

        X_train, y_train = X[train_mask], y[train_mask]
        X_test,  y_test  = X[test_mask],  y[test_mask]

        # Skip if test subject has only one class (can't compute AUC)
        if len(set(y_test)) < 2:
            print(f"  {test_subj}: skipped (single class in test set)")
            continue

        # Inner CV for hyperparameter search
        search = GridSearchCV(
            pipeline, param_grid,
            cv=inner_cv,
            scoring="f1",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_ # The choice is made based on the F1 score

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        subj_f1        = f1_score(y_test, y_pred, zero_division=0)
        subj_auc       = roc_auc_score(y_test, y_prob)
        subj_precision = precision_score(y_test, y_pred, zero_division=0)
        subj_recall    = recall_score(y_test, y_pred, zero_division=0)

        per_subject.append({
            "subject":    test_subj,
            "model":      model_name,
            "f1":         round(subj_f1, 4),
            "roc_auc":    round(subj_auc, 4),
            "precision":  round(subj_precision, 4),
            "recall":     round(subj_recall, 4),
            "n_test":     int(len(y_test)),
            "best_params": str(search.best_params_),
        })

        all_true.extend(y_test)
        all_pred.extend(y_pred)
        all_prob.extend(y_prob)

        print(f"  {test_subj}: F1={subj_f1:.3f}  AUC={subj_auc:.3f}  "
              f"P={subj_precision:.3f}  R={subj_recall:.3f}  "
              f"(best: {search.best_params_})")

    # Aggregate
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    all_prob = np.array(all_prob)

    aggregate = {
        "model":     model_name,
        "f1_macro":  round(float(f1_score(all_true, all_pred, average="macro")), 4),
        "f1_stress": round(float(f1_score(all_true, all_pred, pos_label=1)), 4),
        "roc_auc":   round(float(roc_auc_score(all_true, all_prob)), 4),
        "precision": round(float(precision_score(all_true, all_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(all_true, all_pred)), 4),
        "accuracy":  round(float(accuracy_score(all_true, all_pred)), 4),
        "confusion_matrix": confusion_matrix(all_true, all_pred).tolist(),
    }

    print(f"\n  → Aggregate  F1(stress)={aggregate['f1_stress']:.3f}  "
          f"AUC={aggregate['roc_auc']:.3f}  "
          f"Precision={aggregate['precision']:.3f}  "
          f"Recall={aggregate['recall']:.3f}\n")

    return per_subject, aggregate


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FINAL MODEL  (retrain on ALL data with best-performing params)
# ─────────────────────────────────────────────────────────────────────────────

def train_final_model(X, y, model_name: str, pipeline, param_grid: dict):
    """
    Retrain on the full dataset using GridSearchCV (stratified k-fold).
    Returns the fitted pipeline and best params.
    """
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search   = GridSearchCV(
        pipeline, param_grid,
        cv=inner_cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    print(f"  {model_name} final best params: {search.best_params_}")
    return search.best_estimator_, search.best_params_


# ─────────────────────────────────────────────────────────────────────────────
# 4.  FEATURE IMPORTANCE  (RF only)
# ─────────────────────────────────────────────────────────────────────────────

def print_feature_importance(pipeline, feature_names: list, top_n: int = 10):
    """Print top-N features from the Random Forest."""
    rf = pipeline.named_steps["clf"]
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    print(f"\n  Top-{top_n} features (Random Forest):")
    for rank, idx in enumerate(indices, 1):
        print(f"    {rank:2d}. {feature_names[idx]:25s}  {importances[idx]:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(npz_path: str):
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    X, y, feature_names, subject_ids = load_dataset(npz_path)

    # ── Build pipelines ───────────────────────────────────────────────────────
    #  StandardScaler is fit inside each fold to prevent data leakage

    rf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=42,
                probability=False),
            cv=3,
            method="sigmoid",
        )),
    ])

    # SVM param grid must reference the inner estimator
    svm_param_grid = {
        "clf__estimator__C":     SVM_PARAM_GRID["clf__C"],
        "clf__estimator__gamma": SVM_PARAM_GRID["clf__gamma"],
    }

    # ── LOSO evaluation ───────────────────────────────────────────────────────
    rf_per_subj,  rf_agg  = loso_evaluate(X, y, subject_ids, "RandomForest",
                                           rf_pipeline,  RF_PARAM_GRID)
    svm_per_subj, svm_agg = loso_evaluate(X, y, subject_ids, "SVM",
                                           svm_pipeline, svm_param_grid)

    # ── Save LOSO results ─────────────────────────────────────────────────────
    loso_df = pd.DataFrame(rf_per_subj + svm_per_subj)
    loso_csv = os.path.join(RESULTS_DIR, "loso_results.csv")
    loso_df.to_csv(loso_csv, index=False)
    print(f"LOSO results saved → {loso_csv}")

    metrics = {
        "RandomForest": rf_agg,
        "SVM":          svm_agg,
    }
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Aggregate metrics saved → {metrics_path}")

    # ── Final models on full data ─────────────────────────────────────────────
    print("\nTraining final models on full dataset…")

    rf_final, rf_best_params = train_final_model(
        X, y, "RandomForest", rf_pipeline, RF_PARAM_GRID)
    svm_final, svm_best_params = train_final_model(
        X, y, "SVM", svm_pipeline, svm_param_grid)

    # Save scaler from RF pipeline (both use identical scaling)
    scaler = rf_final.named_steps["scaler"]
    dump(scaler,    os.path.join(MODELS_DIR, "scaler.pkl"))
    dump(rf_final,  os.path.join(MODELS_DIR, "rf_model.pkl"))
    dump(svm_final, os.path.join(MODELS_DIR, "svm_model.pkl"))

    print(f"\nModels saved →")
    print(f"  {MODELS_DIR}/rf_model.pkl")
    print(f"  {MODELS_DIR}/svm_model.pkl")
    print(f"  {MODELS_DIR}/scaler.pkl")

    # ── Feature importance ────────────────────────────────────────────────────
    print_feature_importance(rf_final, feature_names)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  LOSO SUMMARY")
    print("="*55)
    for name, agg in metrics.items():
        print(f"\n  {name}")
        print(f"    F1 (stress class) : {agg['f1_stress']:.3f}")
        print(f"    ROC-AUC           : {agg['roc_auc']:.3f}")
        print(f"    Precision         : {agg['precision']:.3f}")
        print(f"    Recall            : {agg['recall']:.3f}")
        print(f"    Accuracy          : {agg['accuracy']:.3f}")
        cm = agg["confusion_matrix"]
        print(f"    Confusion matrix  : TN={cm[0][0]} FP={cm[0][1]} "
              f"FN={cm[1][0]} TP={cm[1][1]}")
    print("="*55)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "npz_path",
        nargs="?",
        default="data/processed/wesad_features.npz",
        help="Path to the .npz feature file from preprocessing.py",
    )
    args = parser.parse_args()
    main(args.npz_path)