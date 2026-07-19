"""
evaluate.py
-----------
Loads the trained models and the WESAD feature matrix, then produces:

  1. Threshold calibration   — finds the operating point that maximises F1
                               on the stress class, balancing precision and recall
                               (recall prioritised for wellness wearable use case)
  2. Per-subject LOSO report — re-runs inference on each held-out subject and
                               shows per-subject confusion matrices
  3. Plots (saved to results/plots/):
       • roc_curve.png          — ROC curves for RF and SVM
       • pr_curve.png           — Precision-Recall curves (better for imbalanced data)
       • confusion_matrix.png   — Aggregate confusion matrices side by side
       • feature_importance.png — RF feature importances bar chart
       • threshold_sweep.png    — Precision / Recall / F1 vs decision threshold
       • per_subject_f1.png     — Per-subject F1 bar chart (highlights outliers like S14)

  4. Calibrated threshold saved to results/threshold.json
     (inference.py reads this at runtime)

Usage:
    python -m mindsight.training.evaluate data/processed/wesad_features.npz
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load

from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    f1_score, precision_score, recall_score,
    confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────
MODELS_DIR  = "models"
RESULTS_DIR = "results"
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

# Threshold calibration: maximise F1 (balances precision and recall).
# Recall is prioritised for a wellness wearable — missing stress is worse
# than a false alarm. No minimum precision floor is enforced.
MIN_PRECISION_TARGET = 0.0   # unused; kept for plot label compatibility

# Seaborn style
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
PINK  = "#E8185A"   # MindSight brand colour (accent)
BLUE  = "#2C7BB6"


# ─────────────────────────────────────────────────────────────────────────────
# 1.  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(npz_path: str):
    data = np.load(npz_path, allow_pickle=True)
    return (
        data["X"].astype(np.float32),
        data["y"].astype(np.int8),
        list(data["feature_names"]),
        data["subject_ids"],
    )


def load_models():
    rf  = load(os.path.join(MODELS_DIR, "rf_model.pkl"))
    svm = load(os.path.join(MODELS_DIR, "svm_model.pkl"))
    return rf, svm


def loso_probabilities(X, y, subject_ids, model):
    """
    Re-run LOSO and collect out-of-fold probabilities + true labels.
    Uses the already-trained final model's pipeline structure but re-fits
    per fold — gives honest probability estimates for every window.
    """
    from sklearn.base import clone
    subjects = sorted(set(subject_ids))
    all_true, all_prob, all_subj = [], [], []

    for subj in subjects:
        train_mask = subject_ids != subj
        test_mask  = subject_ids == subj

        if len(set(y[test_mask])) < 2:
            continue   # skip single-class subjects for AUC

        m = clone(model)
        m.fit(X[train_mask], y[train_mask])
        probs = m.predict_proba(X[test_mask])[:, 1]

        all_true.extend(y[test_mask].tolist())
        all_prob.extend(probs.tolist())
        all_subj.extend([subj] * int(test_mask.sum()))

    return np.array(all_true), np.array(all_prob), np.array(all_subj)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  THRESHOLD CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                        min_precision: float = MIN_PRECISION_TARGET,
                        model_name: str = "") -> dict:
    """
    Sweep decision thresholds and find the point that maximises F1.
    No minimum precision floor — recall is equally important for a
    wellness wearable where missing stress events is costly.

    Returns a dict with the chosen threshold and its metrics.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    best = {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0}

    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        f1 = 2 * p * r / (p + r + 1e-9)
        if f1 > best["f1"]:
            best = {
                "threshold": float(round(t, 4)),
                "f1":        float(round(f1, 4)),
                "precision": float(round(p, 4)),
                "recall":    float(round(r, 4)),
            }

    print(f"\n  [{model_name}] Calibrated threshold (max F1):")
    print(f"    Threshold : {best['threshold']:.4f}")
    print(f"    Precision : {best['precision']:.4f}")
    print(f"    Recall    : {best['recall']:.4f}")
    print(f"    F1        : {best['f1']:.4f}")

    return best


# ─────────────────────────────────────────────────────────────────────────────
# 3.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curves(rf_true, rf_prob, svm_true, svm_prob):
    fig, ax = plt.subplots(figsize=(7, 6))

    for y_true, y_prob, name, colour in [
        (rf_true,  rf_prob,  "Random Forest", PINK),
        (svm_true, svm_prob, "SVM",           BLUE),
    ]:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colour, lw=2,
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — LOSO (stress vs non-stress)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "roc_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_pr_curves(rf_true, rf_prob, svm_true, svm_prob,
                   rf_threshold, svm_threshold):
    fig, ax = plt.subplots(figsize=(7, 6))

    for y_true, y_prob, name, colour, thresh in [
        (rf_true,  rf_prob,  "Random Forest", PINK, rf_threshold),
        (svm_true, svm_prob, "SVM",           BLUE, svm_threshold),
    ]:
        prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(rec, prec)
        ax.plot(rec, prec, color=colour, lw=2,
                label=f"{name}  (AP = {pr_auc:.3f})")

        # Mark the calibrated operating point
        idx = np.argmin(np.abs(thresholds - thresh))
        ax.scatter(rec[idx], prec[idx], color=colour, s=100, zorder=5,
                   marker="*", label=f"{name} operating point")

    # Baseline (random classifier)
    baseline = y_true.mean()
    ax.axhline(baseline, color="gray", lw=1, linestyle="--",
               label=f"Baseline (stress rate = {baseline:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — LOSO")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "pr_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_confusion_matrices(rf_true, rf_pred, svm_true, svm_pred):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, y_true, y_pred, name, colour in [
        (axes[0], rf_true,  rf_pred,  "Random Forest", PINK),
        (axes[1], svm_true, svm_pred, "SVM",           BLUE),
    ]:
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", ax=ax,
            cmap=sns.light_palette(colour, as_cmap=True),
            xticklabels=["Non-stress", "Stress"],
            yticklabels=["Non-stress", "Stress"],
            linewidths=0.5,
        )
        ax.set_title(f"{name}\nAggregate LOSO Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_feature_importance(rf_model, feature_names: list, top_n: int = 13):
    rf_clf    = rf_model.named_steps["clf"]
    importances = rf_clf.feature_importances_
    indices   = np.argsort(importances)[::-1][:top_n]

    names  = [feature_names[i] for i in indices]
    values = importances[indices]

    # Colour bars by sensor group
    def _colour(name):
        if name.startswith("eda"):   return "#27AE60"   # green  — EDA
        if name.startswith("hr") or name.startswith("hrv"): return BLUE
        if name.startswith("acc") or name == "movement_quality": return "#E67E22"  # orange
        return "#8E44AD"   # purple — temp

    colours = [_colour(n) for n in names]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(range(top_n), values[::-1], color=colours[::-1])
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Mean Decrease in Impurity")
    ax.set_title(f"Random Forest — Top {top_n} Feature Importances")

    # Legend for sensor groups
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#27AE60", label="EDA (Grove GSR)"),
        Patch(facecolor=BLUE,      label="HR / HRV (MAX30102)"),
        Patch(facecolor="#E67E22", label="Accelerometer (GY-521)"),
        Patch(facecolor="#8E44AD", label="Temperature"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray,
                         calibrated_threshold: float, model_name: str):
    thresholds = np.linspace(0.01, 0.99, 200)
    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, precisions, color=PINK,  lw=2, label="Precision")
    ax.plot(thresholds, recalls,    color=BLUE,  lw=2, label="Recall")
    ax.plot(thresholds, f1s,        color="black", lw=2, label="F1")
    ax.axvline(calibrated_threshold, color="gray", lw=1.5, linestyle="--",
               label=f"Calibrated threshold ({calibrated_threshold:.2f})")
    ax.axhline(MIN_PRECISION_TARGET, color=PINK, lw=1, linestyle=":",
               label=f"Min precision target ({MIN_PRECISION_TARGET})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"{model_name} — Precision / Recall / F1 vs Threshold")
    ax.legend(loc="center left", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fname = f"threshold_sweep_{model_name.lower().replace(' ', '_')}.png"
    path = os.path.join(PLOTS_DIR, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_per_subject_f1(rf_model, svm_model, X, y, subject_ids, feature_names):
    """Bar chart of per-subject F1 for both models — highlights weak subjects."""
    from sklearn.base import clone

    subjects = sorted(set(subject_ids))
    rf_f1s, svm_f1s = [], []

    for subj in subjects:
        train_mask = subject_ids != subj
        test_mask  = subject_ids == subj
        if len(set(y[test_mask])) < 2:
            rf_f1s.append(np.nan)
            svm_f1s.append(np.nan)
            continue

        for model, store in [(rf_model, rf_f1s), (svm_model, svm_f1s)]:
            m = clone(model)
            m.fit(X[train_mask], y[train_mask])
            y_pred = m.predict(X[test_mask])
            store.append(f1_score(y[test_mask], y_pred, zero_division=0))

    x = np.arange(len(subjects))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5))
    bars_rf  = ax.bar(x - width/2, rf_f1s,  width, label="Random Forest", color=PINK,  alpha=0.85)
    bars_svm = ax.bar(x + width/2, svm_f1s, width, label="SVM",           color=BLUE,  alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(subjects)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Subject (LOSO held-out)")
    ax.set_ylabel("F1 Score (stress class)")
    ax.set_title("Per-Subject F1 — Leave-One-Subject-Out")
    ax.axhline(0.80, color="gray", lw=1, linestyle="--", label="F1 = 0.80 target")
    ax.legend()

    # Annotate bars with value
    for bar in list(bars_rf) + list(bars_svm):
        h = bar.get_height()
        if not np.isnan(h):
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "per_subject_f1.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(npz_path: str):
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("Loading dataset and models…")
    X, y, feature_names, subject_ids = load_dataset(npz_path)
    rf_model, svm_model = load_models()

    # ── Collect LOSO out-of-fold probabilities ────────────────────────────────
    print("\nCollecting LOSO out-of-fold probabilities…")
    print("  (Random Forest — this may take ~1 min)")
    rf_true,  rf_prob,  rf_subj  = loso_probabilities(X, y, subject_ids, rf_model)
    print("  (SVM — this may take ~2 min)")
    svm_true, svm_prob, svm_subj = loso_probabilities(X, y, subject_ids, svm_model)

    # ── Threshold calibration ─────────────────────────────────────────────────
    print("\n── Threshold Calibration ──")
    rf_thresh_info  = calibrate_threshold(rf_true,  rf_prob,  model_name="RandomForest")
    svm_thresh_info = calibrate_threshold(svm_true, svm_prob, model_name="SVM")

    # Predictions at calibrated thresholds
    rf_pred  = (rf_prob  >= rf_thresh_info["threshold"]).astype(int)
    svm_pred = (svm_prob >= svm_thresh_info["threshold"]).astype(int)

    # Save thresholds for inference.py
    threshold_path = os.path.join(RESULTS_DIR, "threshold.json")
    with open(threshold_path, "w") as f:
        json.dump({
            "RandomForest": rf_thresh_info,
            "SVM":          svm_thresh_info,
            "min_precision_target": MIN_PRECISION_TARGET,
        }, f, indent=2)
    print(f"\n  Thresholds saved → {threshold_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n── Generating plots ──")
    plot_roc_curves(rf_true, rf_prob, svm_true, svm_prob)
    plot_pr_curves(rf_true, rf_prob, svm_true, svm_prob,
                   rf_thresh_info["threshold"], svm_thresh_info["threshold"])
    plot_confusion_matrices(rf_true, rf_pred, svm_true, svm_pred)
    plot_feature_importance(rf_model, feature_names)
    plot_threshold_sweep(rf_true,  rf_prob,  rf_thresh_info["threshold"],  "RandomForest")
    plot_threshold_sweep(svm_true, svm_prob, svm_thresh_info["threshold"], "SVM")

    print("\n  Per-subject F1 chart (re-runs LOSO — ~3 min)…")
    plot_per_subject_f1(rf_model, svm_model, X, y, subject_ids, feature_names)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  CALIBRATED THRESHOLD SUMMARY")
    print("=" * 60)
    for name, info, y_true, y_pred in [
        ("RandomForest", rf_thresh_info,  rf_true,  rf_pred),
        ("SVM",          svm_thresh_info, svm_true, svm_pred),
    ]:
        cm = confusion_matrix(y_true, y_pred)
        print(f"\n  {name}  (threshold = {info['threshold']:.4f})")
        print(f"    Precision : {info['precision']:.4f}")
        print(f"    Recall    : {info['recall']:.4f}")
        print(f"    F1        : {info['f1']:.4f}")
        print(f"    Confusion : TN={cm[0][0]}  FP={cm[0][1]}  "
              f"FN={cm[1][0]}  TP={cm[1][1]}")
    print("=" * 60)
    print(f"\nAll plots saved to {PLOTS_DIR}/")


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