"""
validate.py
-----------
Fast Leave-One-Subject-Out validation for the rebuilt Layer-2 pipeline, plus
final-model training. Unlike train.py (full per-fold GridSearchCV, slow) this
uses fixed sensible hyperparameters so we can iterate quickly — e.g. when
sweeping EDA_AVG_SEC. It also trains the deployable models and calibrates the
decision threshold on the out-of-fold probabilities.

Usage:
    python -m mindsight.training.validate [data/processed/wesad_features.npz] [--save]
"""
import os, sys, json, argparse, warnings
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                             recall_score, accuracy_score, confusion_matrix)
from joblib import dump

warnings.filterwarnings("ignore")
MODELS_DIR, RESULTS_DIR = "models", "results"


def make_models():
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                           n_jobs=-1, random_state=42)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
                cv=3, method="sigmoid")),
        ]),
    }


def loso_oof(X, y, sids, model):
    """Out-of-fold stress probabilities from leave-one-subject-out."""
    oof = np.full(len(y), np.nan)
    for s in sorted(set(sids)):
        tr, te = sids != s, sids == s
        m = clone(model).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def best_threshold(y, prob):
    ts = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (prob >= t).astype(int), zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f1s))]), float(max(f1s))


def metrics_at(y, prob, t):
    pred = (prob >= t).astype(int)
    return {
        "threshold": round(t, 4),
        "f1_macro":  round(float(f1_score(y, pred, average="macro")), 4),
        "f1_stress": round(float(f1_score(y, pred, pos_label=1, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y, prob)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y, pred, zero_division=0)), 4),
        "accuracy":  round(float(accuracy_score(y, pred)), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def run(npz_path, save=False):
    data = np.load(npz_path, allow_pickle=True)
    X, y = data["X"].astype(np.float32), data["y"].astype(np.int8)
    sids, names = data["subject_ids"], list(data["feature_names"])
    print(f"Loaded {X.shape[0]} windows × {X.shape[1]} features "
          f"| {len(set(sids))} subjects | stress={int(y.sum())}\n")

    prev = {}
    if os.path.exists(os.path.join(RESULTS_DIR, "metrics.json")):
        prev = json.load(open(os.path.join(RESULTS_DIR, "metrics.json")))

    models, results = make_models(), {}
    for name, model in models.items():
        oof = loso_oof(X, y, sids, model)
        t, _ = best_threshold(y, oof)
        m = metrics_at(y, oof, t)
        results[name] = m
        old = prev.get(name, {})
        delta = (f"  (was f1s={old.get('f1_stress','?')}, auc={old.get('roc_auc','?')})"
                 if old else "")
        print(f"{name:13s} LOSO  f1_macro={m['f1_macro']:.3f}  f1_stress={m['f1_stress']:.3f}"
              f"  AUC={m['roc_auc']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}"
              f"  @thr={m['threshold']:.2f}{delta}")

    if save:
        os.makedirs(MODELS_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
        finals = {n: clone(m).fit(X, y) for n, m in make_models().items()}
        dump(finals["RandomForest"], f"{MODELS_DIR}/rf_model.pkl")
        dump(finals["SVM"],          f"{MODELS_DIR}/svm_model.pkl")
        dump(finals["RandomForest"].named_steps["scaler"], f"{MODELS_DIR}/scaler.pkl")
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix"}
                   for k, v in results.items()},
                  open(f"{RESULTS_DIR}/threshold.json", "w"), indent=2)
        json.dump(results, open(f"{RESULTS_DIR}/metrics.json", "w"), indent=2)
        print(f"\n✓ Saved models + threshold.json + metrics.json")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz_path", nargs="?", default="data/processed/wesad_features.npz")
    p.add_argument("--save", action="store_true", help="train + save deployable models")
    a = p.parse_args()
    run(a.npz_path, a.save)
