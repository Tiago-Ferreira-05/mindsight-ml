"""
ablate.py
---------
Feature ablation: how much WESAD LOSO performance depends on the *absolute* EDA
features (which don't transfer across sensors) vs the scale-invariant ones.
This quantifies the pre-Layer-1 cost of de-weighting absolute EDA.

Usage:
    python -m mindsight.training.ablate [data/processed/wesad_features.npz]
"""
import sys
import numpy as np
from mindsight.training import validate as V

npz = sys.argv[1] if len(sys.argv) > 1 else "data/processed/wesad_features.npz"
d = np.load(npz, allow_pickle=True)
X, y, sids = d["X"].astype(np.float32), d["y"].astype(np.int8), d["subject_ids"]
names = list(d["feature_names"])
hr = [n for n in names if n.startswith("hr_")]
abs_eda = ["eda_mean", "eda_min", "eda_max", "eda_range"]   # scale-dependent

subsets = {
    "all 14 features":            names,
    "drop absolute-EDA level":    [n for n in names if n not in abs_eda],
    "scale-invariant EDA + HR":   ["eda_cv", "eda_std", "eda_slope", "eda_mac"] + hr,
    "HR only":                    hr,
}

print(f"Loaded {X.shape} | stress={int(y.sum())}\n")
print(f"{'subset':28s} {'model':13s}  f1_stress  AUC    P      R")
print("-" * 70)
for label, feats in subsets.items():
    idx = [names.index(f) for f in feats]
    Xi = X[:, idx]
    for mname, model in V.make_models().items():
        oof = V.loso_oof(Xi, y, sids, model)
        t, _ = V.best_threshold(y, oof)
        m = V.metrics_at(y, oof, t)
        print(f"{label:28s} {mname:13s}   {m['f1_stress']:.3f}    "
              f"{m['roc_auc']:.3f}  {m['precision']:.3f}  {m['recall']:.3f}")
    print()
