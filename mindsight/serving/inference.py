"""
inference.py
------------
Runtime interface for MindSight's Layer 2 — Machine Learning Interpretation.

Layer 1 (Statistical Baseline) calls classify_deviation() whenever a biometric
reading moves outside the user's personalised norm. This module:

  1. Loads the trained RF and SVM models + calibrated thresholds (once, at startup)
  2. Accepts a feature dict or raw signal window from Layer 1
  3. Returns a structured result with:
       • stress_probability  — float 0.0–1.0
       • label               — 'stress' | 'normal_activity'
       • confidence          — 'high' | 'medium' | 'low'
       • explanation         — human-readable insight for the dashboard

Design principles (from MindSight pitch deck):
  - Range-Based Awareness     : stress_probability is returned as a range
    (point estimate ± uncertainty) for transparent reporting
  - Dual-model agreement      : when RF and SVM disagree, confidence is reduced

Usage (from Layer 1 or any backend code):
    from mindsight.serving.inference import MindSightClassifier

    clf = MindSightClassifier()               # loads models once

    result = clf.classify(feature_dict)       # dict of 26 features
    # or
    result = clf.classify_from_signals(       # raw signal windows
        bvp_window, eda_window, acc_window, temp_window
    )

Standalone smoke test:
    python -m mindsight.serving.inference
"""

import os
import sys
import json
import warnings
import numpy as np
from joblib import load as joblib_load

from mindsight import config
from mindsight import features as F

warnings.filterwarnings("ignore", category=UserWarning)

# ── Default paths (relative to project root) ──────────────────────────────────
_MODELS_DIR     = "models"
_THRESHOLD_PATH = os.path.join("results", "threshold.json")

# ── Feature order is owned by features.py (single source of truth) ────────────
FEATURE_NAMES = F.FEATURE_NAMES

# ── Confidence thresholds ──────────────────────────────────────────────────────
_DISAGREEMENT_THRESHOLD = 0.20   # RF vs SVM prob spread that counts as disagreement
_UNCERTAINTY_BAND       = 0.10   # half-width of probability range for reporting


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CLASSIFIER CLASS
# ─────────────────────────────────────────────────────────────────────────────

class MindSightClassifier:
    """
    Loads models once and exposes a simple classify() interface.
    Thread-safe for read-only inference (models are never mutated after load).
    """

    def __init__(
        self,
        models_dir:      str = _MODELS_DIR,
        threshold_path:  str = _THRESHOLD_PATH,
        preferred_model: str = "SVM",
    ):
        """
        Parameters
        ----------
        models_dir      : directory containing rf_model.pkl, svm_model.pkl
        threshold_path  : path to results/threshold.json from evaluate.py
        preferred_model : 'SVM' (higher recall, catches more stress events — default
                          for wellness wearable use case)
                          or 'RandomForest' (higher precision, fewer false alarms)
        """
        self.preferred_model = preferred_model
        self._load_models(models_dir, threshold_path)

    def _load_models(self, models_dir: str, threshold_path: str):
        rf_path  = os.path.join(models_dir, "rf_model.pkl")
        svm_path = os.path.join(models_dir, "svm_model.pkl")

        if not os.path.exists(rf_path):
            raise FileNotFoundError(
                f"RF model not found at {rf_path}. Run train.py first.")
        if not os.path.exists(svm_path):
            raise FileNotFoundError(
                f"SVM model not found at {svm_path}. Run train.py first.")

        self.rf_model  = joblib_load(rf_path)
        self.svm_model = joblib_load(svm_path)

        if os.path.exists(threshold_path):
            with open(threshold_path) as f:
                thresh_data = json.load(f)
            self.rf_threshold  = thresh_data["RandomForest"]["threshold"]
            self.svm_threshold = thresh_data["SVM"]["threshold"]
        else:
            self.rf_threshold  = 0.44
            self.svm_threshold = 0.39
            print(f"  ⚠ threshold.json not found at {threshold_path}. "
                  f"Using defaults (run evaluate.py for calibrated thresholds).")

        print(f"✓ MindSightClassifier loaded  "
              f"(RF threshold={self.rf_threshold:.4f}, "
              f"SVM threshold={self.svm_threshold:.4f})")

    # ── Core inference ────────────────────────────────────────────────────────

    def classify(self, features: dict) -> dict:
        """
        Classify a single window given a feature dictionary.

        Parameters
        ----------
        features : dict  — keys must include all 13 names in FEATURE_NAMES.

        Returns
        -------
        dict with keys:
            stress_probability       float   0.0–1.0  (ensemble mean)
            stress_probability_range list    [low, high]
            label                    str     'stress' | 'normal_activity'
            confidence               str     'high' | 'medium' | 'low'
            model_agreement          bool
            explanation              str     human-readable dashboard text
            raw                      dict    individual model outputs
        """
        try:
            x = np.array(
                [features[name] for name in FEATURE_NAMES],
                dtype=np.float32,
            ).reshape(1, -1)
        except KeyError as e:
            raise ValueError(f"Missing feature: {e}. "
                             f"Required: {FEATURE_NAMES}") from e

        # ── Model predictions ─────────────────────────────────────────────────
        rf_prob  = float(self.rf_model.predict_proba(x)[0, 1])
        svm_prob = float(self.svm_model.predict_proba(x)[0, 1])

        rf_label  = int(rf_prob  >= self.rf_threshold)
        svm_label = int(svm_prob >= self.svm_threshold)

        if self.preferred_model == "RandomForest":
            ensemble_prob = 0.60 * rf_prob + 0.40 * svm_prob
            primary_label = rf_label
        else:
            ensemble_prob = 0.40 * rf_prob + 0.60 * svm_prob
            primary_label = svm_label

        model_agreement = (rf_label == svm_label)
        prob_spread     = abs(rf_prob - svm_prob)

        # ── Confidence ────────────────────────────────────────────────────────
        confidence = self._compute_confidence(
            model_agreement, prob_spread, ensemble_prob
        )

        # ── Label ─────────────────────────────────────────────────────────────
        label = "stress" if primary_label == 1 else "normal_activity"

        # ── Probability range ─────────────────────────────────────────────────
        band = _UNCERTAINTY_BAND + (0.05 if not model_agreement else 0.0)
        prob_range = [
            round(max(0.0, ensemble_prob - band), 3),
            round(min(1.0, ensemble_prob + band), 3),
        ]

        explanation = self._build_explanation(
            features, label, confidence, ensemble_prob, model_agreement
        )

        return {
            "stress_probability":       round(ensemble_prob, 4),
            "stress_probability_range": prob_range,
            "label":                    label,
            "confidence":               confidence,
            "model_agreement":          model_agreement,
            "explanation":              explanation,
            "raw": {
                "rf_prob":       round(rf_prob, 4),
                "svm_prob":      round(svm_prob, 4),
                "rf_label":      rf_label,
                "svm_label":     svm_label,
                "rf_threshold":  self.rf_threshold,
                "svm_threshold": self.svm_threshold,
            },
        }

    def classify_from_signals(
        self,
        bvp_window: np.ndarray,
        eda_window: np.ndarray,
    ) -> dict:
        """
        Classify directly from native-rate WESAD windows.

        Parameters
        ----------
        bvp_window : 1-D float array, 64 Hz (blood volume pulse)
        eda_window : 1-D float array,  4 Hz (electrodermal activity)

        Both are device-emulated — block-averaged into EDA_AVG_SEC bins — before
        feature extraction, exactly as preprocessing.py does for training.
        """
        import neurokit2 as nk
        bin_sec = config.EDA_AVG_SEC
        eda_bin = F.block_average(eda_window, config.FS_EDA_NATIVE, bin_sec)
        try:
            processed, _ = nk.ppg_process(bvp_window, sampling_rate=config.FS_BVP_NATIVE)
            rate = processed["PPG_Rate"].to_numpy(dtype=float)
            rate = np.nan_to_num(rate, nan=float(np.nanmean(rate)))
        except Exception:
            rate = np.full(len(bvp_window), 75.0)
        rate = np.clip(rate, config.HR_MIN_BPM, config.HR_MAX_BPM)
        bpm_bin = F.block_average(rate, config.FS_BVP_NATIVE, bin_sec)
        return self.classify(F.extract_features(eda_bin, bpm_bin))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _compute_confidence(
        self,
        model_agreement: bool,
        prob_spread:     float,
        ensemble_prob:   float,
    ) -> str:
        if prob_spread > _DISAGREEMENT_THRESHOLD:
            return "low"
        if not model_agreement:
            return "medium"
        if 0.40 <= ensemble_prob <= 0.60:
            return "medium"
        return "high"

    def _build_explanation(
        self,
        features:        dict,
        label:           str,
        confidence:      str,
        ensemble_prob:   float,
        model_agreement: bool,
    ) -> str:
        lines = []

        if label == "stress":
            pct = int(round(ensemble_prob * 100))
            lines.append(
                f"Elevated stress indicators detected ({pct}% probability). "
                "Your physiological signals show patterns associated with "
                "psychological stress."
            )
        else:
            lines.append(
                "Your biometric signals are within your normal activity range. "
                "No significant stress indicators detected in this window."
            )

        # Key drivers from available sensors
        drivers = []
        if features.get("eda_std", 0) > 0.15:
            drivers.append("skin conductance variability is elevated")
        if features.get("hr_mean", 75) > 90:
            drivers.append(f"heart rate is above average ({int(features['hr_mean'])} bpm)")
        if features.get("hr_std", 0) > 10:
            drivers.append("heart rate is irregular")
        if drivers and label == "stress":
            lines.append("Key signals: " + "; ".join(drivers) + ".")

        if not model_agreement and confidence != "low":
            lines.append(
                "Our two models show slightly different assessments — "
                "this result has moderate certainty."
            )

        if confidence == "low":
            lines.append("Confidence is low. Consider this reading as indicative only.")

        return " ".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  CONVENIENCE FUNCTION  (singleton wrapper for Layer 1 callers)
# ─────────────────────────────────────────────────────────────────────────────

_default_classifier: MindSightClassifier | None = None


def classify_deviation(feature_dict: dict) -> dict:
    """
    Module-level convenience wrapper. Initialises the classifier on first call
    (singleton — models load only once per process).
    """
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = MindSightClassifier()
    return _default_classifier.classify(feature_dict)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SMOKE TEST  (python -m mindsight.serving.inference)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    npz_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/wesad_features.npz"

    print("=" * 60)
    print("  MindSight Layer 2 — Inference Smoke Test")
    print("=" * 60)

    data = np.load(npz_path, allow_pickle=True)
    X             = data["X"].astype(np.float32)
    y             = data["y"].astype(np.int8)
    feature_names = list(data["feature_names"])

    clf = MindSightClassifier()

    stress_indices    = np.where(y == 1)[0]
    nonstress_indices = np.where(y == 0)[0]

    test_cases = [
        ("Stress window",     X[stress_indices[0]]),
        ("Non-stress window", X[nonstress_indices[0]]),
    ]

    for title, x_vec in test_cases:
        features = dict(zip(feature_names, x_vec.tolist()))
        result = clf.classify(features)

        print(f"\n── {title} ──")
        print(f"  Label              : {result['label']}")
        print(f"  Stress probability : {result['stress_probability']:.4f}  "
              f"range {result['stress_probability_range']}")
        print(f"  Confidence         : {result['confidence']}")
        print(f"  Model agreement    : {result['model_agreement']}")
        print(f"  RF prob / SVM prob : {result['raw']['rf_prob']:.4f} / "
              f"{result['raw']['svm_prob']:.4f}")
        words = result["explanation"].split()
        line, out = [], []
        for w in words:
            line.append(w)
            if len(" ".join(line)) > 70:
                out.append("    " + " ".join(line[:-1]))
                line = [w]
        if line:
            out.append("    " + " ".join(line))
        print("  Explanation:\n" + "\n".join(out))

    print("\n" + "=" * 60)
    print("  Smoke test complete.")
    print("=" * 60)