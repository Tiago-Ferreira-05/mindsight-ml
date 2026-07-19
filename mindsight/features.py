"""
features.py
-----------
The SINGLE feature extractor shared by training (WESAD) and inference (ESP32).

Both paths must arrive here with the same representation: one EDA value and one
BPM value per EDA_AVG_SEC bin. Whatever produces those bins (block-averaging
WESAD's native signals, or reading the ESP32's already-averaged export) is
upstream — this module is the one place features are defined, so train/serve
skew is impossible by construction.

All features are valid at low (≤1 Hz) effective rates: tonic level, spread,
trend, and robust dynamics. Neurokit SCR/phasic decomposition is deliberately
NOT used — it is unreliable below ~4 Hz, which the averaged device signal never
reaches. (Unlock it later only if the firmware exports raw EDA at ≥4 Hz.)
"""

import numpy as np

# Feature order is the contract between preprocessing, training and inference.
FEATURE_NAMES = [
    # EDA — electrodermal activity (per-bin µS)
    "eda_mean", "eda_std", "eda_min", "eda_max", "eda_range",
    "eda_slope", "eda_cv", "eda_mac",
    # HR — heart rate (per-bin BPM)
    "hr_mean", "hr_std", "hr_min", "hr_max", "hr_range", "hr_slope",
]


# ── Device emulation: native-rate signal → EDA_AVG_SEC bins ─────────────────────
def block_average(x: np.ndarray, native_fs: float, bin_sec: float) -> np.ndarray:
    """
    Average a native-rate 1-D signal into bin_sec-wide bins (mean pooling).

    This replicates what the ESP32 firmware does to the EDA signal — it is a
    low-pass, NOT a subsample, so it must use the mean (not x[::n]).
    """
    x = np.asarray(x, dtype=np.float64)
    spb = max(1, int(round(native_fs * bin_sec)))
    n_bins = len(x) // spb
    if n_bins == 0:
        return np.array([], dtype=np.float32)
    return x[:n_bins * spb].reshape(n_bins, spb).mean(axis=1).astype(np.float32)


def _slope(v: np.ndarray) -> float:
    n = len(v)
    if n < 2:
        return 0.0
    return float(np.polyfit(np.arange(n), v, 1)[0])


# ── Feature blocks (operate on one window's worth of bins) ──────────────────────
def eda_features(eda_bin: np.ndarray) -> dict:
    """8 EDA features from the per-bin EDA values inside one window."""
    eda_bin = np.asarray(eda_bin, dtype=np.float64)
    mean = float(np.mean(eda_bin))
    std  = float(np.std(eda_bin))
    mn   = float(np.min(eda_bin))
    mx   = float(np.max(eda_bin))
    return {
        "eda_mean":  mean,
        "eda_std":   std,
        "eda_min":   mn,
        "eda_max":   mx,
        "eda_range": mx - mn,
        "eda_slope": _slope(eda_bin),
        # normalised variability — robust to absolute sensor scale (cross-sensor)
        "eda_cv":    float(std / mean) if abs(mean) > 1e-6 else 0.0,
        # mean absolute bin-to-bin change — a rate-valid phasic-activity proxy
        "eda_mac":   float(np.mean(np.abs(np.diff(eda_bin)))) if len(eda_bin) > 1 else 0.0,
    }


def hr_features(bpm_bin: np.ndarray) -> dict:
    """6 HR features from the per-bin BPM values inside one window."""
    bpm_bin = np.asarray(bpm_bin, dtype=np.float64)
    mean = float(np.mean(bpm_bin))
    std  = float(np.std(bpm_bin))
    mn   = float(np.min(bpm_bin))
    mx   = float(np.max(bpm_bin))
    return {
        "hr_mean":  mean,
        "hr_std":   std,
        "hr_min":   mn,
        "hr_max":   mx,
        "hr_range": mx - mn,
        "hr_slope": _slope(bpm_bin),
    }


def extract_features(eda_bin: np.ndarray, bpm_bin: np.ndarray) -> dict:
    """Full feature dict for one window. Keys == FEATURE_NAMES."""
    feats = {}
    feats.update(eda_features(eda_bin))
    feats.update(hr_features(bpm_bin))
    return feats


def to_vector(feats: dict) -> np.ndarray:
    """Ordered feature vector (matches FEATURE_NAMES)."""
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float32)
