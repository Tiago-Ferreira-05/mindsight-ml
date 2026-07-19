"""
preprocess_wesad.py
-------------------
Build the WESAD feature matrix that Layer 2 trains on.

Every signal is reduced to the SAME representation the ESP32 exports — one EDA
value and one BPM value per EDA_AVG_SEC bin (see config.py) — and then handed to
the single shared extractor in features.py. EDA, HR and labels are all binned on
the same grid, so a window's features and its label describe the same stretch of
time (the previous code mis-indexed 4 Hz EDA with a 1 Hz clock, so EDA features
were 15 s slices taken from the first quarter of each session — that is fixed
here).

Usage:
    python -m mindsight.training.preprocess_wesad data/raw/WESAD
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy.stats import mode as sp_mode
from tqdm import tqdm

from mindsight import config
from mindsight import features as F


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_subject(wesad_root: str, subject_id: str) -> dict:
    """Load one subject's wrist signals + protocol labels from the .pkl."""
    pkl_path = os.path.join(wesad_root, subject_id, f"{subject_id}.pkl")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Cannot find {pkl_path}.")
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")
    wrist = raw["signal"]["wrist"]
    return {
        "bvp":   wrist["BVP"].flatten().astype(np.float32),   # 64 Hz
        "eda":   wrist["EDA"].flatten().astype(np.float32),   # 4 Hz
        "label": raw["label"].flatten().astype(np.int8),      # 700 Hz
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2.  NATIVE SIGNALS → EDA_AVG_SEC BINS  (device emulation)
# ─────────────────────────────────────────────────────────────────────────────
def eda_to_bins(eda: np.ndarray, bin_sec: float) -> np.ndarray:
    """4 Hz WESAD EDA → block-averaged bins, exactly like the ESP32 firmware."""
    return F.block_average(eda, config.FS_EDA_NATIVE, bin_sec)


def bvp_to_bpm_bins(bvp: np.ndarray, bin_sec: float) -> np.ndarray:
    """
    64 Hz BVP → instantaneous HR (neurokit, once for the whole session) →
    block-averaged into BPM bins, emulating the MAX30102's per-window BPM export.
    """
    try:
        processed, _ = nk.ppg_process(bvp, sampling_rate=config.FS_BVP_NATIVE)
        rate = processed["PPG_Rate"].to_numpy(dtype=np.float64)
    except Exception:
        rate = np.full(len(bvp), 75.0)
    if np.all(np.isnan(rate)):
        rate = np.full(len(bvp), 75.0)
    rate = np.nan_to_num(rate, nan=float(np.nanmean(rate)))
    rate = np.clip(rate, config.HR_MIN_BPM, config.HR_MAX_BPM)   # match firmware BPM bounds
    return F.block_average(rate, config.FS_BVP_NATIVE, bin_sec)


def labels_to_bins(labels_700: np.ndarray, bin_sec: float) -> np.ndarray:
    """700 Hz labels → one majority-vote label per EDA_AVG_SEC bin."""
    spb = max(1, int(round(config.FS_LABEL_NATIVE * bin_sec)))
    n_bins = len(labels_700) // spb
    if n_bins == 0:
        return np.array([], dtype=np.int8)
    blocks = labels_700[:n_bins * spb].reshape(n_bins, spb)
    return sp_mode(blocks, axis=1, keepdims=False).mode.astype(np.int8)


def _downsample_labels(labels_native: np.ndarray, fs_target: int) -> np.ndarray:
    """Subsample 700 Hz WESAD protocol labels down to fs_target Hz (nearest sample).

    Used by the WESAD EDA inspection tool to align the label track with a signal
    plotted at fs_target Hz. Not used by build_dataset (which majority-votes via
    labels_to_bins), so it cannot affect the training feature matrix.
    """
    factor = max(1, int(round(config.FS_LABEL_NATIVE / fs_target)))
    return labels_native[::factor]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  WINDOWING  (all series share the EDA_AVG_SEC bin grid → aligned)
# ─────────────────────────────────────────────────────────────────────────────
def window_subject(subject_data: dict) -> tuple[list[dict], list[int]]:
    bin_sec = config.EDA_AVG_SEC

    eda_b = eda_to_bins(subject_data["eda"], bin_sec)
    bpm_b = bvp_to_bpm_bins(subject_data["bvp"], bin_sec)
    lab_b = labels_to_bins(subject_data["label"], bin_sec)

    n = min(len(eda_b), len(bpm_b), len(lab_b))
    eda_b, bpm_b, lab_b = eda_b[:n], bpm_b[:n], lab_b[:n]

    wpw  = config.bins_per_window()
    step = config.bins_per_step()
    valid = {config.STRESS_LABEL, *config.NONSTRESS_LABELS}

    feats_list, labels = [], []
    if n < wpw:
        return feats_list, labels

    for i in range((n - wpw) // step + 1):
        s, e = i * step, i * step + wpw
        majority = int(sp_mode(lab_b[s:e], keepdims=False).mode)
        if majority not in valid:
            continue
        feats_list.append(F.extract_features(eda_b[s:e], bpm_b[s:e]))
        labels.append(1 if majority == config.STRESS_LABEL else 0)

    return feats_list, labels


# ─────────────────────────────────────────────────────────────────────────────
# 4.  PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────
def build_dataset(
    wesad_root: str,
    subjects: list[str] | None = None,
    save_to: str | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Load all subjects, extract features → (X, y, feature_names, subject_ids)."""
    if subjects is None:
        subjects = config.ALL_SUBJECTS

    all_feats, all_labels, all_subjects = [], [], []
    iterator = tqdm(subjects, desc="Subjects") if verbose else subjects

    for subj in iterator:
        try:
            data = load_subject(wesad_root, subj)
        except FileNotFoundError as e:
            if verbose:
                print(f"  ⚠  Skipping {subj}: {e}")
            continue
        feats, labels = window_subject(data)
        all_feats.extend(feats)
        all_labels.extend(labels)
        all_subjects.extend([subj] * len(labels))
        if verbose:
            print(f"  {subj}: {len(labels)} windows "
                  f"({sum(labels)} stress, {len(labels)-sum(labels)} non-stress)")

    if not all_feats:
        raise RuntimeError("No windows extracted. Check WESAD data path.")

    df = pd.DataFrame(all_feats)[F.FEATURE_NAMES]   # enforce canonical order
    X = df.values.astype(np.float32)
    y = np.array(all_labels, dtype=np.int8)
    subject_ids = np.array(all_subjects)

    if verbose:
        print(f"\n✓ Dataset: {X.shape[0]} windows × {X.shape[1]} features "
              f"(EDA_AVG_SEC={config.EDA_AVG_SEC}s)")
        print(f"  Stress {y.sum()}  |  Non-stress {(y == 0).sum()}")

    if save_to:
        os.makedirs(os.path.dirname(save_to), exist_ok=True)
        np.savez(save_to, X=X, y=y,
                 feature_names=F.FEATURE_NAMES, subject_ids=subject_ids)
        if verbose:
            print(f"  Saved → {save_to}")

    return X, y, F.FEATURE_NAMES, subject_ids


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "data/raw/WESAD"
    build_dataset(root, save_to="data/processed/wesad_features.npz")
