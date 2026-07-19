"""
inspect_eda_wesad.py
--------------------
Visualize the raw WESAD EDA signal for one subject using the same
nk.eda_plot() pipeline used to inspect real sensor data.

The WESAD EDA is at 4 Hz (original Empatica E4 rate). The signal is
downsampled to 1 Hz before plotting so the comparison with your real
Grove GSR data is apples-to-apples — same sampling rate, same neurokit2
processing, same feature extraction path.

Labels are overlaid as shaded regions:
  red   = stress (label 2)
  green = baseline / amusement (label 1 or 3)
  grey  = transient / excluded (label 0 or 4)

Usage:
    python tools/inspect_eda_wesad.py data/raw/WESAD
    python tools/inspect_eda_wesad.py data/raw/WESAD --subject S3
    python tools/inspect_eda_wesad.py data/raw/WESAD --subject S3 --hz 4
"""

import os
import sys
import argparse
import warnings
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import neurokit2 as nk
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindsight.config import ALL_SUBJECTS
from mindsight.training.preprocess_wesad import load_subject, _downsample_labels

# ── Label colours ─────────────────────────────────────────────────────────────
LABEL_COLOURS = {
    0: ("#9e9e9e", "Transient"),    # neutral grey
    1: ("#2ca02c", "Baseline"),     # strong green
    2: ("#d62728", "Stress"),       # strong red
    3: ("#1f77b4", "Amusement"),    # strong blue
    4: ("#9467bd", "Meditation"),   # strong purple
}


def downsample_1hz(signal_4hz: np.ndarray) -> np.ndarray:
    """Downsample 4 Hz → 1 Hz by taking every 4th sample."""
    return signal_4hz[::4].astype(np.float32)


def add_label_shading(ax, labels_at_fs: np.ndarray, fs: int):
    """
    Shade background of ax by label region.
    labels_at_fs must be at the same rate as the plotted signal.
    """
    n = len(labels_at_fs)
    i = 0
    while i < n:
        lbl = labels_at_fs[i]
        j = i
        while j < n and labels_at_fs[j] == lbl:
            j += 1
        colour, _ = LABEL_COLOURS.get(int(lbl), ("#ffffff", "Unknown"))
        ax.axvspan(i / fs, j / fs, alpha=0.35, color=colour, linewidth=0)
        i = j


def main(wesad_root: str, subject_id: str, plot_hz: int):
    print(f"Loading {subject_id}…")
    data = load_subject(wesad_root, subject_id)

    # ── EDA: original 4 Hz from WESAD ─────────────────────────────────────────
    eda_4hz = data["eda"]          # shape (N,) at 4 Hz

    # ── Labels aligned to EDA rate then optionally downsampled ────────────────
    labels_4hz = _downsample_labels(data["label"], 4)

    if plot_hz == 1:
        eda      = downsample_1hz(eda_4hz)
        labels   = labels_4hz[::4]
        fs       = 1
        rate_str = "1 Hz (downsampled to match ESP32 export rate)"
    else:
        eda      = eda_4hz
        labels   = labels_4hz
        fs       = 4
        rate_str = "4 Hz (original WESAD Empatica E4 rate)"

    # Trim labels to EDA length
    labels = labels[:len(eda)]

    duration_min = len(eda) / fs / 60
    print(f"  EDA: {len(eda)} samples at {fs} Hz  ({duration_min:.1f} min)")
    print(f"  EDA range: {eda.min():.3f}–{eda.max():.3f} µS")
    print(f"  Label distribution: { {k: int((labels==k).sum()) for k in np.unique(labels)} }")

    # ── Neurokit2 processing ───────────────────────────────────────────────────
    print("  Processing EDA with neurokit2…")
    signals, info = nk.eda_process(eda, sampling_rate=fs)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    t = np.arange(len(eda)) / fs   # time axis in seconds

    # Panel 1 — Raw + Cleaned
    axes[0].plot(t, eda,                          color="#cccccc", lw=0.8, label="Raw")
    axes[0].plot(t, signals["EDA_Clean"].values,  color="#6a0dad", lw=1.2, label="Cleaned")
    axes[0].set_ylabel("EDA (µS)")
    axes[0].set_title(f"Raw and Cleaned EDA — {subject_id}  [{rate_str}]")
    axes[0].legend(loc="upper right", fontsize=8)
    add_label_shading(axes[0], labels, fs)

    # Panel 2 — Phasic (SCR)
    axes[1].plot(t, signals["EDA_Phasic"].values, color="#d62728", lw=1.0,
                 label="Phasic Component")

    # SCR peaks — strip NaNs first (NeuroKit2 uses NaN as a sentinel for
    # missing detections on some subjects), then cast to int and clamp.
    # Casting NaN→int silently produces -9223372036854775808, which passes
    # the bounds check but crashes on array indexing (the root cause here).
    def _clean_indices(raw, n: int) -> np.ndarray:
        arr = np.asarray(raw, dtype=float)          # keep as float so isnan works
        arr = arr[~np.isnan(arr)]                   # drop NaN sentinels
        arr = arr.astype(int)                        # now safe to cast
        return arr[(arr >= 0) & (arr < n)]           # clamp to valid range

    scr_peaks  = _clean_indices(info.get("SCR_Peaks",  []), len(eda))
    scr_onsets = _clean_indices(info.get("SCR_Onsets", []), len(eda))

    if len(scr_peaks):
        axes[1].scatter(scr_peaks / fs,
                        signals["EDA_Phasic"].values[scr_peaks],
                        color="#1f77b4", s=40, zorder=5, label="SCR Peaks")
    if len(scr_onsets):
        axes[1].scatter(scr_onsets / fs,
                        signals["EDA_Phasic"].values[scr_onsets],
                        color="#ff7f0e", s=25, zorder=5, label="SCR Onsets")
    axes[1].set_ylabel("Amplitude (µS)")
    axes[1].set_title("Skin Conductance Response (SCR)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].axhline(0, color="black", lw=0.5, linestyle="--")
    add_label_shading(axes[1], labels, fs)

    # Panel 3 — Tonic (SCL)
    axes[2].plot(t, signals["EDA_Tonic"].values, color="#6a0dad", lw=1.2,
                 label="Tonic Component")
    axes[2].set_ylabel("EDA (µS)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_title("Skin Conductance Level (SCL)")
    axes[2].legend(loc="upper right", fontsize=8)
    add_label_shading(axes[2], labels, fs)

    # ── Legend for label shading ───────────────────────────────────────────────
    present_labels = np.unique(labels)
    patches = [
        mpatches.Patch(color=LABEL_COLOURS[int(l)][0], alpha=0.5,
                       label=LABEL_COLOURS[int(l)][1])
        for l in present_labels if int(l) in LABEL_COLOURS
    ]
    fig.legend(handles=patches, loc="lower center", ncol=len(patches),
               fontsize=9, title="Condition", bbox_to_anchor=(0.5, 0.0))

    plt.suptitle(f"WESAD EDA Analysis — {subject_id}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize WESAD raw EDA for one subject."
    )
    parser.add_argument(
        "wesad_root",
        help="Path to WESAD root directory (e.g. data/raw/WESAD)",
    )
    parser.add_argument(
        "--subject",
        default="S2",
        choices=ALL_SUBJECTS,
        help=f"Subject ID (default: S2). Available: {ALL_SUBJECTS}",
    )
    parser.add_argument(
        "--hz",
        type=int,
        default=1,
        choices=[1, 4],
        help="Plot at 1 Hz (matches ESP32, default) or 4 Hz (original WESAD rate)",
    )
    args = parser.parse_args()
    main(args.wesad_root, args.subject, args.hz)