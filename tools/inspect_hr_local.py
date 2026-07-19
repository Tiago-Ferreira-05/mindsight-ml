"""
inspect_hr_local.py
-------------------
Visual signal-quality "teste" for heart rate from a LOCAL (WiFi) export
(data/real/local_<user>.csv, produced by mindsight.service.export_local_readings).
The local counterpart to inspect_hr.py — kept deliberately separate so the local
and Firebase paths never share a chart tool; they share only the processing core
(mindsight.config / quality / features and the 1 Hz resampler).

The only behavioural difference from inspect_hr.py is that the `eda` column here is
already skin conductance in µS (the app converts on-device), so it is used as-is and
NOT run through the Grove ADC→µS conversion. HR itself is identical either way.

Usage:
    python tools/inspect_hr_local.py data/real/local_<user>.csv
    python tools/inspect_hr_local.py data/real/local_<user>.csv --save results/plots/hr_local.png
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# make the mindsight package importable when run as `python tools/inspect_hr_local.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindsight import config
from mindsight import quality
from mindsight import features as F
from mindsight.serving.preprocess_esp32 import resample_1hz   # pure 1 Hz resampler (shared processing)


def load_csv_us(csv_path: str) -> pd.DataFrame:
    """Load a local export. `eda` is already µS, so set eda_us directly — no ADC→µS."""
    df = pd.read_csv(csv_path)
    df["timestamp_leitura"] = pd.to_datetime(df["timestamp_leitura"], unit="ms")
    df = df.sort_values("timestamp_leitura").reset_index(drop=True)
    df["eda_us"] = df["eda"].astype(np.float32)
    return df


def _shade(ax, t, mask, color, label):
    """Shade contiguous True runs of `mask` along time axis `t`."""
    n = len(mask)
    i = 0
    labelled = False
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            ax.axvspan(t[i], t[min(j, n - 1)], color=color, alpha=0.25,
                       label=(None if labelled else label))
            labelled = True
            i = j
        else:
            i += 1


def window_quality_summary(bpm_1hz, eda_1hz):
    """Count good / poor / corrupt windows over the same grid the classifier uses."""
    bin_sec = config.EDA_AVG_SEC
    eda_b = F.block_average(eda_1hz, native_fs=1.0, bin_sec=bin_sec)
    bpm_b = F.block_average(bpm_1hz, native_fs=1.0, bin_sec=bin_sec)
    n    = min(len(eda_b), len(bpm_b))
    wpw  = config.bins_per_window()
    step = config.bins_per_step()

    counts = {"good": 0, "poor": 0, "corrupt": 0}
    flag_tally: dict[str, int] = {}
    if n < wpw:
        return counts, flag_tally

    for i in range((n - wpw) // step + 1):
        s, e = i * step, i * step + wpw
        bw = bpm_b[s:e]
        if quality.bpm_window_corrupt(bw):
            counts["corrupt"] += 1
            continue
        q = quality.assess_hr(bw)
        counts["poor" if q.is_poor else "good"] += 1
        for fl in q.flags:
            flag_tally[fl] = flag_tally.get(fl, 0) + 1
    return counts, flag_tally


def main(csv_path: str, save_path: str | None):
    df = load_csv_us(csv_path)
    t_grid, bpm_1hz, eda_1hz, _t0 = resample_1hz(df)
    if len(t_grid) == 0:
        raise ValueError("Insufficient data for resampling.")

    t_min = t_grid / 60.0
    dropout    = bpm_1hz <= config.HR_CORRUPT_MIN_BPM
    out_range  = ((bpm_1hz < config.HR_MIN_BPM) | (bpm_1hz > config.HR_MAX_BPM)) & ~dropout
    spikes     = np.zeros_like(bpm_1hz, dtype=bool)
    if len(bpm_1hz) > 1:
        d = np.abs(np.diff(bpm_1hz, prepend=bpm_1hz[0]))
        spikes = d > config.HR_MAX_SLEW_BPM

    # ── Text summary (prints even with no display) ──────────────────────────────
    counts, flag_tally = window_quality_summary(bpm_1hz, eda_1hz)
    n_win = sum(counts.values())
    print(f"\nHR quality (local) — {os.path.basename(csv_path)}")
    print(f"  Samples (1 Hz)   : {len(bpm_1hz)}  ({len(bpm_1hz)/60:.1f} min)")
    print(f"  BPM range        : {bpm_1hz.min():.0f}–{bpm_1hz.max():.0f}")
    print(f"  Dropout (<=0)    : {dropout.mean()*100:.1f}% of samples")
    print(f"  Out of [{config.HR_MIN_BPM},{config.HR_MAX_BPM}] : {out_range.mean()*100:.1f}% of samples")
    print(f"  Spikes (>{config.HR_MAX_SLEW_BPM:.0f} bpm jump) : {int(spikes.sum())} samples")
    if n_win:
        print(f"  Windows          : {counts['good']} good, {counts['poor']} poor, "
              f"{counts['corrupt']} corrupt (of {n_win})")
        if flag_tally:
            print(f"  Poor-window flags: " +
                  ", ".join(f"{k}×{v}" for k, v in sorted(flag_tally.items())))

    # ── Plot ────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(t_min, bpm_1hz, color="#1B9E77", lw=0.9, label="HR (1 Hz)")
    ax.axhline(config.HR_MIN_BPM, color="gray", lw=1, ls="--")
    ax.axhline(config.HR_MAX_BPM, color="gray", lw=1, ls="--",
               label=f"physiological band [{config.HR_MIN_BPM}, {config.HR_MAX_BPM}]")
    _shade(ax, t_min, dropout,   "#d62728", "dropout (≤0)")
    _shade(ax, t_min, out_range, "#ff7f0e", "out of range")
    if spikes.any():
        ax.scatter(t_min[spikes], bpm_1hz[spikes], color="#9467bd", s=18, zorder=5,
                   label="spike")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Heart rate (bpm)")
    ax.set_title(f"HR signal quality (local/WiFi) — {os.path.basename(csv_path)}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"\n  Saved → {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect HR signal quality from a LOCAL export CSV.")
    parser.add_argument("csv_path", help="CSV: batch_id, timestamp_leitura, bpm, eda (eda in µS)")
    parser.add_argument("--save", default=None, help="Save PNG instead of opening a window")
    args = parser.parse_args()
    if args.save:
        matplotlib.use("Agg")
    main(args.csv_path, args.save)
