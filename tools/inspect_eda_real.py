"""
inspect_eda_real.py
-------------------
Visual signal-quality "teste" for EDA from a real ESP32 CSV. Resamples the raw
Grove GSR signal onto a 1 s grid, runs NeuroKit2's EDA decomposition, and draws a
clean, labelled 3-panel figure (Raw+Cleaned / SCR phasic / SCL tonic) — the same
style as inspect_eda_wesad.py, with proper EDA (µS) and Time (minutes) axes
instead of NeuroKit's default sample-indexed plot.

This is the Firebase / ESP32 path: the `eda` column is raw Grove GSR ADC and is
converted to µS here. The local (WiFi) path, whose EDA is already µS, has its own
separate tool — tools/inspect_eda_local.py.

Usage:
    python tools/inspect_eda_real.py data/sample/synthetic_session.csv
    python tools/inspect_eda_real.py data/sample/synthetic_session.csv --save results/plots/eda_real.png
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import neurokit2 as nk
from scipy.interpolate import interp1d

# make the mindsight package importable when run as `python tools/inspect_eda_real.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindsight.convert import adc_to_eda_us


def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["timestamp_leitura"] = pd.to_datetime(df["timestamp_leitura"], unit="ms")
    df = df.sort_values(["timestamp_leitura"]).reset_index(drop=True)
    df["eda_us"] = adc_to_eda_us(df["eda"].values)
    return df


def resample_continuous(df: pd.DataFrame) -> np.ndarray:
    t0 = df["timestamp_leitura"].iloc[0]
    t_raw = (df["timestamp_leitura"] - t0).dt.total_seconds().values
    eda_us = df["eda_us"].values.astype(np.float32)

    if len(t_raw) < 2:
        return np.array([])

    t_grid = np.arange(0, int(t_raw[-1]) + 1, 1, dtype=int)
    interp_eda = interp1d(
        t_raw, eda_us, kind="linear", bounds_error=False, fill_value=(eda_us[0], eda_us[-1])
    )
    return interp_eda(t_grid).astype(np.float32)


def _clean_indices(raw, n: int) -> np.ndarray:
    """Strip NeuroKit's NaN sentinels, cast to int, clamp to [0, n) — same guard
    inspect_eda_wesad.py uses so SCR markers never crash on indexing."""
    arr = np.asarray(raw, dtype=float)
    arr = arr[~np.isnan(arr)].astype(int)
    return arr[(arr >= 0) & (arr < n)]


def main(csv_path: str, save_path: str | None):
    df = load_csv(csv_path)
    eda = resample_continuous(df)
    if len(eda) == 0:
        raise ValueError("Insufficient data for resampling.")

    fs = 1  # Hz (resampled grid)
    t_min = np.arange(len(eda)) / fs / 60.0   # x-axis in minutes
    print(f"EDA: {len(eda)} samples at {fs} Hz ({len(eda)/60:.1f} min) | "
          f"range {eda.min():.3f}–{eda.max():.3f} µS")

    signals, info = nk.eda_process(eda, sampling_rate=fs)
    phasic = signals["EDA_Phasic"].to_numpy()
    scr_peaks  = _clean_indices(info.get("SCR_Peaks", []),  len(eda))
    scr_onsets = _clean_indices(info.get("SCR_Onsets", []), len(eda))

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # Panel 1 — Raw + Cleaned
    axes[0].plot(t_min, eda,                            color="#cccccc", lw=0.8, label="Raw")
    axes[0].plot(t_min, signals["EDA_Clean"].to_numpy(), color="#6a0dad", lw=1.2, label="Cleaned")
    axes[0].set_ylabel("EDA (µS)")
    axes[0].set_title(f"Raw and Cleaned EDA — {os.path.basename(csv_path)}")
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel 2 — Phasic (SCR)
    axes[1].plot(t_min, phasic, color="#d62728", lw=1.0, label="Phasic Component")
    if len(scr_peaks):
        axes[1].scatter(t_min[scr_peaks], phasic[scr_peaks],
                        color="#1f77b4", s=30, zorder=5, label="SCR Peaks")
    if len(scr_onsets):
        axes[1].scatter(t_min[scr_onsets], phasic[scr_onsets],
                        color="#ff7f0e", s=20, zorder=5, label="SCR Onsets")
    axes[1].axhline(0, color="black", lw=0.5, ls="--")
    axes[1].set_ylabel("Amplitude (µS)")
    axes[1].set_title("Skin Conductance Response (SCR)")
    axes[1].legend(loc="upper right", fontsize=8)

    # Panel 3 — Tonic (SCL)
    axes[2].plot(t_min, signals["EDA_Tonic"].to_numpy(), color="#6a0dad", lw=1.2,
                 label="Tonic Component")
    axes[2].set_ylabel("EDA (µS)")
    axes[2].set_xlabel("Time (minutes)")
    axes[2].set_title("Skin Conductance Level (SCL)")
    axes[2].legend(loc="upper right", fontsize=8)

    plt.suptitle(f"Continuous EDA Analysis — {os.path.basename(csv_path)}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.99])

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect EDA signal quality from an ESP32 CSV.")
    parser.add_argument("csv_path", help="Path to the ESP32 sensor CSV file.")
    parser.add_argument("--save", default=None, help="Save PNG instead of opening a window")
    args = parser.parse_args()
    if args.save:
        matplotlib.use("Agg")
    main(args.csv_path, args.save)
