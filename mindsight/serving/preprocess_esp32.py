"""
preprocess_esp32.py
-------------------
ESP32 sensor stream → analysis windows. The serving counterpart to the WESAD
training preprocessing: it takes the device's already-averaged BPM + raw-ADC EDA
export, puts both signals on a regular 1 s grid, block-averages into EDA_AVG_SEC
bins (config.py), and slides the same WINDOW_SEC / STEP_SEC windows training uses.

It deliberately does NOT classify — it yields one window's bins so the caller
(the offline CLI or the live Firebase service) can run the shared feature
extractor + classifier. This is the single ESP32 preprocessing path, reused by
both, so the offline and live results can never drift apart.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from mindsight import config
from mindsight import features as F
from mindsight import quality
from mindsight.convert import adc_to_eda_us

REQUIRED_COLUMNS = {"batch_id", "timestamp_leitura", "bpm", "eda"}


# ── Load + validate raw readings ────────────────────────────────────────────────
def prepare_readings(df: pd.DataFrame, *, eda_is_us: bool = False) -> pd.DataFrame:
    """Validate + parse a raw readings frame (batch_id, timestamp_leitura in ms,
    bpm, eda). Shared by the CSV CLI and the Firebase service, which build the same
    frame from fetched records.

    eda_is_us=False (default): the `eda` column is raw 12-bit Grove GSR ADC and is
    converted to µS here (the ESP32/CSV/Firebase path). eda_is_us=True: the `eda`
    column is ALREADY skin conductance in µS — used by the local (WiFi) path, where
    the app converts on-device, so we must NOT convert again (that would double-convert).
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Readings missing columns: {missing}. Found: {list(df.columns)}")
    df = df.copy()
    df["timestamp_leitura"] = pd.to_datetime(df["timestamp_leitura"], unit="ms")
    df = df.sort_values("timestamp_leitura").reset_index(drop=True)
    df["eda_us"] = (df["eda"].astype("float32") if eda_is_us
                    else adc_to_eda_us(df["eda"].values))
    return df


def load_csv(csv_path: str) -> pd.DataFrame:
    """Read a recorded ESP32 CSV into a prepared readings frame."""
    return prepare_readings(pd.read_csv(csv_path))


# ── Resample to a regular 1 s grid ──────────────────────────────────────────────
def resample_1hz(df: pd.DataFrame):
    """Stitch all batches by absolute time, interpolate onto a 1 s grid.
    Returns (t_grid, bpm_1hz, eda_1hz, t0_abs)."""
    t0    = df["timestamp_leitura"].iloc[0]
    t_raw = (df["timestamp_leitura"] - t0).dt.total_seconds().values
    bpm   = df["bpm"].values.astype(np.float32)
    eda   = df["eda_us"].values.astype(np.float32)
    if len(t_raw) < 2:
        return np.array([]), np.array([]), np.array([]), t0
    t_grid = np.arange(0, int(t_raw[-1]) + 1, 1, dtype=int)
    f_bpm  = interp1d(t_raw, bpm, kind="linear", bounds_error=False,
                      fill_value=(bpm[0], bpm[-1]))
    f_eda  = interp1d(t_raw, eda, kind="linear", bounds_error=False,
                      fill_value=(eda[0], eda[-1]))
    return (t_grid, f_bpm(t_grid).astype(np.float32),
            f_eda(t_grid).astype(np.float32), t0)


# ── Window over EDA_AVG_SEC bins (same grid as training) ────────────────────────
def iter_windows(bpm_1hz, eda_1hz, t0_abs, drop_corrupt: bool = True):
    """Yield one dict per analysis window: window_index, window_start_sec,
    window_start_time (HH:MM:SS), window_start_dt (pd.Timestamp), the EDA_AVG_SEC
    bins for EDA and BPM, and a `corrupt` flag.

    With drop_corrupt=True (default) windows whose BPM is non-physiological (any
    sample <= 0 or > 250 bpm) are skipped — exactly as the original ingest_real
    did, so the offline CLI's classified output is unchanged. The live service
    passes drop_corrupt=False to keep every window and flag it instead (the
    flag-and-report policy), using mindsight.quality for the richer assessment.
    """
    bin_sec = config.EDA_AVG_SEC
    eda_b = F.block_average(eda_1hz, native_fs=1.0, bin_sec=bin_sec)
    bpm_b = F.block_average(bpm_1hz, native_fs=1.0, bin_sec=bin_sec)

    n    = min(len(eda_b), len(bpm_b))
    wpw  = config.bins_per_window()
    step = config.bins_per_step()
    if n < wpw:
        print(f"  Only {n} bins — need {wpw}. Skipping.")
        return

    for i in range((n - wpw) // step + 1):
        s, e = i * step, i * step + wpw
        bpm_win, eda_win = bpm_b[s:e], eda_b[s:e]
        corrupt = quality.bpm_window_corrupt(bpm_win)
        if corrupt and drop_corrupt:
            continue
        t_start_sec = int(round(s * bin_sec))
        yield {
            "window_index":      i,
            "window_start_sec":  t_start_sec,
            "window_start_dt":   t0_abs + pd.Timedelta(seconds=t_start_sec),
            "window_start_time": (t0_abs + pd.Timedelta(seconds=t_start_sec)).strftime("%H:%M:%S"),
            "eda_win":           eda_win,
            "bpm_win":           bpm_win,
            "corrupt":           corrupt,
        }
