"""
pipeline.py
-----------
Stateless evaluation core for the live service: a raw-readings DataFrame →
minute reports. It reuses the serving ESP32 preprocessing, the shared classifier
and the quality policy, so the live path and the offline CLI compute identically
(verified by the offline-parity test).

The service (run.py) fetches a rolling window of readings from Firebase, calls
latest_minute_report() each minute, and writes the result back. Nothing here
imports firebase_admin — this layer is pure compute and testable without a network.
"""

from __future__ import annotations

import pandas as pd

from mindsight import config
from mindsight import features as F
from mindsight import quality
from mindsight.serving.preprocess_esp32 import prepare_readings, resample_1hz, iter_windows
from mindsight.service import report as R


def readings_to_df(readings, batch_id: str, *,
                   ts: str = "ts", bpm: str = "bpm", eda: str = "eda") -> pd.DataFrame:
    """A list of reading dicts → the canonical readings frame
    (batch_id, timestamp_leitura, bpm, eda) that preprocess_esp32 expects.

    Shared by every transport so the frame that reaches the compute core is
    identical regardless of source: the Firebase adapter passes the schema field
    names (settings.READING_*); the local HTTP server uses the defaults (ts/bpm/eda).
    """
    rows = [
        {"batch_id": batch_id,
         "timestamp_leitura": r[ts],
         "bpm": r[bpm],
         "eda": r[eda]}
        for r in readings
    ]
    return pd.DataFrame(rows, columns=["batch_id", "timestamp_leitura", "bpm", "eda"])


def evaluate_readings(df: pd.DataFrame, clf, *, user_id: str, session_id: str,
                      drop_corrupt: bool = False) -> list[dict]:
    """Evaluate every analysis window in `df` → list of minute reports.

    drop_corrupt=False (service default) keeps corrupt windows and flags them
    (flag-and-report). drop_corrupt=True reproduces the offline CLI's behaviour
    and is used by the parity test.
    """
    df = prepare_readings(df)
    t_grid, bpm_1hz, eda_1hz, t0 = resample_1hz(df)
    if len(t_grid) == 0:
        return []

    reports = []
    for w in iter_windows(bpm_1hz, eda_1hz, t0, drop_corrupt=drop_corrupt):
        result = clf.classify(F.extract_features(w["eda_win"], w["bpm_win"]))
        q = quality.assess_window(w["eda_win"], w["bpm_win"])
        reports.append(R.minute_report(w, result, q, user_id=user_id, session_id=session_id))
    return reports


def latest_minute_report(df: pd.DataFrame, clf, *, user_id: str,
                         session_id: str) -> dict | None:
    """The most recent complete window's minute report — what the per-minute tick
    writes back. Returns None if `df` has fewer than one full window of readings."""
    reports = evaluate_readings(df, clf, user_id=user_id, session_id=session_id)
    return reports[-1] if reports else None


def evaluate_batch(df: pd.DataFrame, clf, *, user_id: str, session_id: str,
                   min_bins: int | None = None, eda_is_us: bool = False) -> dict | None:
    """Evaluate ONE device batch (≈ one minute) as a single window.

    A batch is the device's own one-minute grouping; its ~60 readings usually span
    slightly under 60 s, so the strict 60-bin sliding window would drop most
    minutes. The 14 features are aggregate statistics (mean/std/slope/cv/…), valid
    over a short window, so we evaluate the whole batch as one window as long as it
    has at least `min_bins` bins (default config.MIN_WINDOW_BINS). Returns one
    minute report, or None if the batch is too short to be reliable.

    eda_is_us: see prepare_readings. False (default) = `eda` is raw ADC (convert);
    True = `eda` is already µS (local/WiFi path, app converts on-device).
    """
    if min_bins is None:
        min_bins = config.MIN_WINDOW_BINS
    df = prepare_readings(df, eda_is_us=eda_is_us)
    t_grid, bpm_1hz, eda_1hz, t0 = resample_1hz(df)
    if len(t_grid) == 0:
        return None

    bin_sec = config.EDA_AVG_SEC
    eda_b = F.block_average(eda_1hz, native_fs=1.0, bin_sec=bin_sec)
    bpm_b = F.block_average(bpm_1hz, native_fs=1.0, bin_sec=bin_sec)
    n = min(len(eda_b), len(bpm_b))
    if n < min_bins:
        return None
    eda_w, bpm_w = eda_b[:n], bpm_b[:n]

    result = clf.classify(F.extract_features(eda_w, bpm_w))
    q = quality.assess_window(eda_w, bpm_w)
    window = {
        "window_index": 0,
        "window_start_sec": 0,
        "window_start_dt": t0,
        "window_end_dt": t0 + pd.Timedelta(seconds=int(t_grid[-1])),  # actual batch span
        "eda_win": eda_w,
        "bpm_win": bpm_w,
        "corrupt": bool(quality.bpm_window_corrupt(bpm_w)),
    }
    return R.minute_report(window, result, q, user_id=user_id, session_id=session_id)
