"""
ingest_cli.py
-------------
Offline batch tool: run Layer 2 over a recorded ESP32 CSV and write a per-window
results CSV. Behaviour-compatible with the old src/ingest_real.py, now built on
the shared serving preprocessing (preprocess_esp32) + classifier (inference).

Usage:
    python -m mindsight.serving.ingest_cli data/sample/synthetic_session.csv
    python -m mindsight.serving.ingest_cli data/sample/synthetic_session.csv --out results/my_run.csv
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd

from mindsight import config
from mindsight import features as F
from mindsight.serving.preprocess_esp32 import load_csv, resample_1hz, iter_windows
from mindsight.serving.inference import MindSightClassifier

warnings.filterwarnings("ignore", category=UserWarning)


def main(csv_path: str, out_path: str):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    df = load_csv(csv_path)
    print(f"Loaded {len(df)} rows, {df['batch_id'].nunique()} batch(es), "
          f"{df['timestamp_leitura'].min()} → {df['timestamp_leitura'].max()}")
    clf = MindSightClassifier()

    session_label = os.path.splitext(os.path.basename(csv_path))[0]
    t_grid, bpm_1hz, eda_1hz, t0_abs = resample_1hz(df)
    if len(t_grid) == 0:
        print("Too few samples to resample. Exiting.")
        return

    print(f"Session: {len(t_grid)}s ({len(t_grid)/60:.1f} min) "
          f"| EDA {eda_1hz.min():.3f}–{eda_1hz.max():.3f} µS "
          f"| BPM {bpm_1hz.min():.0f}–{bpm_1hz.max():.0f} "
          f"| EDA_AVG_SEC={config.EDA_AVG_SEC}s")

    rows = []
    for w in iter_windows(bpm_1hz, eda_1hz, t0_abs):
        result = clf.classify(F.extract_features(w["eda_win"], w["bpm_win"]))
        rows.append({
            "session":            session_label,
            "window_index":       w["window_index"],
            "window_start_sec":   w["window_start_sec"],
            "window_start_time":  w["window_start_time"],
            "stress_probability": result["stress_probability"],
            "stress_prob_low":    result["stress_probability_range"][0],
            "stress_prob_high":   result["stress_probability_range"][1],
            "label":              result["label"],
            "confidence":         result["confidence"],
            "model_agreement":    result["model_agreement"],
            "rf_prob":            result["raw"]["rf_prob"],
            "svm_prob":           result["raw"]["svm_prob"],
            "eda_mean_us":        round(float(np.mean(w["eda_win"])), 4),
            "hr_mean_bpm":        round(float(np.mean(w["bpm_win"])), 1),
            "hr_std_bpm":         round(float(np.std(w["bpm_win"])),  2),
        })

    if not rows:
        print("\nNo windows classified.")
        return

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_path, index=False)
    print(f"\n✓ Results → {out_path}  ({len(results_df)} windows)")

    print("\n" + "=" * 55 + "\n  INFERENCE SUMMARY\n" + "=" * 55)
    for label in ["stress", "normal_activity"]:
        c = (results_df["label"] == label).sum()
        print(f"  {label:<20s} {c:4d} windows  ({100*c/len(results_df):.1f}%)")
    print(f"\n  Mean stress probability : {results_df['stress_probability'].mean():.3f}")
    print(f"  High-confidence windows : "
          f"{(results_df['confidence'] == 'high').sum()} / {len(results_df)}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MindSight Layer 2 on an ESP32 CSV.")
    parser.add_argument("csv_path", help="CSV: batch_id, timestamp_leitura, bpm, eda")
    parser.add_argument("--out", default=os.path.join("results", "real_inference_results.csv"))
    args = parser.parse_args()
    main(args.csv_path, args.out)
