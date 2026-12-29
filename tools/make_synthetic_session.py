"""Write a made-up recording in the ESP32 CSV format.

The signals are invented (calm, then aroused, then calm again) so the demo runs without
anyone's biometric data. They say nothing about how accurate the models are.

Run from the repository root:
    python -m tools.make_synthetic_session
"""

import datetime
import pathlib

import numpy as np
import pandas as pd

OUTPUT_PATH = pathlib.Path("data/sample/synthetic_session.csv")
START = datetime.datetime(2026, 1, 1, 10, 0, tzinfo=datetime.timezone.utc)
MINUTES_PER_PHASE = 5
CALM_BPM, AROUSED_BPM = 68.0, 95.0
CALM_EDA_US, AROUSED_EDA_US = 1.0, 5.0


def eda_us_to_adc(eda_us: np.ndarray) -> np.ndarray:
    """Invert mindsight.convert.adc_to_eda_us, rounded to whole ADC counts."""
    adc = (204800.0 - 4096.0 * eda_us) / (100.0 + 2.0 * eda_us)
    return np.clip(np.round(adc), 0, 2047).astype(int)


def main() -> None:
    rng = np.random.default_rng(0)
    phase_s = MINUTES_PER_PHASE * 60
    seconds = np.arange(3 * phase_s)

    # Arousal rises and falls over about a minute at each phase change
    arousal = (1 / (1 + np.exp(-(seconds - phase_s) / 15))
               - 1 / (1 + np.exp(-(seconds - 2 * phase_s) / 15)))
    bpm = CALM_BPM + (AROUSED_BPM - CALM_BPM) * arousal + rng.normal(0, 2, seconds.size)
    eda_us = (CALM_EDA_US + (AROUSED_EDA_US - CALM_EDA_US) * arousal
              + rng.normal(0, 0.03, seconds.size))

    start_ms = int(START.timestamp() * 1000)
    batch_ids = [(START + datetime.timedelta(minutes=int(s // 60))).strftime("%Y-%m-%d_%H-%M-%S")
                 for s in seconds]
    session = pd.DataFrame({
        "batch_id": batch_ids,
        "timestamp_leitura": start_ms + seconds * 1000,
        "bpm": bpm.round(1),
        "eda": eda_us_to_adc(eda_us),
    })
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    session.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(session)} readings to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
