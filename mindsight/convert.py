"""
convert.py
----------
Sensor unit conversions shared by every pipeline (single source of truth).

The Grove GSR ADC→µS conversion previously lived, byte-identical, in both
ingest_real.py and plottting_eda.py. It is defined here once so the serving
path, the offline CLI and the inspection "testes" all convert exactly the same
way — a conversion change can never drift between them.
"""

import numpy as np


# ── EDA conversion (Grove GSR datasheet) ────────────────────────────────────────
def adc_to_eda_us(adc: np.ndarray) -> np.ndarray:
    """Raw 12-bit Grove GSR ADC (0–2047) → skin conductance in µS."""
    adc    = np.clip(np.asarray(adc).astype(np.float64), 0, 2047)
    r_skin = (4096.0 + 2.0 * adc) * 10000.0 / (2048.0 - adc)
    eda    = 1_000_000.0 / r_skin
    return np.clip(eda, 0.001, None).astype(np.float32)
