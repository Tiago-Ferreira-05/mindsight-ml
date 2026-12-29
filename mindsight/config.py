"""
config.py
---------
Single source of truth for the MindSight Layer-2 signal pipeline.

The ESP32 firmware smooths the (wrist) EDA by AVERAGING the raw signal over a
fixed window before exporting one value. That averaging window is the one knob
that determines the effective sampling rate of every downstream feature — so it
lives here and nowhere else. Change EDA_AVG_SEC and the whole pipeline (WESAD
training *and* ESP32 inference) moves together, in parity.

WESAD is processed to *emulate* this device behaviour: its native-rate wrist
signals are block-averaged into the same EDA_AVG_SEC bins the ESP32 produces,
so training features are computed exactly like inference features.
"""

# ── The knob ──────────────────────────────────────────────────────────────────
# Seconds of raw signal the device averages into one exported sample.
# 1.0 → one value per second (current firmware). Increase for a noisier sensor.
# Overridable via env var so the averaging window can be swept without edits:
#   MINDSIGHT_EDA_AVG_SEC=3 python -m mindsight.training.preprocess_wesad ...
import os as _os
EDA_AVG_SEC = float(_os.environ.get("MINDSIGHT_EDA_AVG_SEC", 1.0))

# ── Windowing (seconds) ─────────────────────────────────────────────────────────
WINDOW_SEC = 60     # analysis window length
STEP_SEC   = 30     # hop (50 % overlap)

# Minimum bins for the live service to evaluate a device batch as one window. A
# 60-reading ESP32 batch usually spans <60 s → ~58 bins, so requiring a full
# WINDOW_SEC would drop most minutes; the aggregate features are valid over a
# shorter span, so we accept at least half a window. Env-overridable.
MIN_WINDOW_BINS = int(_os.environ.get(
    "MINDSIGHT_MIN_WINDOW_BINS", max(2, round(0.5 * WINDOW_SEC / EDA_AVG_SEC))))

# ── WESAD native wrist sampling rates (Empatica E4) ─────────────────────────────
FS_BVP_NATIVE   = 64    # Hz — blood volume pulse → heart rate
FS_EDA_NATIVE   = 4     # Hz — electrodermal activity
FS_LABEL_NATIVE = 700   # Hz — protocol labels (chest device clock)

# ── WESAD label mapping ─────────────────────────────────────────────────────────
# 0=undefined, 1=baseline, 2=stress, 3=amusement, 4=meditation
STRESS_LABEL     = 2
NONSTRESS_LABELS = (1, 3)          # baseline + amusement; 0 and 4 dropped

ALL_SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9",
                "S10", "S11", "S13", "S14", "S15", "S16", "S17"]

# ── Heart-rate sanity bounds ────────────────────────────────────────────────────
# neurokit's per-sample PPG rate has beat-detection artifacts (spurious 25 / 200
# bpm spikes). The MAX30102 firmware reports a bounded, smoothed BPM, so we clip
# the emulated rate to a physiological range to match the device's export.
HR_MIN_BPM = 40
HR_MAX_BPM = 180

# ── Signal-quality policy (mindsight/quality.py) ────────────────────────────────
# Two tiers:
#   1. CORRUPT — physically impossible / garbage samples. Windows containing any
#      corrupt sample are hard-dropped before classification (preserves the long-
#      standing ingest behaviour). These bounds are wider than the sanity bounds
#      above on purpose: 0 bpm is a sensor dropout, >250 bpm is impossible.
HR_CORRUPT_MIN_BPM = 0      # bpm <= this is impossible (dropout / no contact)
HR_CORRUPT_MAX_BPM = 250    # bpm >  this is impossible
#   2. POOR — values that may be real but are untrustworthy. The window is still
#      classified; the result is flagged so the app (and confidence) can react.
HR_MAX_INVALID_FRACTION  = 0.20   # >20% of bins outside [HR_MIN_BPM, HR_MAX_BPM] → poor
HR_FLATLINE_STD_BPM      = 0.5    # window std below this → stuck/flatlined sensor
HR_MAX_SLEW_BPM          = 40.0   # |bin-to-bin| jump above this → beat-detection spike
EDA_FLATLINE_STD_US      = 0.01   # window std below this → disconnected electrode
EDA_SAT_FLOOR_US         = 0.0015 # at/below the 0.001 µS clip floor → ADC railed high
EDA_MAX_INVALID_FRACTION = 0.20   # >20% of bins saturated → poor


def bins_per_window() -> int:
    """Number of EDA_AVG_SEC bins that fit in one analysis window."""
    return max(2, int(round(WINDOW_SEC / EDA_AVG_SEC)))


def bins_per_step() -> int:
    return max(1, int(round(STEP_SEC / EDA_AVG_SEC)))
