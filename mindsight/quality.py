"""
quality.py
----------
The single home for signal-quality assessment, shared by the serving pipeline,
the offline CLI and the inspection "testes". It consolidates checks that were
previously scattered and inconsistent (an ad-hoc 0–250 bpm reject in ingest plus
a separate 40–180 clip in config) into one policy with two tiers:

  1. CORRUPT  — physically impossible / garbage samples. `bpm_window_corrupt()`
     reproduces the long-standing hard-drop rule exactly, so windows that used to
     be skipped still are (no change to classified output).
  2. POOR     — values that may be real but are untrustworthy (HR dropout/flatline/
     spike, EDA flatline/saturation). The window is still classified; the result
     is flagged via `assess_window()` so the live service can attach
     `signal_quality` / `quality_reason` to the report and downgrade confidence,
     rather than silently dropping the minute (flag-and-report).

All assessment operates on the per-window EDA_AVG_SEC bins already produced by
preprocessing — the same representation features.py consumes — so quality and
features always describe the exact same stretch of signal.
"""

from dataclasses import dataclass, field

import numpy as np

from mindsight import config


@dataclass
class QualityResult:
    quality: str                       # 'good' | 'poor'
    valid_fraction: float              # share of bins inside the trustworthy range
    flags: list[str] = field(default_factory=list)
    reason: str = "ok"

    @property
    def is_poor(self) -> bool:
        return self.quality == "poor"

    def to_dict(self) -> dict:
        return {
            "signal_quality": self.quality,
            "valid_fraction": round(float(self.valid_fraction), 3),
            "flags": list(self.flags),
            "quality_reason": self.reason,
        }


# ── Tier 1: corrupt / impossible ────────────────────────────────────────────────
def bpm_window_corrupt(bpm_win: np.ndarray) -> bool:
    """True if any BPM sample is physically impossible (dropout or out of range).

    This is the exact predicate ingest_real used inline (`bpm <= 0 or bpm > 250`),
    centralized here. Callers that hard-drop windows (the offline CLI / windowing)
    use this so their classified output is unchanged.
    """
    bpm_win = np.asarray(bpm_win)
    return bool(
        np.any(bpm_win <= config.HR_CORRUPT_MIN_BPM)
        or np.any(bpm_win > config.HR_CORRUPT_MAX_BPM)
    )


# ── Tier 2: poor / untrustworthy ────────────────────────────────────────────────
def assess_hr(bpm_bin: np.ndarray) -> QualityResult:
    """Assess one window's HR bins. Flags dropout, flatline and spike artifacts."""
    x = np.asarray(bpm_bin, dtype=np.float64)
    flags, reasons = [], []

    if x.size == 0:
        return QualityResult("poor", 0.0, ["hr_empty"], "no HR samples")

    in_range = (x >= config.HR_MIN_BPM) & (x <= config.HR_MAX_BPM)
    valid_fraction = float(in_range.mean())
    invalid_fraction = 1.0 - valid_fraction

    if valid_fraction == 0.0:
        flags.append("hr_all_invalid")
        reasons.append("HR fully outside physiological range")
    elif invalid_fraction > config.HR_MAX_INVALID_FRACTION:
        flags.append("hr_dropout")
        reasons.append(f"HR dropout {invalid_fraction*100:.0f}% of window")

    if float(np.std(x)) < config.HR_FLATLINE_STD_BPM:
        flags.append("hr_flatline")
        reasons.append("HR flatlined (stuck sensor)")

    max_slew = float(np.max(np.abs(np.diff(x)))) if x.size > 1 else 0.0
    if max_slew > config.HR_MAX_SLEW_BPM:
        flags.append("hr_spike")
        reasons.append(f"HR spike ({max_slew:.0f} bpm jump)")

    quality = "poor" if flags else "good"
    reason = "; ".join(reasons) if reasons else "ok"
    return QualityResult(quality, valid_fraction, flags, reason)


def assess_eda(eda_bin: np.ndarray) -> QualityResult:
    """Assess one window's EDA (µS) bins. Flags flatline and ADC saturation."""
    x = np.asarray(eda_bin, dtype=np.float64)
    flags, reasons = [], []

    if x.size == 0:
        return QualityResult("poor", 0.0, ["eda_empty"], "no EDA samples")

    saturated = x <= config.EDA_SAT_FLOOR_US
    sat_fraction = float(saturated.mean())
    valid_fraction = 1.0 - sat_fraction

    if float(np.std(x)) < config.EDA_FLATLINE_STD_US:
        flags.append("eda_flatline")
        reasons.append("EDA flatlined (electrode likely disconnected)")

    if sat_fraction > config.EDA_MAX_INVALID_FRACTION:
        flags.append("eda_saturated")
        reasons.append(f"EDA saturated {sat_fraction*100:.0f}% of window")

    quality = "poor" if flags else "good"
    reason = "; ".join(reasons) if reasons else "ok"
    return QualityResult(quality, valid_fraction, flags, reason)


def assess_window(eda_bin: np.ndarray, bpm_bin: np.ndarray) -> QualityResult:
    """Combined per-window quality. 'poor' if either signal is poor; the reason
    concatenates both signals' reasons and valid_fraction is the weaker of the two."""
    hr = assess_hr(bpm_bin)
    eda = assess_eda(eda_bin)

    flags = eda.flags + hr.flags
    quality = "poor" if (eda.is_poor or hr.is_poor) else "good"
    valid_fraction = min(eda.valid_fraction, hr.valid_fraction)

    reasons = [r for r in (eda.reason, hr.reason) if r and r != "ok"]
    reason = "; ".join(reasons) if reasons else "ok"
    return QualityResult(quality, valid_fraction, flags, reason)
