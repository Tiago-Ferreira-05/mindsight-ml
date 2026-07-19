"""
report.py
---------
Report schemas + aggregation for the MindSight live service. Pure functions with
no Firebase dependency, so they are fully unit-testable offline.

Three report levels:
  minute  — one per analysis window (the app's live feed)
  daily   — aggregate of one day's minute reports
  weekly  — aggregate of one week's daily reports

The field names here are the contract with the mobile app (the reader). Agree
them with the app developer before wiring firebase_io.py — changing a name later
means changing it in two codebases.
"""

from statistics import mean

import numpy as np
import pandas as pd

from mindsight import config


def minute_report(window: dict, result: dict, q, *, user_id: str, session_id: str) -> dict:
    """Assemble one minute report from a window dict (preprocess_esp32.iter_windows),
    a classifier result (inference.MindSightClassifier.classify) and a QualityResult
    (quality.assess_window).

    Poor signal quality caps confidence at 'low': a stress reading drawn from an
    untrustworthy window must not be presented as confident.
    """
    start = window["window_start_dt"]
    end = window.get("window_end_dt") or (start + pd.Timedelta(seconds=config.WINDOW_SEC))
    confidence = "low" if q.is_poor else result["confidence"]
    return {
        "user_id": user_id,
        "session_id": session_id,
        "window_index": int(window["window_index"]),
        "ts_start": pd.Timestamp(start).isoformat(),
        "ts_end": pd.Timestamp(end).isoformat(),
        "stress_probability": result["stress_probability"],
        "stress_probability_range": list(result["stress_probability_range"]),
        "label": result["label"],
        "confidence": confidence,
        "model_agreement": bool(result["model_agreement"]),
        "hr_mean_bpm": round(float(np.mean(window["bpm_win"])), 1),
        "eda_mean_us": round(float(np.mean(window["eda_win"])), 4),
        "signal_quality": q.quality,
        "quality_reason": q.reason,
        "valid_fraction": round(float(q.valid_fraction), 3),
        "corrupt": bool(window.get("corrupt", False)),
        "explanation": result["explanation"],
    }


# The ML-derived fields stored in each minute doc. minute_report() above builds
# the full evaluation for logging/quality logic; to_minute_doc() projects it to
# these. The service layer (firebase_io.write_minute_result) then adds the
# processing timestamps startTime/endTime, so the stored doc is:
#     { stress_probability, signal_quality, startTime, endTime }
MINUTE_PUBLIC_FIELDS = ("stress_probability", "signal_quality")


def to_minute_doc(report: dict) -> dict:
    """Project the full internal evaluation to the ML fields the app stores/reads."""
    return {k: report[k] for k in MINUTE_PUBLIC_FIELDS}


# ── Rollups: summarise the stored 2-field minute docs ───────────────────────────
# Each `result` here is a stored minute doc {stress_probability, signal_quality}
# with its batch id added under "batch_id" (id is "YYYY-MM-DD_HH-MM-SS", so it
# carries the date+time). No label/confidence — those aren't stored anymore.

def aggregate_day(results: list[dict], *, user_id: str | None = None,
                  date: str | None = None) -> dict:
    """Roll a day's minute docs into a probability + quality summary."""
    if not results:
        return {"user_id": user_id, "date": date, "minutes_evaluated": 0}

    n = len(results)
    probs = [r["stress_probability"] for r in results]
    poor = sum(1 for r in results if r.get("signal_quality") == "poor")
    peak_idx = int(np.argmax(probs))

    by_hour: dict[str, list[float]] = {}
    for r in results:
        bid = r.get("batch_id", "")
        by_hour.setdefault(bid[11:13] if len(bid) >= 13 else "??", []).append(r["stress_probability"])
    hourly = [
        {"hour": h, "minutes": len(v), "mean_stress_probability": round(mean(v), 4)}
        for h, v in sorted(by_hour.items())
    ]

    return {
        "user_id": user_id,
        "date": date or results[0].get("batch_id", "")[:10] or None,
        "minutes_evaluated": n,
        "mean_stress_probability": round(mean(probs), 4),
        "peak_stress_probability": round(max(probs), 4),
        "peak_batch": results[peak_idx].get("batch_id"),
        "poor_quality_minutes": poor,
        "poor_quality_fraction": round(poor / n, 3),
        "hourly_breakdown": hourly,
    }


def aggregate_week(daily_reports: list[dict], *, user_id: str | None = None,
                   week_start: str | None = None) -> dict:
    """Roll a week's daily summaries into a weekly summary."""
    days = [d for d in daily_reports if d.get("minutes_evaluated")]
    if not days:
        return {"user_id": user_id, "week_start": week_start, "days_present": 0}

    means = [d["mean_stress_probability"] for d in days]
    worst = max(days, key=lambda d: d["mean_stress_probability"])

    trend = "flat"
    if len(means) >= 2:
        if means[-1] > means[0] + 0.05:
            trend = "rising"
        elif means[-1] < means[0] - 0.05:
            trend = "falling"

    return {
        "user_id": user_id or days[0].get("user_id"),
        "week_start": week_start or days[0]["date"],
        "days_present": len(days),
        "mean_daily_stress_probability": round(mean(means), 4),
        "worst_day": {"date": worst["date"],
                      "mean_stress_probability": worst["mean_stress_probability"]},
        "trend": trend,
        "per_day": [
            {"date": d["date"], "mean_stress_probability": d["mean_stress_probability"],
             "minutes_evaluated": d["minutes_evaluated"]}
            for d in days
        ],
    }
