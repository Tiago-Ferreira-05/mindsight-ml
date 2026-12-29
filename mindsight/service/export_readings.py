"""
export_readings.py
------------------
READ-ONLY exporter: pull a user's batches from Firebase and write their raw readings
to a CSV identical in format to data/sample/synthetic_session.csv
(`batch_id, timestamp_leitura(unix ms), bpm, eda(raw ADC)`), so the existing inspection
tools run on real Firebase data UNCHANGED:

    python -m mindsight.service.export_readings --user
    python tools/inspect_hr.py        data/real/firebase_<uid>.csv
    python tools/inspect_eda_real.py  data/real/firebase_<uid>.csv

Scope: `--user` works like the maintenance tools — omit = all users; bare `--user` = the
ONLY_USER_ID set in settings.py; `--user <uid>` = that uid. The ONLY_START/ONLY_END time
window in settings.py also applies, so you can export one contiguous session.

It only READS Firebase and writes a local CSV — nothing is written back.

    python -m mindsight.service.export_readings --user                 # the settings.py user
    python -m mindsight.service.export_readings --user --out my.csv     # custom path
    python -m mindsight.service.export_readings --user 4PvR9…           # a specific uid
    python -m mindsight.service.export_readings                         # all users (one CSV each)
"""

import os
import argparse

import pandas as pd

from mindsight.service import settings as S
from mindsight.service import firebase_io as fb

_OUT_DIR = os.path.join("data", "real")
_COLUMNS = ["batch_id", "timestamp_leitura", "bpm", "eda"]


def _group_by_user(batches: list[dict]) -> dict[str, list[dict]]:
    by_user: dict[str, list[dict]] = {}
    for b in batches:
        by_user.setdefault(b["user_id"], []).append(b)
    return by_user


def _readings_frame(user_batches: list[dict]) -> pd.DataFrame:
    """Concatenate every batch's readings into one session frame, sorted by time."""
    frames = [fb.batch_readings_df(b["data"], b["id"]) for b in user_batches]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=_COLUMNS)
    return df.sort_values("timestamp_leitura").reset_index(drop=True)


def _report_span(df: pd.DataFrame) -> None:
    """Print time span + the largest gap between consecutive readings, warning if big —
    the inspection tools resample first→last onto a 1 s grid and interpolate across gaps,
    so a span across days makes a huge, misleading continuous signal."""
    ts = pd.to_datetime(df["timestamp_leitura"], unit="ms").sort_values()
    span_min = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 60.0
    gap_s = ts.diff().dt.total_seconds().fillna(0)
    max_gap = gap_s.max()
    print(f"    span   : {ts.iloc[0]} → {ts.iloc[-1]}  ({span_min:.1f} min)")
    print(f"    max gap: {max_gap:.0f} s between consecutive readings")
    if max_gap > 120:  # > 2 min: batches aren't a single contiguous run
        print("    ⚠ large gap — readings are NOT one contiguous session. The inspection "
              "tools interpolate across gaps; narrow with ONLY_START/ONLY_END in settings.py "
              "for a clean view.")


def main(only_user: str | None, out_path: str | None) -> None:
    batches = fb.fetch_batches(only_user, processed=None, limit=None)
    if not batches:
        scope = f"user {only_user}" if only_user else "all users"
        print(f"No batches found [{scope}] (check the time window in settings.py).")
        return

    by_user = _group_by_user(batches)
    if out_path and len(by_user) > 1:
        raise SystemExit("--out is only valid for a single user; drop it or pass --user.")

    os.makedirs(_OUT_DIR, exist_ok=True)
    for uid, user_batches in by_user.items():
        df = _readings_frame(user_batches)
        path = out_path or os.path.join(_OUT_DIR, f"firebase_{uid[:8]}.csv")
        df.to_csv(path, index=False, columns=_COLUMNS)
        print(f"\nuser {uid}: {len(user_batches)} batch(es), {len(df)} readings → {path}")
        _report_span(df)
    print("\nDone. Inspect with:\n"
          "    python tools/inspect_hr.py       <csv>\n"
          "    python tools/inspect_eda_real.py <csv>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export Firebase batch readings to a session CSV.")
    ap.add_argument("--user", nargs="?", const=fb.USER_SCOPE_SETTINGS, default=None, metavar="UID",
                    help="scope to one user. Bare --user = the ONLY_USER_ID set in settings.py; "
                         "--user <uid> = that uid. Omit = all users (one CSV each).")
    ap.add_argument("--out", default=None, metavar="PATH",
                    help="output CSV path (single user only; default data/real/firebase_<uid>.csv)")
    args = ap.parse_args()
    main(fb.resolve_user_scope(args.user), args.out)
