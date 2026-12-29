"""
export_local_readings.py
------------------------
Local (WiFi) counterpart to export_readings.py. Where that one pulls a user's raw
readings from Firebase, this dumps the readings the local_server stored in SQLite
(LOCAL_STORE_READINGS) to a CSV in the same format as data/sample/synthetic_session.csv
(`batch_id, timestamp_leitura(unix ms), bpm, eda`), so the existing inspection
tools run on local-path data too:

    python -m mindsight.service.export_local_readings                 # all users (one CSV each)
    python -m mindsight.service.export_local_readings --user          # the settings.py ONLY_USER_ID
    python -m mindsight.service.export_local_readings --user <uid>    # a specific user
    python -m mindsight.service.export_local_readings --user <uid> --out my.csv

user_id is the same person as in Firebase (the app sends the same id over both
transports), so bare --user reuses ONLY_USER_ID from settings.py — the uid the
Firebase tools use too.

    python tools/inspect_hr_local.py   data/real/local_<user>.csv
    python tools/inspect_eda_local.py  data/real/local_<user>.csv

Inspect with the LOCAL tools (inspect_hr_local / inspect_eda_local), kept separate
from the Firebase/ESP32 ones (inspect_hr / inspect_eda_real). The local tools read
`eda` as µS directly (the app converts on-device); the Firebase tools convert raw
ADC→µS. Keeping them apart means the local and Firebase paths never share a chart.

Read-only: it only reads the local SQLite store and writes a local CSV.
"""

import os
import argparse

import pandas as pd

from mindsight.service import settings as S
from mindsight.service.local_store import LocalStore

_OUT_DIR = os.path.join("data", "real")
_COLUMNS = ["batch_id", "timestamp_leitura", "bpm", "eda"]


def _readings_frame(rows: list[dict]) -> pd.DataFrame:
    """LocalStore rows ({batch_id, ts, bpm, eda}) → the session-CSV frame."""
    if not rows:
        return pd.DataFrame(columns=_COLUMNS)
    df = pd.DataFrame(rows).rename(columns={"ts": "timestamp_leitura"})
    return df.sort_values("timestamp_leitura").reset_index(drop=True)[_COLUMNS]


def _report_span(df: pd.DataFrame) -> None:
    """Print time span + largest gap, warning if big — the inspection tools resample
    first→last onto a 1 s grid and interpolate across gaps."""
    ts = pd.to_datetime(df["timestamp_leitura"], unit="ms").sort_values()
    span_min = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 60.0
    max_gap = ts.diff().dt.total_seconds().fillna(0).max()
    print(f"    span   : {ts.iloc[0]} → {ts.iloc[-1]}  ({span_min:.1f} min)")
    print(f"    max gap: {max_gap:.0f} s between consecutive readings")
    if max_gap > 120:
        print("    ⚠ large gap — readings are NOT one contiguous session. The inspection "
              "tools interpolate across gaps; narrow the data for a clean view.")


def main(only_user: str | None, out_path: str | None) -> None:
    store = LocalStore(S.LOCAL_DB_PATH)
    users = [only_user] if only_user else store.list_reading_users()
    if not users:
        print(f"No stored readings in {S.LOCAL_DB_PATH}. "
              "Is LOCAL_STORE_READINGS=True and has the server received any batches?")
        return
    if out_path and len(users) > 1:
        raise SystemExit("--out is only valid for a single user; add --user <uid>.")

    os.makedirs(_OUT_DIR, exist_ok=True)
    for uid in users:
        df = _readings_frame(store.fetch_readings(uid))
        if df.empty:
            print(f"\nuser {uid}: no readings — skipped.")
            continue
        safe = uid.replace("/", "_")[:32]
        path = out_path or os.path.join(_OUT_DIR, f"local_{safe}.csv")
        df.to_csv(path, index=False, columns=_COLUMNS)
        print(f"\nuser {uid}: {len(df)} readings → {path}")
        _report_span(df)
    print("\nDone. Inspect with the local tools:\n"
          "    python tools/inspect_hr_local.py   <csv>\n"
          "    python tools/inspect_eda_local.py  <csv>")


_USER_SCOPE_SETTINGS = object()   # sentinel: bare --user → settings.ONLY_USER_ID

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export local-server readings to a session CSV.")
    ap.add_argument("--user", nargs="?", const=_USER_SCOPE_SETTINGS, default=None, metavar="UID",
                    help="scope to one user_id. Bare --user = the ONLY_USER_ID in settings.py; "
                         "--user <uid> = that uid. Omit = all users with stored readings.")
    ap.add_argument("--out", default=None, metavar="PATH",
                    help="output CSV path (single user only; default data/real/local_<user>.csv)")
    args = ap.parse_args()
    user = S.ONLY_USER_ID if args.user is _USER_SCOPE_SETTINGS else args.user
    main(user, args.out)
