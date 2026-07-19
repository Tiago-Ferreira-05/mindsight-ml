"""
run.py
------
The long-running MindSight service. Loads the classifier ONCE, then every
POLL_SECONDS:

  1. fetch unprocessed batches            (firebase_io.fetch_unprocessed_batches)
  2. evaluate each batch (= one minute)   (service.pipeline)
  3. write the result onto the batch + mark processed=True   (idempotent cursor)

On a day boundary it rolls up each seen user's previous day into a daily report,
and on Mondays the previous week — by re-reading processed batches from Firebase
(stateless, restart-safe). A plain stdlib loop drives the cadence; no extra
scheduler dependency. Supervise with systemd, or run by hand while the band is on.

Run from the Machine Learning/ directory:
    python -m mindsight.service.run                 # live
    python -m mindsight.service.run --once          # one tick then exit
    python -m mindsight.service.run --dry-run       # evaluate + print, write NOTHING
Stop with Ctrl-C.
"""

import time
import signal
import argparse
import datetime as dt

from mindsight.serving.inference import MindSightClassifier
from mindsight.service import settings as S
from mindsight.service import pipeline
from mindsight.service import report as R
from mindsight.service import firebase_io as fb

_running = True


def _stop(*_):
    global _running
    _running = False
    print("\nStopping after current tick…")


# ── One batch ───────────────────────────────────────────────────────────────────
def process_batch(batch: dict, clf, dry_run: bool) -> dict | None:
    user_id = batch["user_id"] or "unknown"
    started = dt.datetime.now(dt.timezone.utc)   # report startTime = processing start
    df = fb.batch_readings_df(batch["data"], batch["id"])
    result = pipeline.evaluate_batch(df, clf, user_id=user_id, session_id=batch["id"])
    if not dry_run:
        fb.write_minute_result(batch["user_id"], batch["id"], result, started)
    return result


# ── One tick ────────────────────────────────────────────────────────────────────
def tick(clf, dry_run: bool) -> set[str]:
    """Process all currently-unprocessed batches. Returns the set of user ids seen."""
    batches = fb.fetch_unprocessed_batches()
    users: set[str] = set()
    for b in batches:
        result = process_batch(b, clf, dry_run)
        users.add(b["user_id"] or "unknown")
        if result:
            tag = "DRY " if dry_run else ""
            print(f"  {tag}{b['user_id']}/{b['id']}: {result['label']} "
                  f"p={result['stress_probability']:.3f} "
                  f"conf={result['confidence']} quality={result['signal_quality']}")
        else:
            print(f"  {b['user_id']}/{b['id']}: no full window (batch too short) — marked processed")
    if not batches:
        print(f"[{dt.datetime.now():%H:%M:%S}] no unprocessed batches")
    return users


# ── Daily / weekly rollups (stateless re-read) ──────────────────────────────────
def rollup_day(user_id: str, date: str, dry_run: bool) -> None:
    results = fb.fetch_results_for_user_dates(user_id, [date])
    if not results:
        return
    daily = R.aggregate_day(results, user_id=user_id, date=date)
    if not dry_run:
        fb.write_daily_report(user_id, daily)
    print(f"  ✓ daily {user_id} {date}: {daily['minutes_evaluated']} min, "
          f"stress_fraction={daily['stress_fraction']}")


def rollup_week(user_id: str, monday: dt.date, dry_run: bool) -> None:
    dates = [(monday + dt.timedelta(days=i)).isoformat() for i in range(7)]
    results = fb.fetch_results_for_user_dates(user_id, dates)
    if not results:
        return
    dailies = [R.aggregate_day([r for r in results if r["batch_id"].startswith(d)],
                               user_id=user_id, date=d)
               for d in dates]
    weekly = R.aggregate_week([d for d in dailies if d.get("minutes_evaluated")],
                              user_id=user_id, week_start=monday.isoformat())
    if not dry_run:
        fb.write_weekly_report(user_id, weekly)
    print(f"  ✓ weekly {user_id} week of {monday}: {weekly.get('days_present', 0)} days")


def main() -> None:
    ap = argparse.ArgumentParser(description="MindSight live stress-evaluation service.")
    ap.add_argument("--once", action="store_true", help="run a single tick then exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="evaluate and print, but write nothing back to Firebase")
    args = ap.parse_args()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    clf = MindSightClassifier()  # load models once
    seen_users: set[str] = set()
    current_day = dt.date.today()
    mode = "DRY-RUN (no writes)" if args.dry_run else "live"
    print(f"MindSight service up [{mode}] — every {S.POLL_SECONDS}s. Ctrl-C to stop.")

    while _running:
        started = time.monotonic()
        try:
            seen_users |= tick(clf, args.dry_run)

            today = dt.date.today()
            if today != current_day:
                for uid in seen_users:
                    rollup_day(uid, current_day.isoformat(), args.dry_run)
                    if today.weekday() == 0:
                        rollup_week(uid, today - dt.timedelta(days=7), args.dry_run)
                current_day = today
                seen_users.clear()
        except Exception as e:  # one bad tick must never kill the loop
            print(f"[{dt.datetime.now():%H:%M:%S}] tick error: {e}")

        if args.once:
            break
        elapsed = time.monotonic() - started
        time.sleep(max(0.0, S.POLL_SECONDS - elapsed))


if __name__ == "__main__":
    main()
