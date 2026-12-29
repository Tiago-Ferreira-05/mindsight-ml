"""
store.py
--------
The transport-agnostic storage interface for the MindSight service.

Ingestion differs between transports (Firebase = poll for unprocessed batches;
local = an HTTP server the app POSTs to), so it is NOT abstracted here. The
storage / read-back leg, however, has the same shape everywhere, so both the
Firestore adapter (firebase_io) and the SQLite adapter (local_store) implement
this `ReportStore` Protocol. run.py and local_server.py depend only on it.

A minute report is addressed by (user_id, batch_id) — batch_id is the
"YYYY-MM-DD_HH-MM-SS" id, so it also carries the date used by the daily/weekly
rollups. `result` is the full internal evaluation dict from
pipeline.evaluate_batch; implementations project it with report.to_minute_doc.
`result` may be None (batch too short) — implementations must tolerate it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class ReportStore(Protocol):
    def write_minute_result(self, user_id: str, batch_id: str,
                            result: dict | None, started: datetime) -> None:
        """Persist one minute report. `started` is when processing began; the
        implementation records the send/write moment as the end time."""
        ...

    def write_daily_report(self, user_id: str, report: dict) -> None:
        """Persist a daily rollup (report dict from report.aggregate_day)."""
        ...

    def write_weekly_report(self, user_id: str, report: dict) -> None:
        """Persist a weekly rollup (report dict from report.aggregate_week)."""
        ...

    def fetch_results_for_user_dates(self, user_id: str,
                                     dates: list[str]) -> list[dict]:
        """Stored minute docs whose batch_id starts with one of `dates`
        (YYYY-MM-DD), each as {batch_id, stress_probability, signal_quality}.
        This is what aggregate_day / aggregate_week consume."""
        ...
