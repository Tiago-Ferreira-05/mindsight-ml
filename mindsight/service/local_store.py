"""
local_store.py
--------------
SQLite-backed `store.ReportStore` for the local (WiFi) mode. Replaces Firestore
as the persistence layer so daily/weekly rollups and app re-fetch still work
without the cloud — the same role firebase_io plays for the Firebase path.

It stores only what the app reads: the two ML fields per minute
(stress_probability, signal_quality) plus processing timestamps, projected from
the full evaluation with report.to_minute_doc (identical to the Firebase doc).
Daily/weekly aggregation reuses report.aggregate_day / aggregate_week verbatim —
only the persistence verbs differ from firebase_io.

A new connection is opened per call (single file DB, per-minute traffic), so the
store is safe to share across the server's request threads.
"""

from __future__ import annotations

import os
import json
import sqlite3
from datetime import datetime, timezone

from mindsight.service import report as R

_SCHEMA = """
CREATE TABLE IF NOT EXISTS minute_reports (
    user_id            TEXT NOT NULL,
    batch_id           TEXT NOT NULL,
    stress_probability REAL,
    signal_quality     TEXT,
    started            TEXT,
    ended              TEXT,
    PRIMARY KEY (user_id, batch_id)
);
CREATE TABLE IF NOT EXISTS aggregates (
    user_id TEXT NOT NULL,
    kind    TEXT NOT NULL,        -- 'daily' | 'weekly'
    key     TEXT NOT NULL,        -- date (daily) | week_start (weekly)
    json    TEXT NOT NULL,
    PRIMARY KEY (user_id, kind, key)
);
CREATE TABLE IF NOT EXISTS readings (   -- raw samples kept for signal inspection
    user_id  TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    ts       REAL NOT NULL,        -- unix ms
    bpm      REAL,
    eda      REAL                  -- µS (local path; the app converts on-device)
);
CREATE INDEX IF NOT EXISTS idx_readings_user ON readings (user_id, ts);
"""


class LocalStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ── Write: minute reports ────────────────────────────────────────────────
    def write_minute_result(self, user_id: str, batch_id: str,
                            result: dict | None, started: datetime) -> None:
        if result is None:                      # batch too short — nothing to store
            return
        doc = R.to_minute_doc(result)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO minute_reports "
                "(user_id, batch_id, stress_probability, signal_quality, started, ended) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, batch_id, doc["stress_probability"], doc["signal_quality"],
                 started.isoformat(), datetime.now(timezone.utc).isoformat()),
            )

    # ── Write: rollups ───────────────────────────────────────────────────────
    def write_daily_report(self, user_id: str, report: dict) -> None:
        self._write_aggregate(user_id, "daily", report["date"], report)

    def write_weekly_report(self, user_id: str, report: dict) -> None:
        self._write_aggregate(user_id, "weekly", report["week_start"], report)

    def _write_aggregate(self, user_id: str, kind: str, key: str, report: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO aggregates (user_id, kind, key, json) "
                "VALUES (?, ?, ?, ?)",
                (user_id, kind, key, json.dumps(report)),
            )

    # ── Read-back: minute reports for rollups ───────────────────────────────
    def fetch_results_for_user_dates(self, user_id: str,
                                     dates: list[str]) -> list[dict]:
        """Minute docs whose batch_id starts with one of `dates` (YYYY-MM-DD),
        each as {batch_id, stress_probability, signal_quality} — the shape
        report.aggregate_day / aggregate_week consume."""
        if not dates:
            return []
        clause = " OR ".join("batch_id LIKE ?" for _ in dates)
        params = [user_id, *(f"{d}%" for d in dates)]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT batch_id, stress_probability, signal_quality "
                f"FROM minute_reports WHERE user_id = ? AND ({clause}) "
                "ORDER BY batch_id",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Write/read: raw readings (for signal inspection) ────────────────────
    def write_readings(self, user_id: str, batch_id: str,
                       readings: list[dict]) -> None:
        """Store a batch's raw samples ({ts, bpm, eda}). Idempotent per batch:
        re-POSTing the same batch_id replaces its readings (matches the minute
        report's INSERT OR REPLACE), so app retries never duplicate rows."""
        with self._connect() as conn:
            conn.execute("DELETE FROM readings WHERE user_id = ? AND batch_id = ?",
                         (user_id, batch_id))
            conn.executemany(
                "INSERT INTO readings (user_id, batch_id, ts, bpm, eda) "
                "VALUES (?, ?, ?, ?, ?)",
                [(user_id, batch_id, r["ts"], r.get("bpm"), r.get("eda"))
                 for r in readings],
            )

    def fetch_readings(self, user_id: str) -> list[dict]:
        """All stored readings for a user, time-ordered, each as
        {batch_id, ts, bpm, eda} — the shape the CSV exporter writes out."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT batch_id, ts, bpm, eda FROM readings "
                "WHERE user_id = ? ORDER BY ts",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_reading_users(self) -> list[str]:
        """User ids that have any stored readings."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT user_id FROM readings ORDER BY user_id").fetchall()
        return [r["user_id"] for r in rows]

    # ── Read-back: stored aggregates (if previously written) ────────────────
    def fetch_aggregate(self, user_id: str, kind: str, key: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT json FROM aggregates WHERE user_id = ? AND kind = ? AND key = ?",
                (user_id, kind, key),
            ).fetchone()
        return json.loads(row["json"]) if row else None
