"""
firebase_io.py
--------------
The ONLY module that talks to Firebase. Everything Firebase-specific lives here,
so a schema change or a product swap is a one-file edit and never touches the ML
or report code. `firebase_admin` is imported lazily inside _init() so this module
imports fine (and the rest of the service is unit-testable) without the SDK.

Real schema (discovered 2026-06-25): Firestore.
    users/{uid}/batches/{batchId}
        readings: [ {ts: unix_ms, bpm: float, eda: raw_adc}, … 60 per batch ]
        processed: bool        ← our idempotent cursor: pick up processed==False
        userId, source, startTime, endTime, createdAt, sessionType, readingCount

One batch = one minute. We fetch unprocessed batches (per-user query), evaluate
each, write the minute report to users/{uid}/reports/{batchId} and set
processed=True on the batch. No separate cursor doc is needed — the flag is
restart-safe.
"""

from datetime import datetime, timezone

import pandas as pd

from mindsight.service import settings as S
from mindsight.service import report as R
from mindsight.service import pipeline

_db = None  # cached Firestore client


def _init():
    global _db
    if _db is not None:
        return _db
    if S.FIREBASE_PRODUCT != "firestore":
        raise NotImplementedError(
            f"firebase_io implements Firestore; settings has "
            f"MINDSIGHT_FB_PRODUCT={S.FIREBASE_PRODUCT!r}.")
    import firebase_admin
    from firebase_admin import credentials, firestore

    if not firebase_admin._apps:
        if S.CREDENTIALS_PATH:
            firebase_admin.initialize_app(credentials.Certificate(S.CREDENTIALS_PATH))
        else:
            firebase_admin.initialize_app()  # application-default credentials
    _db = firestore.client()
    return _db


def _filter(field, op, value):
    """Build a Firestore filter, preferring the non-deprecated FieldFilter API."""
    try:
        from google.cloud.firestore_v1 import FieldFilter
        return {"filter": FieldFilter(field, op, value)}
    except Exception:  # very old client — fall back to positional args
        return {"field_path": field, "op_string": op, "value": value}


# ── User scope ──────────────────────────────────────────────────────────────────
def user_refs(only_user: str | None = None) -> list:
    """The user docs to operate on: just `only_user` if given, else every user.
    Callers decide where `only_user` comes from (the service passes
    settings.ONLY_USER_ID; the maintenance tools pass their resolved --user)."""
    users = _init().collection(S.USERS_COLLECTION)
    return [users.document(only_user)] if only_user else list(users.list_documents())


# argparse `const` for a bare `--user` (no value) → "use the settings user".
USER_SCOPE_SETTINGS = "\x00from-settings\x00"


def resolve_user_scope(value: str | None) -> str | None:
    """Map an argparse --user value to a uid (or None = all users):
        flag omitted      → None  (all users)
        bare --user       → settings.ONLY_USER_ID  (the RUN PROFILE user)
        --user <uid>      → that uid
    """
    if value is None:
        return None
    if value == USER_SCOPE_SETTINGS:
        if not S.ONLY_USER_ID:
            raise SystemExit("--user (no value) needs ONLY_USER_ID set in settings.py.")
        return S.ONLY_USER_ID
    return value


# ── Read: batches ───────────────────────────────────────────────────────────────
def fetch_batches(only_user: str | None = None, processed: bool | None = None,
                  limit: int | None = None) -> list[dict]:
    """Batches in scope, as [{ref, id, user_id, data}, …], chronological per user.

    - `only_user`: a uid, or None for every user (see `user_refs`).
    - `processed`: filter on the flag (True/False), or None for ANY batch.
    - `limit`: cap the total returned, or None for all matching.

    Queried per-user (`users/{uid}/batches`) rather than via a collection-group query —
    a per-collection equality filter uses Firestore's automatic single-field index, so it
    needs no manual index creation. The optional ONLY_START/ONLY_END time window is applied
    in Python on the batch id (a chronological "YYYY-MM-DD_HH-MM-SS" string), which sidesteps
    Firestore's start_at/end_at cursor encoding and works for coarse bounds like "2026-06-25_19"
    too."""
    _init()
    out: list[dict] = []
    for user_ref in user_refs(only_user):
        # order_by("__name__") = by document id ascending → chronological (oldest first).
        q = user_ref.collection(S.BATCHES_SUBCOLLECTION)
        if processed is not None:
            q = q.where(**_filter(S.PROCESSED_FIELD, "==", processed))
        q = q.order_by("__name__")
        windowed = bool(S.ONLY_START or S.ONLY_END)
        # No window + a limit → cap at the query level (cheapest). With a window we filter
        # the ordered stream in Python (see docstring).
        if limit is not None and not windowed:
            q = q.limit(limit - len(out))
        for snap in q.stream():
            bid = snap.id
            if S.ONLY_START and bid < S.ONLY_START:
                continue                                  # before the window — skip
            if S.ONLY_END and bid > S.ONLY_END and not bid.startswith(S.ONLY_END):
                break                                     # past the window — ids only grow
            d = snap.to_dict() or {}
            out.append({
                "ref": snap.reference,
                "id": bid,
                "user_id": d.get(S.USERID_FIELD) or user_ref.id,
                "data": d,
            })
            if limit is not None and len(out) >= limit:
                break
        if limit is not None and len(out) >= limit:
            break
    return out


def fetch_unprocessed_batches(limit: int | None = None) -> list[dict]:
    """Unprocessed batches in the configured scope (settings.ONLY_USER_ID + time window),
    oldest first, capped at BATCH_LIMIT. Thin wrapper over `fetch_batches`."""
    return fetch_batches(S.ONLY_USER_ID, processed=False, limit=limit or S.BATCH_LIMIT)


def batch_readings_df(batch_data: dict, batch_id: str) -> pd.DataFrame:
    """The batch's `readings` array → the canonical readings frame
    (batch_id, timestamp_leitura, bpm, eda) that preprocess_esp32 expects.
    Delegates to the shared `pipeline.readings_to_df`, mapping the Firestore
    reading-element field names onto the canonical columns."""
    return pipeline.readings_to_df(
        batch_data.get(S.READINGS_ARRAY_FIELD, []), batch_id,
        ts=S.READING_TS, bpm=S.READING_BPM, eda=S.READING_EDA)


# ── Write: results ──────────────────────────────────────────────────────────────
def _reports_col(user_id: str):
    return (_init().collection(S.USERS_COLLECTION).document(user_id)
                   .collection(S.REPORTS_SUBCOLLECTION))


def _aggregates_doc(user_id: str):
    return _reports_col(user_id).document(S.AGGREGATES_DOC)


def write_minute_result(user_id: str, batch_id: str, result: dict | None,
                        started: datetime) -> None:
    """Mark the batch processed (the cursor) and, if a result was produced, write the
    minute report to users/{uid}/reports/{batchId}. Addressed by (user_id, batch_id)
    so this satisfies the transport-agnostic `store.ReportStore` interface — the
    Firestore batch/report refs are reconstructed here, internal to the adapter.

    Stored doc = { stress_probability, signal_quality, startTime, endTime } where
    startTime is when this machine began processing the batch (passed in) and
    endTime is captured here, immediately before the write (the send moment). Both
    are tz-aware UTC datetimes → firebase-admin stores them as Firestore Timestamps.
    The result is NOT copied onto the batch. `result` may be None (batch too short)
    — we still mark processed so it is not retried forever."""
    from firebase_admin import firestore
    batch_ref = (_init().collection(S.USERS_COLLECTION).document(user_id)
                        .collection(S.BATCHES_SUBCOLLECTION).document(batch_id))
    batch_ref.set({S.PROCESSED_FIELD: True, "processedAt": firestore.SERVER_TIMESTAMP},
                  merge=True)
    if result is None:
        return
    doc = R.to_minute_doc(result)
    doc["startTime"] = started
    doc["endTime"] = datetime.now(timezone.utc)
    _reports_col(user_id).document(batch_id).set(doc)


def write_daily_report(user_id: str, report: dict) -> None:
    (_aggregates_doc(user_id).collection(S.DAILY_SUBCOLLECTION)
                             .document(report["date"]).set(report))


def write_weekly_report(user_id: str, report: dict) -> None:
    (_aggregates_doc(user_id).collection(S.WEEKLY_SUBCOLLECTION)
                             .document(report["week_start"]).set(report))


# ── Read-back: minute reports for daily/weekly rollups ──────────────────────────
def fetch_results_for_user_dates(user_id: str, dates: list[str]) -> list[dict]:
    """Minute reports for a user whose doc id (== batchId, e.g. '2026-06-01_14-24-42')
    starts with one of the given YYYY-MM-DD dates. Reads from the reports
    subcollection; the fieldless `_aggregates` doc is skipped automatically."""
    wanted = tuple(dates)
    out = []
    for snap in _reports_col(user_id).stream():
        if snap.id.startswith(wanted):
            out.append({"batch_id": snap.id, **(snap.to_dict() or {})})
    return out
