"""
local_server.py
---------------
The local (WiFi) ingestion entrypoint — the counterpart to run.py for the
no-cloud path. Where run.py POLLS Firebase for unprocessed batches, this is a
small HTTP server the app POSTs to: the app sends one minute of readings, the PC
evaluates it with the SAME compute core (pipeline.evaluate_batch) and returns the
report in the response. No Firestore, no free-tier quota.

The classifier is loaded ONCE at startup (as in run.py). Reports are persisted to
a local SQLite store (local_store) so daily/weekly rollups and app re-fetch work
offline. Daily/weekly are computed lazily on GET with the same report.aggregate_*
functions the Firebase path uses, so the two transports stay behaviour-identical.

Run from the Machine Learning/ directory:
    python -m mindsight.service.local_server

Contract (see service/README.md §Local mode):
    POST /batch                            {user_id, batch_id, readings:[{ts,bpm,eda}]}
        → {stress_probability, signal_quality, evaluated}
    GET  /reports/daily/{user_id}/{date}        (date = YYYY-MM-DD)
    GET  /reports/weekly/{user_id}/{monday}     (monday = YYYY-MM-DD)
    GET  /health                                → {"status": "ok"}

If settings.LOCAL_AUTH_TOKEN is set, every request must send  X-Auth-Token: <token>.
"""

from __future__ import annotations

import datetime as dt

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from mindsight.serving.inference import MindSightClassifier
from mindsight.service import settings as S
from mindsight.service import pipeline
from mindsight.service import report as R
from mindsight.service.local_store import LocalStore

app = FastAPI(title="MindSight local service", version="1.0")


# Log every 422 (bad request body) to the console with the exact offending field —
# so the cause is visible server-side while integrating the app. Behaviour is
# unchanged; this only adds the print before returning FastAPI's standard 422.
@app.exception_handler(RequestValidationError)
async def _log_validation_error(request: Request, exc: RequestValidationError):
    print(f"⚠ 422 on {request.method} {request.url.path} — invalid body:")
    for err in exc.errors():
        loc = " → ".join(str(p) for p in err.get("loc", []))
        print(f"    {loc}: {err.get('msg')}  (got: {err.get('input')!r})")
    return JSONResponse(status_code=422, content={"detail": exc.errors()})

# Loaded once at import (the server's lifetime), mirroring run.py's startup.
_clf = MindSightClassifier()
_store = LocalStore(S.LOCAL_DB_PATH)


# ── Request models ────────────────────────────────────────────────────────────
class Reading(BaseModel):
    ts: float            # unix ms
    bpm: float
    eda: float           # skin conductance in µS (app converts on-device; see settings.LOCAL_EDA_ALREADY_US)


class BatchIn(BaseModel):
    user_id: str
    batch_id: str        # "YYYY-MM-DD_HH-MM-SS" — carries the minute's date/time
    readings: list[Reading]


# ── Auth (optional shared-secret) ──────────────────────────────────────────────
def _check_auth(token: str | None) -> None:
    if S.LOCAL_AUTH_TOKEN and token != S.LOCAL_AUTH_TOKEN:
        raise HTTPException(status_code=401, detail="bad or missing X-Auth-Token")


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/batch")
def post_batch(batch: BatchIn, x_auth_token: str | None = Header(default=None)) -> dict:
    """Evaluate one minute and return the report. Persists it for rollups."""
    _check_auth(x_auth_token)
    started = dt.datetime.now(dt.timezone.utc)
    reading_dicts = [r.model_dump() for r in batch.readings]
    df = pipeline.readings_to_df(reading_dicts, batch.batch_id)
    result = pipeline.evaluate_batch(df, _clf, user_id=batch.user_id,
                                     session_id=batch.batch_id,
                                     eda_is_us=S.LOCAL_EDA_ALREADY_US)
    _store.write_minute_result(batch.user_id, batch.batch_id, result, started)
    if S.LOCAL_STORE_READINGS:
        _store.write_readings(batch.user_id, batch.batch_id, reading_dicts)
    if result is None:                       # batch too short for a reliable window
        return {"evaluated": False, "stress_probability": None, "signal_quality": None}
    return {"evaluated": True, **R.to_minute_doc(result)}


@app.get("/reports/daily/{user_id}/{date}")
def get_daily(user_id: str, date: str,
              x_auth_token: str | None = Header(default=None)) -> dict:
    """Daily rollup, aggregated lazily from the stored minute reports."""
    _check_auth(x_auth_token)
    results = _store.fetch_results_for_user_dates(user_id, [date])
    return R.aggregate_day(results, user_id=user_id, date=date)


@app.get("/reports/weekly/{user_id}/{monday}")
def get_weekly(user_id: str, monday: str,
               x_auth_token: str | None = Header(default=None)) -> dict:
    """Weekly rollup for the 7 days from `monday` (YYYY-MM-DD), aggregated lazily."""
    _check_auth(x_auth_token)
    start = dt.date.fromisoformat(monday)
    dates = [(start + dt.timedelta(days=i)).isoformat() for i in range(7)]
    results = _store.fetch_results_for_user_dates(user_id, dates)
    dailies = [R.aggregate_day([r for r in results if r["batch_id"].startswith(d)],
                               user_id=user_id, date=d)
               for d in dates]
    return R.aggregate_week([d for d in dailies if d.get("minutes_evaluated")],
                            user_id=user_id, week_start=monday)


if __name__ == "__main__":
    import uvicorn
    print(f"MindSight local service on http://{S.LOCAL_HOST}:{S.LOCAL_PORT}  "
          f"(db: {S.LOCAL_DB_PATH})")
    uvicorn.run(app, host=S.LOCAL_HOST, port=S.LOCAL_PORT)
