"""
settings.py
-----------
Configuration for the live service. Kept separate from mindsight/config.py on
purpose: the ML config knows nothing about Firebase.

Everything here is a plain value you edit by hand — no terminal flags, no env vars,
with ONE deliberate exception: the credentials path (see below).

  • RUN PROFILE  — what you change often (which user, time window, cadence).
  • SCHEMA       — collection & field names matching the discovered Firestore. Plain
                   literals; edit only if the app developer renames something. Rarely.
  • CREDENTIALS  — the ONLY env-aware setting: GOOGLE_APPLICATION_CREDENTIALS (Google's
                   standard var, used by systemd/production to point at an out-of-repo
                   key) overrides the auto-found dev key. Path only — never the secret.

NOTHING here contains a secret. The service-account key is referenced only by PATH —
the JSON stays on disk, outside the repo, never read into code, printed or logged.
You can revoke it in the Firebase/GCP console at any time to cut access.

The collection / field names below match the real schema found by discovery
(2026-06-25): Firestore, users/{uid}/batches/{batchId}, each batch = one minute
(60 readings in a `readings` array) with a `processed` flag.
"""

import os

# ── Credentials (path only — never the key contents) ────────────────────────────
# Precedence: GOOGLE_APPLICATION_CREDENTIALS env var, else the service-account key
# placed in the PIC/ project root (the parent of Machine Learning/). The path is
# all that is referenced — the JSON is never read into code, printed or committed.
# settings.py → service → mindsight → Machine Learning → PIC  (4 levels up)
# settings.py → service → mindsight → Machine Learning  (3 levels up)
_ML_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PIC_ROOT = os.path.dirname(_ML_ROOT)
_DEFAULT_KEY = os.path.join(
    _PIC_ROOT, "biometric-wristband-f2326-firebase-adminsdk-fbsvc-940a44e5b8.json")

CREDENTIALS_PATH = (
    os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    or (_DEFAULT_KEY if os.path.exists(_DEFAULT_KEY) else None)
)

# ── Which Firebase product holds the data (resolved by discovery) ───────────────
FIREBASE_PRODUCT = "firestore"   # firestore | realtime | storage  (yours is firestore)
DATABASE_URL     = None          # only needed for realtime db
STORAGE_BUCKET   = None          # only needed for storage

# ═══════════════════════════════════════════════════════════════════════════════
#  RUN PROFILE — the only knobs you normally edit. Paste a value, save, run.
#  None  =  no restriction (the default, full behaviour). No terminal flags needed.
# ═══════════════════════════════════════════════════════════════════════════════

# Which user(s) to process:
#   None                                  → ALL users (central processor, default)
#   "4PvR9XZnZfca9a5BNJoWolqJ3QM2"        → only that one user (e.g. for testing)
ONLY_USER_ID = "4PvR9XZnZfca9a5BNJoWolqJ3QM2"

# Time window — only batches whose id falls in this inclusive range. Batch ids are
# "YYYY-MM-DD_HH-MM-SS" and sort chronologically as text, so this is a doc-id range
# (no extra Firestore index). Set one or both; None = unbounded on that side. Still
# only picks processed==False batches — to redo a finished window, run reset_processed
# first.
#   None              → no bound on that side
#   "2026-06-01_09-00-00"  → exact second   |   "2026-06-01_09" → coarse (from 09:00:00)
ONLY_START = "2026-06-27_09-00-00"     # earliest batch id to process (inclusive)
ONLY_END   = "2026-06-27_20-00-00"     # latest   batch id to process (inclusive)

# How many batches to handle per tick. Raise to drain a backlog in one --once run.
BATCH_LIMIT = 100

# Seconds between ticks in the continuous loop (ignored by --once).
POLL_SECONDS = 60
# ═══════════════════════════════════════════════════════════════════════════════

# ── Firestore structure: users/{uid}/batches/{batchId} ──────────────────────────
USERS_COLLECTION      = "users"
USERID_FIELD          = "userId"
BATCHES_SUBCOLLECTION = "batches"
PROCESSED_FIELD       = "processed"

# Where results go (all under a per-user `reports` subcollection — confirm names
# with the app dev). Minute reports are docs keyed by batchId:
#     users/{uid}/reports/{batchId}
# Daily/weekly rollups live under a reserved, fieldless `_aggregates` doc so they
# don't show up when the app lists the minute feed:
#     users/{uid}/reports/_aggregates/daily/{date}
#     users/{uid}/reports/_aggregates/weekly/{week_start}
# The batch keeps only `processed: true` (the cursor) — the result is NOT copied
# onto it.
REPORTS_SUBCOLLECTION = "reports"
AGGREGATES_DOC        = "_aggregates"
DAILY_SUBCOLLECTION   = "daily"
WEEKLY_SUBCOLLECTION  = "weekly"

# ── Reading-element field names (inside the `readings` array) ────────────────────
READINGS_ARRAY_FIELD = "readings"
READING_TS  = "ts"     # unix ms
READING_BPM = "bpm"
READING_EDA = "eda"    # raw 12-bit ADC

# ═══════════════════════════════════════════════════════════════════════════════
#  LOCAL (WiFi) MODE — used only by local_server.py / local_store.py, never by the
#  Firebase path. The app POSTs a minute of readings and gets the report back over
#  the LAN, bypassing Firestore (and its free-tier quota). Edit and run.
# ═══════════════════════════════════════════════════════════════════════════════
LOCAL_HOST = "0.0.0.0"     # bind on all interfaces so the phone on the LAN can reach it
LOCAL_PORT = 8000
# SQLite file that replaces Firestore for the local path (kept beside the CSVs).
LOCAL_DB_PATH = os.path.join(_ML_ROOT, "data", "local_reports.sqlite")
# Optional shared-secret gate. None = open on the LAN (fine for a demo). If set,
# requests must send header  X-Auth-Token: <this value>.
LOCAL_AUTH_TOKEN = None

# The app already converts EDA to skin conductance (µS) on-device, so the local
# path must NOT re-apply the Grove ADC→µS conversion (that would double-convert).
# True  → `eda` in POSTed readings is µS (the current app's behaviour).
# False → `eda` is raw 12-bit ADC, like the ESP32/CSV/Firebase path (server converts).
LOCAL_EDA_ALREADY_US = True

# Keep each batch's raw samples (bpm/eda) in the SQLite store so HR/EDA signal
# quality can be inspected later (export_local_readings → tools/inspect_*). The
# evaluation itself doesn't need them; set False to save space if you never inspect.
LOCAL_STORE_READINGS = True
