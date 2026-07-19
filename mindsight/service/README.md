# MindSight service

Closes the loop **app → this PC → stress evaluation → app**. One batch = one minute = one
report. The compute core (`pipeline.py`, `report.py`, the serving stack, the models) is
**shared** — only the transport differs:

- **[Local (WiFi) mode](#local-wifi-mode)** (`local_server.py`) — the PC runs an HTTP server on
  the LAN; the app POSTs a minute of readings and gets the report straight back. No cloud, no
  quota. **This is the path in active use.**
- **[Firebase mode](#firebase-mode)** (`run.py`) — the PC polls Firestore for new batches and
  writes reports back; the app reads them. The original path; limited by the free-tier quota.

> Run **every** command below from the `Machine Learning/` directory with the venv active
> (`cd "Machine Learning" && source .venv/bin/activate`).

---

## Local (WiFi) mode

The flow is **wearable → app → this PC → report back to app**, all on the local network. The app
sends one minute of readings and gets the report synchronously. Results persist to a local SQLite
file (`data/local_reports.sqlite`) so daily/weekly rollups and re-fetch still work — the role
Firestore plays in Firebase mode.

### Quick start

```bash
pip install fastapi uvicorn                         # already in requirements.txt
python -m mindsight.service.local_server            # serve on 0.0.0.0:8000

# No-hardware test: replay a recorded session as one POST per batch
python -m tools.replay_to_local data/real/session_01.csv
```

### HTTP contract

```
POST /batch
    body: { "user_id": "...", "batch_id": "2026-06-01_14-31-24",
            "readings": [ { "ts": <unix_ms>, "bpm": 83.0, "eda": 2.85 }, … ~60 ] }
    →    { "evaluated": true, "stress_probability": 0.37, "signal_quality": "good" }
         ("evaluated": false when the batch is too short for a reliable window)

GET /reports/daily/{user_id}/{date}      # date   = YYYY-MM-DD
GET /reports/weekly/{user_id}/{monday}   # monday = YYYY-MM-DD
GET /health                              # → {"status":"ok"}  (reachability check)
```

- **`batch_id`** must be `YYYY-MM-DD_HH-MM-SS` — it carries the date the rollups group by.
- **`eda` is in µS**, already converted by the app (`LOCAL_EDA_ALREADY_US = True`, so the server
  skips the Grove ADC→µS step). The Firebase/CSV path sends raw ADC instead. Set it `False` if a
  future app sends raw ADC.
- The full app-side contract (field rules, retry behaviour, examples) lives in
  [`APP_INTEGRATION.md`](../../APP_INTEGRATION.md) — that's the file to hand the app developer.

### Test without hardware (curl)

Start the server in one terminal, run these in another. On the **same machine** use `127.0.0.1`;
from **another LAN device** swap in the PC's IP (`hostname -I` → first address). The server binds
`0.0.0.0`, so no code change is needed for the LAN case.

```bash
PC=127.0.0.1:8000            # or  PC=192.168.1.42:8000  from another device

curl -s http://$PC/health                                  # → {"status":"ok"}

# one batch by hand (3 readings → too short → evaluated:false)
curl -s -X POST http://$PC/batch -H "Content-Type: application/json" \
  -d '{"user_id":"demo","batch_id":"2026-06-27_14-30-00",
       "readings":[{"ts":1782923400000,"bpm":72,"eda":2.85}]}'

# replay a full session, then read a rollup back out
python -m tools.replay_to_local data/real/session_01.csv --user demo --url http://$PC
curl -s http://$PC/reports/daily/demo/2026-06-01

# If LOCAL_AUTH_TOKEN is set, add to every call:  -H "X-Auth-Token: <token>"
```

- A malformed body returns **422** naming the bad field (also logged to the server console).
- With the server up, **`http://127.0.0.1:8000/docs`** is an interactive page for the same calls.
- LAN request times out but `127.0.0.1` works? The PC firewall is blocking the port:
  `sudo ufw allow 8000/tcp` (undo: `sudo ufw delete allow 8000/tcp`).
- Clean up test data: `rm -f data/local_reports.sqlite`.

### Inspect HR/EDA signal quality

The server keeps each batch's raw samples (`LOCAL_STORE_READINGS = True`), so you can inspect the
signals the app sent. Export them to a CSV, then run the **local** inspectors:

```bash
python -m mindsight.service.export_local_readings --user   # ONLY_USER_ID → data/real/local_<uid>.csv
python tools/inspect_hr_local.py   data/real/local_4PvR9XZnZfca9a5BNJoWolqJ3QM2.csv
python tools/inspect_eda_local.py  data/real/local_4PvR9XZnZfca9a5BNJoWolqJ3QM2.csv
```

> `user_id` is the **same person** as in Firebase (the app sends the same id over both roads), so
> bare `--user` reuses `ONLY_USER_ID` from `settings.py` — the same uid the Firebase tools use.
>
> These are separate from the Firebase/ESP32 inspectors (`inspect_hr.py`, `inspect_eda_real.py`) on
> purpose — the local and Firebase paths never share a chart tool. The local tools read `eda` as µS
> directly (the app converts on-device); the Firebase tools convert raw ADC→µS. They share only the
> processing core (`config`/`quality`/`features` + the resampler), not the charts.

### Settings (the `LOCAL` block in `settings.py`)

```python
LOCAL_HOST           = "0.0.0.0"   # bind on all interfaces so a LAN device can reach the PC
LOCAL_PORT           = 8000
LOCAL_DB_PATH        = ".../data/local_reports.sqlite"
LOCAL_AUTH_TOKEN     = None        # set a string → requests must send header X-Auth-Token: <it>
LOCAL_EDA_ALREADY_US = True        # app sends EDA in µS; server skips ADC→µS (False = raw ADC)
LOCAL_STORE_READINGS = True        # keep raw samples for HR/EDA inspection (False = save space)
```

### Networking notes (for the app / firmware teammates)

Plain HTTP over TCP/IP on a shared LAN — RCI-level, nothing exotic. But:

- **Addressing.** The app needs the PC's LAN address. Use a **static IP** or advertise **mDNS**
  (`mindsight.local`) so it isn't hardcoded to a DHCP address that moves.
- **Same LAN.** The PC's private IP is only routable inside the LAN, so phone and PC must share the
  WiFi. To bridge networks later, use a mesh VPN (Tailscale/WireGuard), not router port-forwarding
  (which exposes the PC publicly — bad for health data).
- **AP/client isolation.** Many guest/corporate APs block device-to-device traffic; the POST just
  times out. Test early; a phone hotspot is the fallback for the demo.
- **Reliability.** A direct POST has no offline buffer. The **app** must queue and retry on failure
  (PC asleep/unreachable); a 200 OK is its "delivered" signal.
- **Security.** The endpoint is open on the LAN — fine for a demo, gated by `LOCAL_AUTH_TOKEN` if
  set. Do not ship as-is to a real organisation without real auth + TLS.

---

## Firebase mode

The PC polls Firestore for unprocessed batches, evaluates them, and writes reports back.

### Setup

```bash
pip install firebase-admin       # already in the project .venv
```

The service-account key is auto-found at `PIC/biometric-wristband-…json` (only its **path** is
used — never read into code, printed, or committed). Override with `GOOGLE_APPLICATION_CREDENTIALS`.

### Commands

Inside each block, commands go **safest → writes data**.

```bash
# Inspect (read-only): list users + batch ids, or sample the schema
python -m mindsight.service.discover_firebase
python -m mindsight.service.discover_firebase --schema

# Evaluate: preview (writes nothing) → one pass → live loop every 60 s
python -m mindsight.service.run --once --dry-run
python -m mindsight.service.run --once
python -m mindsight.service.run
```

Which batches `run` touches is set by the **RUN PROFILE** in `settings.py` (below). The `processed`
flag is the cursor, so a restart never re-does or drops a batch.

**Unattended** (screen off / terminal closed / lid shut) — run in `tmux` and inhibit sleep only
while it runs:

```bash
tmux new -s mindsight
systemd-inhibit --what=sleep:idle:handle-lid-switch --why="MindSight" python -m mindsight.service.run
#   detach: Ctrl-b then d   ·   reattach: tmux attach -t mindsight   ·   stop: Ctrl-C
```

**Maintenance** (read-only until you add `--yes`):

```bash
python -m mindsight.service.cleanup_reports [--user] [--yes]   # list / delete reports
python -m mindsight.service.reset_processed [--user] [--yes]   # count / reset processed flags
```

Resetting `processed → false` makes the next `run` re-evaluate those batches. To fully regenerate
one user's reports: `cleanup_reports --user --yes` → `reset_processed --user --yes` → `run --once`.

> **`--user` rule** (all tools): omit → **all users** · bare `--user` → the `ONLY_USER_ID` in
> `settings.py` · `--user <uid>` → that specific user.

**Inspect HR/EDA** of real Firebase data — export to a CSV, then use the Firebase/ESP32 inspectors
(`inspect_hr.py` / `inspect_eda_real.py`, which convert raw ADC→µS). The local path has its own
separate tools (`inspect_hr_local.py` / `inspect_eda_local.py`):

```bash
python -m mindsight.service.export_readings --user        # → data/real/firebase_<uid>.csv
python tools/inspect_hr.py       data/real/firebase_<uid>.csv
python tools/inspect_eda_real.py data/real/firebase_<uid>.csv
```

The exporter prints the time span + largest gap; a **large gap** warning means the batches aren't
one contiguous session (the inspectors interpolate across gaps) — narrow with `ONLY_START`/`ONLY_END`.

### Run profile (edit `settings.py`, no flags)

```python
ONLY_USER_ID = None     # None = all users  | "4PvR9XZ..." = just that user
ONLY_START   = None     # None = from first batch | "2026-06-01_09-00-00" (inclusive)
ONLY_END     = None     # None = up to last batch | "2026-06-01_17-00-00" (inclusive)
BATCH_LIMIT  = 50       # max batches per tick (raise to drain a backlog)
POLL_SECONDS = 60       # seconds between ticks in the live loop
```

Batch ids are chronological `YYYY-MM-DD_HH-MM-SS` strings, so the window is a string range (coarse
bounds like `"2026-06-01_09"` work). It still only picks `processed == false` batches.

### Reference

**Schema** (Firestore, discovered 2026-06-25):

```
users/{uid}/batches/{batchId}          # batchId e.g. "2026-06-01_14-24-42"
    readings: [ {ts: unix_ms, bpm, eda(raw ADC)}, … ~60 per batch ]
    processed: false                   # ← our idempotent cursor
    userId, source:"esp32", startTime, endTime, createdAt, sessionType, readingCount
```

**What gets written:**

```
users/{uid}/
├── batches/{batchId}    { …, processed: true }          ← only the cursor flag is set here
└── reports/
    ├── {batchId}        { stress_probability, signal_quality, startTime, endTime }   ← minute
    └── _aggregates/
        ├── daily/{date}        { mean/peak_stress_probability, poor_quality_fraction, … }
        └── weekly/{week_start} { mean_daily_stress_probability, worst_day, trend, … }
```

- The minute report stores **only** `stress_probability`, `signal_quality`, `startTime`, `endTime`
  (the app's contract). `startTime`/`endTime` are **processing** timestamps, not the data window.
  *(Batch docs also have `startTime`/`endTime` meaning the data span — same names, different doc.)*
- Everything else (label, confidence, hr/eda means, quality_reason…) is computed internally but
  **not stored**. Daily/weekly live under a fieldless `_aggregates` doc so listing `reports`
  returns just the minute feed.
- Collection/field names are literals in `settings.py` — edit there if the app developer renames.

**Why a service, not cron:** at a 1-minute cadence cron would cold-start every run — re-importing
neurokit2/scikit-learn and reloading the 3.9 MB model each time. The service loads once; per-tick
work is milliseconds.
