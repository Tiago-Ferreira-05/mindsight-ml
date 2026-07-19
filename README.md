# MindSight — Machine Learning

Layer 2 of [MindSight](https://github.com/Tiago-Ferreira-05/mindsight-site) — a wellness
wristband developed for the PIC course at Instituto Superior Técnico (team 11). This repo holds
the stress classifier (RF + SVM) trained on **WESAD** and run on real **ESP32** wearable data,
plus the live service that evaluates a user's biometrics every minute and writes the reports the
mobile app reads. The service runs as a **local (LAN) server** — the wearable and the app talk to
it directly on the same network, no cloud dependency; a legacy **Firebase** transport is kept for
reference.

> ## ▶ Run everything from the repository root
> ```bash
> source .venv/bin/activate    # after the Setup below
> ```
> Package commands use `python -m mindsight.<...>`; the inspection scripts use
> `python tools/<script>.py`. Either way, your current directory must be the repository root
> — the code resolves `models/`, `results/` and `data/` as paths relative to it.

The code is an importable package, `mindsight/`, organized by concern:

| Area | Path | What it is |
|------|------|------------|
| Shared core | `mindsight/config.py`, `features.py`, `convert.py`, `quality.py` | config knobs, the single feature extractor, ADC→µS conversion, signal-quality policy |
| Training | `mindsight/training/` | WESAD → trained models (preprocess, train, validate, evaluate, ablate) |
| Serving | `mindsight/serving/` | ESP32 → stress label (preprocess, classifier, offline CLI) |
| Service | `mindsight/service/` | the live loop (per-minute + daily/weekly): Firebase poll *or* local WiFi server |
| Tools | `tools/` | manual signal-quality inspection scripts ("testes") |

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Run every command from the repository root.** The code resolves
> `models/`, `results/` and `data/` as relative paths, so the working directory matters.
> Package entry points use `python -m mindsight.<...>`; the `tools/` scripts are run by file path.

**One knob worth knowing:** `MINDSIGHT_EDA_AVG_SEC` (default `1.0`) is the seconds of EDA the
device averages per sample. It sets the effective rate for *both* training and inference, so they
stay in parity. Override it for any command, e.g. `MINDSIGHT_EDA_AVG_SEC=2 python -m mindsight...`.

---

## 1. Serving — run the classifier on real ESP32 data

**Offline batch inference** over a recorded session CSV (columns: `batch_id, timestamp_leitura`
(unix ms), `bpm`, `eda` (raw 12-bit ADC)). Needs `models/*.pkl` + `results/threshold.json` (present).
Recorded sessions are **not** included in this repo (real biometric data); record your own or use
the exporters below.

```bash
python -m mindsight.serving.ingest_cli data/real/session_01.csv
python -m mindsight.serving.ingest_cli data/real/session_01.csv --out results/my_run.csv
```
→ writes a per-window results CSV (default `results/real_inference_results.csv`) with stress
probability, label, confidence and quality columns, and prints a summary.

**Inference smoke test** (sanity-checks the loaded models on one stress + one non-stress window):
```bash
python -m mindsight.serving.inference data/processed/wesad_features.npz
```

---

## 2. Tools — inspect signal quality ("testes")

Visual checks. The EDA scripts open an interactive window; `inspect_hr.py` can also save a PNG.

```bash
# HR quality from a real session: dropouts, out-of-range, spikes + per-window good/poor/corrupt counts
python tools/inspect_hr.py data/real/session_01.csv
python tools/inspect_hr.py data/real/session_01.csv --save results/plots/hr_quality.png   # headless

# Continuous EDA from a real ESP32 CSV (labelled Raw/SCR/SCL panels)
python tools/inspect_eda_real.py data/real/session_01.csv
python tools/inspect_eda_real.py data/real/session_01.csv --save results/plots/eda_real.png  # headless

# WESAD EDA for one subject, with stress/activity labels shaded (needs data/raw/WESAD)
python tools/inspect_eda_wesad.py data/raw/WESAD --subject S3 --hz 1
```

These scripts take any CSV in the ESP32 format. To inspect **real Firebase batches**, first export
them to such a CSV (read-only) and point the same scripts at it:
```bash
python -m mindsight.service.export_readings --user        # → data/real/firebase_<uid>.csv
python tools/inspect_hr.py       data/real/firebase_<uid>.csv
python tools/inspect_eda_real.py data/real/firebase_<uid>.csv
```
See [`mindsight/service/README.md`](mindsight/service/README.md#firebase-mode).

To inspect **local (WiFi) batches**, export from the local SQLite store and use the **separate
local inspectors** (`inspect_hr_local.py` / `inspect_eda_local.py`) — kept apart from the
Firebase/ESP32 ones so the two paths never share a chart tool. They read `eda` as µS directly:
```bash
python -m mindsight.service.export_local_readings --user <id>   # → data/real/local_<id>.csv
python tools/inspect_hr_local.py   data/real/local_<id>.csv
python tools/inspect_eda_local.py  data/real/local_<id>.csv
```

---

## 3. Training — rebuild the models (needs the WESAD dataset)

Requires the raw WESAD dataset under `data/raw/WESAD/` (large; downloaded separately, git-ignored).

```bash
# a) Build the feature matrix from raw WESAD  → data/processed/wesad_features.npz
python -m mindsight.training.preprocess_wesad data/raw/WESAD

# b) Fast LOSO validation; --save trains + saves deployable models + results/threshold.json
python -m mindsight.training.validate data/processed/wesad_features.npz --save

# c) Full LOSO with per-fold GridSearchCV (slow) → models/*.pkl, results/metrics.json, loso_results.csv
python -m mindsight.training.train data/processed/wesad_features.npz

# d) Calibrate threshold + generate plots → results/plots/*.png, results/threshold.json
python -m mindsight.training.evaluate data/processed/wesad_features.npz

# e) Feature ablation (how much absolute-EDA features matter) — prints a table
python -m mindsight.training.ablate data/processed/wesad_features.npz
```
The `.npz` path argument is optional on b–e (defaults to `data/processed/wesad_features.npz`).
For deployment, **`validate --save`** is the quick path; `train` is the heavy hyperparameter search.

---

## 4. Service — the live Firebase loop

Closes the loop **Firebase → this computer → stress evaluation → Firebase**, where the mobile
app reads the results. One device batch = one minute = one stress report. Full details, report
schema, maintenance/reprocess tools and a systemd unit are in
[`mindsight/service/README.md`](mindsight/service/README.md).

**Schema (Firestore):** `users/{uid}/batches/{batchId}` — each batch holds a `readings` array of
`{ts, bpm, eda}` and a `processed` flag. The service evaluates batches where `processed == false`,
sets `processed = true`, and (in live mode) writes `{ stress_probability, signal_quality, startTime,
endTime }` to `users/{uid}/reports/{batchId}` (daily/weekly rollups under
`users/{uid}/reports/_aggregates/`). Processes all users by default; to scope to one user or a time
window, edit the **RUN PROFILE** block at the top of `mindsight/service/settings.py` (plain values,
no terminal flags).

```bash
pip install firebase-admin     # extra dep for the service only (already in the project .venv)
```
The service-account key is auto-found at `PIC/biometric-wristband-f2326-firebase-adminsdk-*.json`
(only its **path** is used), or override with `GOOGLE_APPLICATION_CREDENTIALS`.

```bash
# Read-only: list every user and their batch ids, with counts (writes nothing)
python -m mindsight.service.discover_firebase
python -m mindsight.service.discover_firebase --schema   # original schema-sampling probe

# Evaluate + PRINT, writing nothing — safe to inspect output
python -m mindsight.service.run --once --dry-run

# One real tick (writes results back) / continuous loop every 60 s
python -m mindsight.service.run --once
python -m mindsight.service.run
```
Stop with Ctrl-C. The `processed` flag is the cursor, so a restart resumes without dropping or
duplicating minutes. A long-running service is used instead of cron so the model loads once rather
than cold-starting every minute.

> **Before going live**, agree the result location + field names with the app developer (the app is
> the reader). Defaults are in `settings.py` and are env-overridable.

> **Security:** the key is referenced only by path — never read into code, printed, or committed
> (`.gitignore` covers it). To cut access, delete the key in the Firebase/GCP console. Give the
> account least privilege (read batches, write reports).

> **Status:** `firebase_io.py` is a Firestore implementation with *placeholder* collection/field
> names (in `settings.py`) — run discovery and confirm the real schema with the app developer first.

### 4b. Local (WiFi) mode — the no-cloud path

When the Firestore free tier (≈50k reads / 20k writes per day) is the bottleneck, run the same
evaluation over the **local network** instead: **wearable → app → this PC → report back to app**.
The PC runs an HTTP server; the app POSTs a minute of readings and gets the report straight back.
Reports persist to a local SQLite file so daily/weekly rollups still work. The compute core is
shared with the Firebase path, so results are identical. Full HTTP contract + networking notes are
in [`mindsight/service/README.md`](mindsight/service/README.md#local-wifi-mode).

```bash
pip install fastapi uvicorn                       # extra deps for local mode (in requirements.txt)
python -m mindsight.service.local_server          # serve on 0.0.0.0:8000 (edit LOCAL block in settings.py)
python -m tools.replay_to_local data/real/session_01.csv   # no-hardware test: replay a CSV as POSTs
```

---

## End-to-end check (no Firebase needed)

```bash
python -m mindsight.serving.ingest_cli data/real/session_01.csv --out results/check.csv
```
Should report **238 windows, 99.6% stress** on `session_01` (the known sensor-scale domain shift
that motivates Layer 1 — per-user baseline normalization, not yet built).
