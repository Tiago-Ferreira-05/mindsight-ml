"""
replay_to_local.py
------------------
Replay a real-session CSV (data/real/session_01.csv format:
batch_id,timestamp_leitura,bpm,eda) against a running local_server, one POST per
batch — the no-hardware way to exercise the local (WiFi) path end to end. Each
batch is sent exactly as the app would send a minute of readings, and the
returned report is printed.

Stdlib only (urllib) so it adds no dependency. Run from Machine Learning/ with the
server already up (python -m mindsight.service.local_server):

    python -m tools.replay_to_local data/real/session_01.csv
    python -m tools.replay_to_local data/real/session_01.csv \
        --url http://mindsight.local:8000 --user demo-user
"""

import csv
import json
import argparse
import urllib.request
from collections import OrderedDict


def load_batches(path: str) -> "OrderedDict[str, list[dict]]":
    """Group CSV rows by batch_id into ordered {batch_id: [{ts,bpm,eda}, ...]}."""
    batches: "OrderedDict[str, list[dict]]" = OrderedDict()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            batches.setdefault(row["batch_id"], []).append({
                "ts": float(row["timestamp_leitura"]),
                "bpm": float(row["bpm"]),
                "eda": float(row["eda"]),
            })
    return batches


def post(url: str, body: dict, token: str | None) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    if token:
        req.add_header("X-Auth-Token", token)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a session CSV against local_server.")
    ap.add_argument("csv", help="CSV in session_01 format")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="server base URL")
    ap.add_argument("--user", default="replay-user", help="user_id to send")
    ap.add_argument("--token", default=None, help="X-Auth-Token if the server requires one")
    args = ap.parse_args()

    batches = load_batches(args.csv)
    print(f"{len(batches)} batches → {args.url}/batch (user={args.user})")
    for batch_id, readings in batches.items():
        out = post(f"{args.url}/batch",
                   {"user_id": args.user, "batch_id": batch_id, "readings": readings},
                   args.token)
        if out.get("evaluated"):
            print(f"  {batch_id} ({len(readings):>3} readings): "
                  f"p={out['stress_probability']:.3f} quality={out['signal_quality']}")
        else:
            print(f"  {batch_id} ({len(readings):>3} readings): not evaluated (too short)")


if __name__ == "__main__":
    main()
