"""
discover_firebase.py
--------------------
READ-ONLY Firebase tooling. YOU run it; it never writes anything.

Default: a compact listing of every user and all their batch ids (with counts and a
grand total) — the everyday "what's in there?" view.

--schema: the original structure probe — samples a few docs per collection with their
fields truncated, plus Realtime DB / Storage sections. Used once to design
firebase_io.py against the real structure; kept for the rare time it's needed again.

Security: this only reads. The key never leaves your disk (referenced by path via
GOOGLE_APPLICATION_CREDENTIALS), and you can delete it in the console afterwards.

Usage (run it yourself):
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json   # or rely on the auto-found key
    python -m mindsight.service.discover_firebase             # list users → batch ids (default)
    python -m mindsight.service.discover_firebase --schema    # original schema-sampling probe
    # --schema can also probe Realtime DB / Storage if you set:
    #   export MINDSIGHT_FB_DB_URL=https://<project>.firebaseio.com
    #   export MINDSIGHT_FB_BUCKET=<project>.appspot.com
"""

import sys
import argparse

from mindsight.service import settings as S

MAX_COLLECTIONS = 25
MAX_VALUE_LEN = 60


def _trunc(value):
    s = repr(value)
    return s if len(s) <= MAX_VALUE_LEN else s[:MAX_VALUE_LEN] + "…"


def _sample_fields(d: dict) -> dict:
    return {k: _trunc(v) for k, v in list(d.items())[:12]}


def _probe_collection(col, indent: str = "  ", depth: int = 0, max_depth: int = 3):
    """Recursively describe a Firestore collection: real docs + their fields, and
    subcollections under each doc (including 'missing' parent docs that only hold
    subcollections). Read-only; samples at most a couple of docs per level."""
    # list_documents() returns refs even for parents that have no fields of their
    # own but do have subcollections — exactly the users/{uid}/readings case.
    doc_refs = list(col.list_documents(page_size=5))[:3]
    print(f"{indent}collection '{col.id}'  ({len(doc_refs)}+ docs)")
    if not doc_refs:
        print(f"{indent}  (no documents)")
        return
    for ref in doc_refs:
        snap = ref.get()
        if snap.exists:
            print(f"{indent}  doc '{ref.id}': fields = {_sample_fields(snap.to_dict() or {})}")
        else:
            print(f"{indent}  doc '{ref.id}': (no own fields — parent of subcollections)")
        if depth < max_depth:
            for sub in ref.collections():
                _probe_collection(sub, indent + "    ", depth + 1, max_depth)


def list_batches(client) -> None:
    """Compact full listing: every user, then every batch id under them (no fields,
    no sample cap). Read-only — list_documents() fetches ids only, not field data."""
    users = client.collection(S.USERS_COLLECTION)
    total = 0
    for user_ref in users.list_documents():
        batch_ids = sorted(b.id for b in
                           user_ref.collection(S.BATCHES_SUBCOLLECTION).list_documents())
        print(f"\nuser {user_ref.id}  ({len(batch_ids)} batches)")
        for bid in batch_ids:
            print(f"    {bid}")
        total += len(batch_ids)
    print(f"\nTotal: {total} batches across all users.")


def schema_probe(client) -> None:
    """Original structure sampler: a few docs per Firestore collection with their
    fields truncated, plus Realtime DB / Storage sections. Read-only."""
    print()
    # ── Firestore ───────────────────────────────────────────────────────────────
    print("── FIRESTORE ──")
    try:
        cols = list(client.collections())
        if not cols:
            print("  (no top-level collections)")
        for c in cols[:MAX_COLLECTIONS]:
            _probe_collection(c, indent="  ")
    except Exception as e:
        print(f"  Firestore not available / error: {e}")

    # ── Realtime Database ───────────────────────────────────────────────────────
    print("\n── REALTIME DATABASE ──")
    if not S.DATABASE_URL:
        print("  (skipped — set MINDSIGHT_FB_DB_URL to probe)")
    else:
        try:
            from firebase_admin import db as rtdb
            root = rtdb.reference("/").get(shallow=True) or {}
            print(f"  root keys: {list(root)[:MAX_COLLECTIONS]}")
            for key in list(root)[:5]:
                child = rtdb.reference(f"/{key}").get(shallow=True)
                print(f"    /{key}: {_trunc(child)}")
        except Exception as e:
            print(f"  Realtime DB error: {e}")

    # ── Cloud Storage ───────────────────────────────────────────────────────────
    print("\n── CLOUD STORAGE ──")
    if not S.STORAGE_BUCKET:
        print("  (skipped — set MINDSIGHT_FB_BUCKET to probe)")
    else:
        try:
            from firebase_admin import storage
            bucket = storage.bucket()
            blobs = list(bucket.list_blobs(max_results=15))
            for b in blobs:
                print(f"  {b.name}  ({b.size} bytes)")
            if not blobs:
                print("  (no objects)")
        except Exception as e:
            print(f"  Storage error: {e}")

    print("\nDone.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only Firebase listing / schema probe.")
    ap.add_argument("--schema", action="store_true",
                    help="run the original schema-sampling probe instead of the batch listing")
    args = ap.parse_args()

    try:
        import firebase_admin
        from firebase_admin import credentials
    except ImportError:
        print("firebase-admin is not installed. Run:  pip install firebase-admin")
        sys.exit(1)

    if not S.CREDENTIALS_PATH:
        print("Set GOOGLE_APPLICATION_CREDENTIALS to your service-account key path first.")
        sys.exit(1)

    options = {}
    if S.DATABASE_URL:
        options["databaseURL"] = S.DATABASE_URL
    if S.STORAGE_BUCKET:
        options["storageBucket"] = S.STORAGE_BUCKET
    firebase_admin.initialize_app(credentials.Certificate(S.CREDENTIALS_PATH), options or None)
    print("Initialised (read-only). Nothing will be written.")

    from firebase_admin import firestore
    client = firestore.client()
    if args.schema:
        schema_probe(client)
    else:
        list_batches(client)


if __name__ == "__main__":
    main()
