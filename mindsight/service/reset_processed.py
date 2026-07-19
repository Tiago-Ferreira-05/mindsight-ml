"""
reset_processed.py
------------------
Maintenance tool: set `processed = false` on already-processed batches so the
service re-evaluates them on its next run and regenerates their reports. Use it
after clearing the reports folder when you want a reprocess.

Scope: all users by default; `--user` (no value) uses the ONLY_USER_ID set in
settings.py; `--user <uid>` targets that uid. Counts by default (read-only); pass
--yes to actually write. Uses Firestore batched writes (≤500 ops/commit).

    python -m mindsight.service.reset_processed              # count only (safe), all users
    python -m mindsight.service.reset_processed --user       # count only, the settings.py user
    python -m mindsight.service.reset_processed --user --yes # reset the settings.py user's batches
    python -m mindsight.service.reset_processed --user 4PvR9… --yes   # reset a specific uid
"""

import argparse

from mindsight.service import settings as S
from mindsight.service import firebase_io as fb

_CHUNK = 450  # Firestore allows up to 500 writes per batch


def main(do_write: bool, only_user: str | None = None) -> None:
    db = fb._init()
    refs = []
    for user_ref in fb.user_refs(only_user):
        q = (user_ref.collection(S.BATCHES_SUBCOLLECTION)
                     .where(**fb._filter(S.PROCESSED_FIELD, "==", True)))
        refs.extend(snap.reference for snap in q.stream())

    scope = f"user {only_user}" if only_user else "all users"
    print(f"{'Resetting' if do_write else 'Found'} {len(refs)} processed batch(es) [{scope}].")
    if not refs:
        print("Nothing to reset.")
        return
    if not do_write:
        print("Count only — nothing written. Re-run with --yes to reset to processed=false.")
        return

    written = 0
    for i in range(0, len(refs), _CHUNK):
        batch = db.batch()
        for ref in refs[i:i + _CHUNK]:
            batch.set(ref, {S.PROCESSED_FIELD: False}, merge=True)
        batch.commit()
        written += len(refs[i:i + _CHUNK])
        print(f"  committed {written}/{len(refs)}")
    print(f"Reset {written} batch(es) to processed=false. "
          f"The next `run` will reprocess them and write fresh reports.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Reset batch `processed` flags to false.")
    ap.add_argument("--user", nargs="?", const=fb.USER_SCOPE_SETTINGS, default=None, metavar="UID",
                    help="scope to one user. Bare --user = the ONLY_USER_ID set in settings.py; "
                         "--user <uid> = that uid. Omit = all users.")
    ap.add_argument("--yes", action="store_true", help="actually write (default: count only)")
    args = ap.parse_args()
    main(args.yes, fb.resolve_user_scope(args.user))
