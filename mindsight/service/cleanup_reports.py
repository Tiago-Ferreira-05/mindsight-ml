"""
cleanup_reports.py
------------------
Maintenance tool: delete everything under each user's `reports` subcollection —
the minute reports AND the daily/weekly aggregates. Use it to clear stale docs
when the report schema changes.

Deleting a Firestore document does NOT delete its subcollections, so this removes
the `_aggregates` doc's daily/weekly children before the doc itself.

Scope: all users by default; `--user` (no value) uses the ONLY_USER_ID set in
settings.py; `--user <uid>` targets that uid. READ-ONLY by default (lists what it
WOULD delete + shows a sample doc). Pass --yes to actually delete.

    python -m mindsight.service.cleanup_reports              # list only (safe), all users
    python -m mindsight.service.cleanup_reports --user       # list only, the settings.py user
    python -m mindsight.service.cleanup_reports --user --yes # delete the settings.py user's reports
    python -m mindsight.service.cleanup_reports --user 4PvR9… --yes   # delete a specific uid
"""

import argparse

from mindsight.service import settings as S
from mindsight.service import firebase_io as fb


def collect_report_docs(db, only_user: str | None = None) -> list:
    """Materialise (label, doc_ref) for every deletable doc under the in-scope users'
    reports subcollections — subcollection docs first, then the `_aggregates`
    parent, then minute docs, so children are always removed before parents."""
    items = []
    for user_ref in fb.user_refs(only_user):
        reports = user_ref.collection(S.REPORTS_SUBCOLLECTION)
        for doc_ref in reports.list_documents():
            if doc_ref.id == S.AGGREGATES_DOC:
                for sub in (S.DAILY_SUBCOLLECTION, S.WEEKLY_SUBCOLLECTION):
                    for d in doc_ref.collection(sub).list_documents():
                        items.append((f"{user_ref.id}/reports/{S.AGGREGATES_DOC}/{sub}/{d.id}", d))
            items.append((f"{user_ref.id}/reports/{doc_ref.id}", doc_ref))
    return items


def main(do_delete: bool, only_user: str | None = None) -> None:
    db = fb._init()
    items = collect_report_docs(db, only_user)

    scope = f"user {only_user}" if only_user else "all users"
    if not items:
        print(f"reports subcollections are empty [{scope}] — nothing to clean.")
        return

    # Sanity peek: show the fields of the first doc that actually has any.
    for _, ref in items:
        snap = ref.get()
        if snap.exists and snap.to_dict():
            print(f"sample doc fields: {snap.to_dict()}")
            break

    print(f"{'Deleting' if do_delete else 'Found'} {len(items)} report doc(s) [{scope}]:")
    for label, ref in items:
        if do_delete:
            ref.delete()
            print(f"  deleted {label}")
        else:
            print(f"  would delete {label}")

    if do_delete:
        print(f"\nDeleted {len(items)} doc(s).")
    else:
        print(f"\nList only — nothing deleted. Re-run with --yes to delete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Clear per-user report docs.")
    ap.add_argument("--user", nargs="?", const=fb.USER_SCOPE_SETTINGS, default=None, metavar="UID",
                    help="scope to one user. Bare --user = the ONLY_USER_ID set in settings.py; "
                         "--user <uid> = that uid. Omit = all users.")
    ap.add_argument("--yes", action="store_true", help="actually delete (default: list only)")
    args = ap.parse_args()
    main(args.yes, fb.resolve_user_scope(args.user))
