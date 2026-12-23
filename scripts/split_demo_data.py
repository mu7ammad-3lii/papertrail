"""Split stub/demo rows out of the live SQLite DB into a standalone demo DB.

The offline demo (stub LLM + fixtures) writes the same tables as live runs. Keeping those
rows in the live DB muddies the track record even though memory/calibration exclude
``model_slug='stub'``. This script moves every stub prediction, its outcomes and
post-mortems, and stub research snapshots into ``data/demo.sqlite``, then deletes them
from the live DB.

Safety:

* dry-run by default (``--apply`` performs the move);
* a timestamped SQLite backup of the live DB is written under ``data/backups/`` first;
* the demo DB is only created/replaced when it is empty (or ``--replace-demo`` is passed);
* the move runs in one transaction, and both DBs get ``PRAGMA integrity_check`` afterwards.

Usage::

    .venv/bin/python scripts/split_demo_data.py            # show what would move
    .venv/bin/python scripts/split_demo_data.py --apply    # perform the split
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "copilot.sqlite"
DEFAULT_DEMO_DB = ROOT / "data" / "demo.sqlite"
BACKUP_DIR = ROOT / "data" / "backups"

#: Tables copied/moved, in FK-safe order (parents before children on insert).
STUB_TABLES: tuple[tuple[str, str], ...] = (
    ("predictions", "model_slug = 'stub'"),
    (
        "outcomes",
        "prediction_id IN (SELECT prediction_id FROM main.predictions WHERE model_slug = 'stub')",
    ),
    (
        "outcome_reviews",
        "prediction_id IN (SELECT prediction_id FROM main.predictions WHERE model_slug = 'stub')",
    ),
    ("research_runs", "model_slug = 'stub'"),
    (
        "research_reviews",
        "run_id IN (SELECT run_id FROM main.research_runs WHERE model_slug = 'stub')",
    ),
    (
        "valuation_scenarios",
        "run_id IN (SELECT run_id FROM main.research_runs WHERE model_slug = 'stub')",
    ),
)


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')]


def _count(conn: sqlite3.Connection, table: str, where: str) -> int:
    return int(conn.execute(f'SELECT count(*) FROM main."{table}" WHERE {where}').fetchone()[0])


def _total(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f'SELECT count(*) FROM main."{table}"').fetchone()[0])


def _backup(conn: sqlite3.Connection) -> Path:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = BACKUP_DIR / f"copilot_before_demo_split_{stamp}.sqlite"
    dest = sqlite3.connect(path)
    try:
        conn.backup(dest)
    finally:
        dest.close()
    return path


def _prepare_demo(demo_path: Path, *, replace: bool) -> None:
    from copilot.storage import CopilotStore

    if demo_path.exists():
        existing = sqlite3.connect(demo_path)
        try:
            has_rows = existing.execute("SELECT count(*) FROM predictions").fetchone()[0] > 0
        except sqlite3.DatabaseError:
            has_rows = False
        finally:
            existing.close()
        if has_rows and not replace:
            raise SystemExit(
                f"{demo_path} already contains demo rows; pass --replace-demo to overwrite."
            )
        if replace:
            demo_path.unlink()
    CopilotStore(demo_path)  # creates/migrates the schema


def split(
    db_path: Path, demo_path: Path, *, apply: bool, replace_demo: bool
) -> dict[str, object]:
    if not db_path.is_file():
        raise SystemExit(f"live DB not found: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.isolation_level = None
    counts = {
        table: {"rows": _count(conn, table, where), "total": _total(conn, table)}
        for table, where in STUB_TABLES
    }
    report: dict[str, object] = {"db": str(db_path), "demo_db": str(demo_path), "tables": counts}
    if not apply:
        conn.close()
        report["applied"] = False
        return report

    _prepare_demo(demo_path, replace=replace_demo)
    backup = _backup(conn)
    report["backup"] = str(backup)
    conn.execute("ATTACH DATABASE ? AS demo", (str(demo_path),))
    try:
        conn.execute("BEGIN IMMEDIATE")
        for table, where in STUB_TABLES:
            cols = _columns(conn, table)
            col_sql = ", ".join(f'"{c}"' for c in cols)
            conn.execute(
                f'INSERT INTO demo."{table}" ({col_sql}) '
                f'SELECT {col_sql} FROM main."{table}" WHERE {where}'
            )
        for table, where in reversed(STUB_TABLES):
            # The live DB enforces append-only tables with triggers; an explicit admin
            # move is the one sanctioned deletion path, so drop/reinstall those triggers
            # around the delete inside the same transaction.
            conn.execute(f'DROP TRIGGER IF EXISTS main."{table}_no_update"')
            conn.execute(f'DROP TRIGGER IF EXISTS main."{table}_no_delete"')
            conn.execute(f'DELETE FROM main."{table}" WHERE {where}')
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("DETACH DATABASE demo")

    from copilot.storage import install_append_only_triggers

    install_append_only_triggers(conn)

    for label, path in (("live", db_path), ("demo", demo_path)):
        check = sqlite3.connect(path)
        try:
            status = check.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            check.close()
        if status != "ok":
            raise SystemExit(f"integrity_check failed for {label} DB ({path}): {status}")

    report["applied"] = True
    report["live_remaining"] = {
        table: _total(conn, table) for table, _ in STUB_TABLES
    }
    conn.close()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="live SQLite DB")
    parser.add_argument("--demo-db", type=Path, default=DEFAULT_DEMO_DB, help="demo SQLite DB")
    parser.add_argument("--apply", action="store_true", help="perform the move (default: dry run)")
    parser.add_argument("--replace-demo", action="store_true", help="overwrite a non-empty demo DB")
    args = parser.parse_args(argv)
    report = split(args.db, args.demo_db, apply=args.apply, replace_demo=args.replace_demo)
    print(report)
    if not args.apply:
        print("\nDry run only. Re-run with --apply to move the stub rows.")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
