"""Rebuildable browsing index. Admission always comes from current_observations."""

import sqlite3

from utils.cover_selection import cover_order_sql
from utils.db.observations import REFUTED_SQL, WARNING_SQL

DAY = "substr(replace(timestamp, '-', ''), 1, 8)"

# Resolve both sides of updates, including foreign-key cascades. Parent changes
# enqueue their own filenames even when a child can no longer find its parent.
_NAMES = {
    "images": "SELECT @.filename",
    "detections": "SELECT @.image_filename",
    "manual_objects": "SELECT @.image_filename",
    "label_subjects": "SELECT @.image_filename",
    "classifications": "SELECT image_filename FROM detections WHERE detection_id=@.detection_id",
    "human_label_facts": "SELECT image_filename FROM label_subjects WHERE subject_id=@.subject_id",
    "sources": "SELECT filename FROM images WHERE source_id=@.source_id",
}


def initialize_browse_index(conn: sqlite3.Connection) -> None:
    """Install once per station. Bump the version when projection semantics change."""
    conn.execute("BEGIN IMMEDIATE")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='browse_v1'").fetchone():
        conn.commit()
        return
    conn.execute("DROP VIEW IF EXISTS browse_rows")
    conn.execute("DROP TABLE IF EXISTS browse_dirty")
    conn.execute("CREATE TABLE browse_dirty(filename TEXT NOT NULL)")
    for table, query in _NAMES.items():
        for action, refs in (
            ("insert", ["NEW"]),
            ("delete", ["OLD"]),
            ("update", ["OLD", "NEW"]),
        ):
            names = " UNION ".join(query.replace("@", ref) for ref in refs)
            conn.execute(f"DROP TRIGGER IF EXISTS browse_{table}_{action}")
            purge = ""
            if action == "delete" and table in {
                "images",
                "detections",
                "manual_objects",
            }:
                field = {
                    "images": "image_filename",
                    "detections": "detection_id",
                    "manual_objects": "manual_object_id",
                }[table]
                old = "filename" if table == "images" else field
                purge = f"DELETE FROM browse_v1 WHERE image_filename IN ({names}) AND {field}=OLD.{old};"
            conn.execute(f"""CREATE TRIGGER browse_{table}_{action} AFTER {action} ON {table}
                BEGIN {purge} INSERT INTO browse_dirty {names}; END""")
    columns = ", ".join(
        r[1]
        for r in conn.execute("PRAGMA table_info(current_observations)")
        if r[1] != "warning"
    )
    conn.execute(
        f"CREATE TABLE browse_v1 AS SELECT {columns} FROM current_observations"
    )
    # Refuting a proposal changes warnings on other images, too. Resolve this
    # one cross-image value live, using exactly the canonical expression.
    conn.execute(f"""CREATE VIEW browse_rows AS WITH {REFUTED_SQL}
        SELECT *, {WARNING_SQL} AS warning FROM browse_v1""")
    for name, expr in {
        "filename": "image_filename",
        "summary": "species_key, timestamp, origin, original_present, image_filename",
        "species": f"species_key, {cover_order_sql()}, object_key",
        "days": f"{DAY} WHERE species_key != 'Unknown_species'",
        "unknown": "timestamp WHERE unknown_bird",
        "stars": "timestamp WHERE COALESCE(is_favorite,0) != 0",
        "review": f"{DAY} WHERE active AND NOT answered AND NOT admitted",
    }.items():
        terms, _, condition = expr.partition(" WHERE ")
        predicate = f" WHERE {condition}" if condition else ""
        conn.execute(f"CREATE INDEX browse_{name} ON browse_v1({terms}){predicate}")
    conn.commit()


def begin_browse(conn: sqlite3.Connection) -> None:
    """Pin a clean read snapshot. Never upgrade a stale WAL read transaction."""
    conn.execute("BEGIN")
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='browse_dirty'"
    ).fetchone():
        return
    if not conn.execute("SELECT 1 FROM browse_dirty LIMIT 1").fetchone():
        return
    conn.rollback()
    conn.execute("BEGIN IMMEDIATE")
    columns = ", ".join(r[1] for r in conn.execute("PRAGMA table_info(browse_v1)"))
    conn.execute(
        "DELETE FROM browse_v1 WHERE image_filename IN (SELECT filename FROM browse_dirty)"
    )
    conn.execute(f"""INSERT INTO browse_v1 SELECT {columns} FROM current_observations
        WHERE image_filename IN (SELECT filename FROM browse_dirty)""")
    conn.execute("DELETE FROM browse_dirty")
    conn.commit()
    conn.execute("BEGIN")


def browse_source(conn: sqlite3.Connection) -> str:
    """Direct callers and a writer racing the new snapshot use canonical SQL."""
    if (
        conn.in_transaction
        and conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='browse_v1'"
        ).fetchone()
        and not conn.execute("SELECT 1 FROM browse_dirty LIMIT 1").fetchone()
    ):
        return "browse_rows"
    return "current_observations"
