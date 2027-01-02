"""One large transaction must not leave a large WAL file behind for good."""

from pathlib import Path

import pytest

from utils.db import connection


def test_wal_file_shrinks_after_a_large_transaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(connection, "get_config", lambda: {"OUTPUT_DIR": str(tmp_path)})
    wal = tmp_path / f"{connection.DB_FILENAME}-wal"
    conn = connection.get_connection()
    try:
        conn.execute("CREATE TABLE filler (data BLOB)")
        conn.executemany(
            "INSERT INTO filler VALUES (zeroblob(?))", [(1024 * 1024,)] * 48
        )
        conn.commit()
        assert wal.stat().st_size > connection.WAL_FILE_LIMIT_BYTES

        for _ in range(3):  # a later write starts the file over
            conn.execute("INSERT INTO filler VALUES (1)")
            conn.commit()

        assert wal.stat().st_size <= connection.WAL_FILE_LIMIT_BYTES
    finally:
        conn.close()
