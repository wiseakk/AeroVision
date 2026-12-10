from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


class Storage:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    report TEXT NOT NULL
                )
            """)

    def save(self, report: dict) -> int:
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(sqlite3.connect(self.path)) as connection, connection:
            cursor = connection.execute("INSERT INTO experiments (created_at, report) VALUES (?, ?)",
                                        (created, json.dumps(report, ensure_ascii=False, allow_nan=False)))
            return cursor.lastrowid

    def history(self) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute("SELECT id, created_at FROM experiments ORDER BY id DESC LIMIT 30").fetchall()
        return [{"id": run_id, "created_at": created} for run_id, created in rows]

    def get(self, run_id: int) -> dict | None:
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute("SELECT created_at, report FROM experiments WHERE id = ?", (run_id,)).fetchone()
        if row:
            return {"id": run_id, "created_at": row[0], **json.loads(row[1])}
        return None
