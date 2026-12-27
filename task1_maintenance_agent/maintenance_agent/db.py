"""SQLite storage. All values are bound parameters; CHECK constraints back up Pydantic."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint          TEXT    NOT NULL,
    category           TEXT    NOT NULL CHECK (category IN ('Electrical','Mechanical','Sensor','Unknown')),
    priority           TEXT    NOT NULL CHECK (priority IN ('Low','Medium','High')),
    equipment_id       TEXT,
    summary            TEXT    NOT NULL,
    reasoning          TEXT    NOT NULL,
    confidence         REAL    NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    classified_by      TEXT    NOT NULL CHECK (classified_by IN ('llm','rules')),
    applied_policies   TEXT    NOT NULL,
    needs_human_review INTEGER NOT NULL CHECK (needs_human_review IN (0,1)),
    fallback_reason    TEXT,
    created_at         TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tickets_equipment ON tickets (equipment_id, created_at);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


class TicketStore:
    def __init__(self, path: str | Path = "maintenance.db"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def insert(self, row: dict) -> tuple[int, str]:
        created_at = _now().isoformat(timespec="seconds")
        data = {
            **row,
            "created_at": created_at,
            "applied_policies": json.dumps(row["applied_policies"]),
            "needs_human_review": int(row["needs_human_review"]),
        }
        columns = ", ".join(data)  # keys come from our own code, never from user input
        placeholders = ", ".join(f":{k}" for k in data)
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(f"INSERT INTO tickets ({columns}) VALUES ({placeholders})", data)
            return cursor.lastrowid, created_at

    def history(self, equipment_id: Optional[str], days: int = 30, limit: int = 5) -> dict:
        """Recent tickets for one machine: total count plus the newest few."""
        if not equipment_id:
            return {"count": 0, "recent": []}
        since = (_now() - timedelta(days=days)).isoformat(timespec="seconds")
        where = "WHERE equipment_id = ? AND created_at >= ?"
        args = (equipment_id.upper(), since)
        with closing(self._connect()) as conn:
            count = conn.execute(f"SELECT COUNT(*) FROM tickets {where}", args).fetchone()[0]
            rows = conn.execute(
                f"SELECT category, priority, summary, created_at FROM tickets {where} "
                "ORDER BY ticket_id DESC LIMIT ?",
                (*args, limit),
            ).fetchall()
        return {"count": count, "recent": [dict(r) for r in rows]}

    def all(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM tickets ORDER BY ticket_id").fetchall()
        return [
            {
                **dict(r),
                "applied_policies": json.loads(r["applied_policies"]),
                "needs_human_review": bool(r["needs_human_review"]),
            }
            for r in rows
        ]
