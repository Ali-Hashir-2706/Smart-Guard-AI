"""SQLite storage."""
import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  username TEXT PRIMARY KEY, salt BLOB NOT NULL, hash BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY, username TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS cameras (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, kind TEXT NOT NULL,
  source TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 0, adaptive TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, camera_id INTEGER NOT NULL, camera_name TEXT NOT NULL,
  category TEXT NOT NULL, confidence REAL NOT NULL, detected_at REAL NOT NULL,
  video_time REAL, frames_hit INTEGER NOT NULL, latency_s REAL NOT NULL,
  snapshot TEXT, detector TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'new',
  reviewed_by TEXT);
CREATE INDEX IF NOT EXISTS events_time ON events (detected_at DESC);
"""
REVIEW_STATUSES = ("new", "acknowledged", "confirmed", "false_alarm")


class Database:
    def __init__(self, path: Path):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    def query(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def execute(self, sql: str, args=()) -> tuple[int, int]:
        """Return (last row id, affected rows)."""
        with self._lock, self._conn:
            cur = self._conn.execute(sql, args)
            return cur.lastrowid, cur.rowcount

    def close(self):
        with self._lock:
            self._conn.close()

    # cameras
    def cameras(self) -> list[dict]:
        return [self._camera(r) for r in self.query("SELECT * FROM cameras ORDER BY id")]

    def camera(self, camera_id: int) -> dict | None:
        rows = self.query("SELECT * FROM cameras WHERE id=?", (camera_id,))
        return self._camera(rows[0]) if rows else None

    @staticmethod
    def _camera(row: dict) -> dict:
        row["adaptive"] = json.loads(row["adaptive"])
        row["enabled"] = bool(row["enabled"])
        return row

    # events
    def add_event(self, **fields) -> int:
        fields.setdefault("detected_at", time.time())
        keys = ",".join(fields)
        marks = ",".join("?" * len(fields))
        return self.execute(f"INSERT INTO events ({keys}) VALUES ({marks})", tuple(fields.values()))[0]

    def events(self, camera_id=None, category=None, status=None, since=None, until=None,
               limit: int = 100, offset: int = 0) -> tuple[list[dict], int]:
        clauses, args = [], []
        for clause, value in (("camera_id=?", camera_id), ("category=?", category), ("status=?", status),
                              ("detected_at>=?", since), ("detected_at<?", until)):
            if value is not None:
                clauses.append(clause)
                args.append(value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        total = self.query(f"SELECT COUNT(*) AS n FROM events{where}", args)[0]["n"]
        rows = self.query(f"SELECT * FROM events{where} ORDER BY detected_at DESC, id DESC LIMIT ? OFFSET ?",
                          (*args, limit, offset))
        return rows, total
