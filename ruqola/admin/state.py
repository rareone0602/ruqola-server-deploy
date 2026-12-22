"""Persistent SQLite administrative state for UID retirement, quotas, disk alerts, and cleanup."""

from __future__ import annotations

import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from ruqola.policy import PATHS

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS retired_uids "
    "(uid INTEGER PRIMARY KEY, username TEXT NOT NULL, retired_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS quota_notices "
    "(username TEXT PRIMARY KEY, last_sent_ts REAL NOT NULL, urgent INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS disk_alerts "
    "(mount TEXT PRIMARY KEY, last_sent_ts REAL NOT NULL, urgent INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cleanup_meta "
    "(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
)
_LAST_WARN_OK_KEY = "last_warn_ok_ts"


class AdminState:
    """SQLite WAL state store for retired UIDs, quota/disk cooldowns, and cleanup metadata."""

    def __init__(
        self, state_dir: Path = PATHS.ruqola_state_dir, *, read_only: bool = False
    ) -> None:
        self._state_dir = state_dir
        self._db_path = state_dir / "state.db"
        self._read_only = read_only
        self._closed = False
        self._conn: sqlite3.Connection | None = None

        if read_only:
            if self._db_path.is_file():
                conn = sqlite3.connect(
                    f"{self._db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0
                )
                conn.execute("PRAGMA query_only = ON")
                self._conn = conn
            return

        self._state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self._state_dir, 0o700)
        os.close(os.open(self._db_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600))
        os.chmod(self._db_path, 0o600)

        conn = sqlite3.connect(self._db_path, timeout=30.0)
        try:
            row: tuple[Any, ...] | None = conn.execute("PRAGMA journal_mode=WAL").fetchone()
            if row is None or str(row[0]).lower() != "wal":
                raise RuntimeError(f"SQLite WAL mode is required for {str(self._db_path)!r}")
            conn.execute("PRAGMA synchronous=FULL")
            with conn:
                for stmt in _SCHEMA:
                    conn.execute(stmt)
        except BaseException:
            conn.close()
            raise
        self._conn = conn

    @property
    def state_dir(self) -> Path:
        """Return the directory holding the administrative SQLite database."""
        return self._state_dir

    @property
    def db_path(self) -> Path:
        """Return the path to the administrative SQLite database file."""
        return self._db_path

    def __enter__(self) -> AdminState:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, tb
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._closed = True
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _conn_for(self, *, write: bool = False) -> sqlite3.Connection | None:
        if self._closed:
            raise RuntimeError("AdminState connection is closed")
        if write and self._read_only:
            raise RuntimeError("AdminState is read-only")
        return self._conn

    def _query_one(self, sql: str, params: tuple[Any, ...] = ()) -> tuple[Any, ...] | None:
        conn = self._conn_for()
        if conn is None:
            return None
        try:
            return conn.execute(sql, params).fetchone()
        except sqlite3.OperationalError:
            return None

    def is_retired_uid(self, uid: int) -> bool:
        """Return whether a numeric UID has been permanently retired."""
        return self._query_one("SELECT 1 FROM retired_uids WHERE uid = ?", (uid,)) is not None

    def retired_uids(self) -> set[int]:
        """Return the complete set of permanently retired numeric UIDs."""
        conn = self._conn_for()
        if conn is None:
            return set()
        try:
            rows: list[tuple[Any, ...]] = conn.execute("SELECT uid FROM retired_uids").fetchall()
        except sqlite3.OperationalError:
            return set()
        return {int(row[0]) for row in rows}

    def retire_uid(self, uid: int, username: str, retired_at: str | None = None) -> None:
        """Permanently record a deleted account's UID so it is never reassigned."""
        if type(uid) is not int or uid < 0:
            raise ValueError(f"Invalid UID for retirement: {uid!r}")
        ts = retired_at if retired_at is not None else datetime.now(UTC).isoformat()
        conn = self._conn_for(write=True)
        assert conn is not None
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO retired_uids (uid, username, retired_at) VALUES (?, ?, ?)",
                (uid, username, ts),
            )

    def last_quota_notice(self, username: str) -> tuple[float, bool] | None:
        """Return the last recorded quota notification timestamp and urgency flag."""
        row = self._query_one(
            "SELECT last_sent_ts, urgent FROM quota_notices WHERE username = ?", (username,)
        )
        return (float(row[0]), bool(row[1])) if row is not None else None

    def record_quota_notice(self, username: str, sent_at: float, urgent: bool) -> None:
        """Upsert the timestamp and urgency of the latest quota warning sent to username."""
        conn = self._conn_for(write=True)
        assert conn is not None
        with conn:
            conn.execute(
                "INSERT INTO quota_notices (username, last_sent_ts, urgent) VALUES (?, ?, ?) "
                "ON CONFLICT(username) DO UPDATE SET "
                "last_sent_ts = excluded.last_sent_ts, urgent = excluded.urgent",
                (username, float(sent_at), int(bool(urgent))),
            )

    def last_disk_alert(self, mount: str) -> tuple[float, bool] | None:
        """Return the last recorded disk-space alert timestamp and urgency flag for mount."""
        row = self._query_one(
            "SELECT last_sent_ts, urgent FROM disk_alerts WHERE mount = ?", (mount,)
        )
        return (float(row[0]), bool(row[1])) if row is not None else None

    def record_disk_alert(self, mount: str, sent_at: float, urgent: bool) -> None:
        """Upsert the timestamp and urgency of the latest disk alert sent for mount."""
        conn = self._conn_for(write=True)
        assert conn is not None
        with conn:
            conn.execute(
                "INSERT INTO disk_alerts (mount, last_sent_ts, urgent) VALUES (?, ?, ?) "
                "ON CONFLICT(mount) DO UPDATE SET "
                "last_sent_ts = excluded.last_sent_ts, urgent = excluded.urgent",
                (mount, float(sent_at), int(bool(urgent))),
            )

    def last_scratch_warn_ok(self) -> float | None:
        """Return epoch timestamp of the last successful scratch warning pass, or None."""
        row = self._query_one(
            "SELECT value FROM cleanup_meta WHERE key = ?", (_LAST_WARN_OK_KEY,)
        )
        if row is None:
            return None
        try:
            return float(row[0])
        except (TypeError, ValueError):
            return None

    def record_scratch_warn_ok(self, ts: float) -> None:
        """Record the epoch timestamp of a successful scratch warning pass."""
        conn = self._conn_for(write=True)
        assert conn is not None
        with conn:
            conn.execute(
                "INSERT INTO cleanup_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_LAST_WARN_OK_KEY, str(float(ts))),
            )

    def clear_scratch_warn_ok(self) -> None:
        """Delete the recorded scratch warning timestamp so the next run is warn-only."""
        conn = self._conn_for(write=True)
        assert conn is not None
        with conn:
            conn.execute("DELETE FROM cleanup_meta WHERE key = ?", (_LAST_WARN_OK_KEY,))
