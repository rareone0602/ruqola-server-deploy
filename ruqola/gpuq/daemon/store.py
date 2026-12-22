"""Private SQLite queue database and append-on-finish public JSONL history export."""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, cast

from ruqola.policy import PATHS

STATE_DIR = os.environ.get("GPUQD_STATE_DIR", str(PATHS.gpuq_state_dir))
PUBLIC_DIR = os.environ.get("GPUQD_PUBLIC_DIR", str(PATHS.gpuq_public_dir))


class Store:
    """Single-writer durable state for gpuqd."""

    def __init__(
        self,
        root: str | Path | None = None,
        public_dir: str | Path | None = None,
    ) -> None:
        explicit_root = root is not None
        self.root: Path = Path(STATE_DIR if root is None else root)
        if public_dir is not None:
            self.public_dir: Path = Path(public_dir)
        elif os.environ.get("GPUQD_PUBLIC_DIR"):
            self.public_dir = Path(os.environ["GPUQD_PUBLIC_DIR"])
        elif not explicit_root:
            self.public_dir = Path(PUBLIC_DIR)
        else:
            self.public_dir = self.root
        self.state: Path = self.root / "queue.db"
        self.ledger: Path = self.public_dir / "usage-gpuqd.jsonl"
        self.launch: Path = self.root / "launch"
        self._lock: IO[str] | None = None
        self._db: sqlite3.Connection | None = None

    @property
    def db(self) -> sqlite3.Connection:
        """Return open SQLite connection (requires prepare() first)."""
        if self._db is None:
            raise RuntimeError("Store.prepare() must be called before database access")
        return self._db

    def _check_migration_guards(self) -> None:
        legacy = self.root / "state.json"
        if legacy.exists():
            try:
                parsed: Any = json.loads(legacy.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError) as exc:
                raise RuntimeError("unreadable legacy state.json; resolve before starting") from exc
            if not isinstance(parsed, dict) or cast(dict[str, Any], parsed).get("jobs"):
                raise RuntimeError("drain the legacy queue before switching to SQLite")
        if not self.state.exists() or self.state.stat().st_size == 0:
            for ledger in {self.ledger, self.root / "usage-gpuqd.jsonl"}:
                if ledger.exists() and ledger.stat().st_size:
                    raise RuntimeError("history export without database, restore queue.db first")

    def prepare(self) -> None:
        """Acquire exclusive lock, enforce directory/file permissions, and open SQLite WAL."""
        if not self.root.exists():
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_file = (self.root / "daemon.lock").open("a", encoding="utf-8")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_file.close()
            raise
        self._lock = lock_file
        try:
            self._check_migration_guards()
            if self.public_dir != self.root:
                self.root.chmod(0o700)
                self.public_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
                self.public_dir.chmod(0o755)
            self.launch.mkdir(mode=0o700, exist_ok=True)
            self.launch.chmod(0o700)
            self.state.touch(mode=0o600, exist_ok=True)
            self.state.chmod(0o600)
            conn = sqlite3.connect(self.state, check_same_thread=False)
            if conn.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
                conn.close()
                raise RuntimeError("WAL is required")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("CREATE TABLE IF NOT EXISTS draining(uid INTEGER PRIMARY KEY)")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS jobs(
                id INTEGER PRIMARY KEY, data TEXT NOT NULL, promised INTEGER DEFAULT 0,
                receipt TEXT, record TEXT)"""
            )
            has_records = (
                conn.execute("SELECT 1 FROM jobs WHERE record IS NOT NULL LIMIT 1").fetchone()
                is not None
            )
            if not has_records:
                for ledger in {self.ledger, self.root / "usage-gpuqd.jsonl"}:
                    if ledger.exists() and ledger.stat().st_size:
                        conn.close()
                        raise RuntimeError(
                            "history export without database, restore queue.db first"
                        )
            self._db = conn
            self.export()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close SQLite connection and release the exclusive lock."""
        if self._db is not None:
            self._db.close()
            self._db = None
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def set_drain(self, uid: int, enabled: bool) -> None:
        """Mark or unmark a UID as draining."""
        sql = (
            "INSERT OR IGNORE INTO draining VALUES(?)"
            if enabled
            else "DELETE FROM draining WHERE uid=?"
        )
        with self.db:
            self.db.execute(sql, (uid,))

    def draining(self, uid: int) -> bool:
        """Return whether uid is currently drained."""
        return self.db.execute("SELECT 1 FROM draining WHERE uid=?", (uid,)).fetchone() is not None

    def load(self) -> tuple[dict[int, dict[str, Any]], tuple[str, ...]]:
        """Load active/queued jobs and current promised job IDs."""
        rows = self.db.execute("SELECT data, promised FROM jobs WHERE record IS NULL")
        jobs: dict[int, dict[str, Any]] = {}
        promised: list[str] = []
        for data, kept in rows:
            job: dict[str, Any] = json.loads(data)
            jobs[int(job["id"])] = job
            if kept:
                promised.append(str(job["id"]))
        return jobs, tuple(promised)

    def get(self, jid: int) -> dict[str, Any] | None:
        """Fetch one job dict (active or ended) by ID."""
        row = self.db.execute("SELECT data FROM jobs WHERE id=?", (jid,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, job: Mapping[str, Any]) -> None:
        """Persist active or queued job state transactionally."""
        with self.db:
            self.db.execute(
                """INSERT INTO jobs(id,data) VALUES(?,?)
                ON CONFLICT(id) DO UPDATE SET data=excluded.data WHERE record IS NULL""",
                (int(job["id"]), json.dumps(job, allow_nan=False)),
            )

    def promise(self, jid: str | int | None) -> None:
        """Persist the single currently promised job ID."""
        with self.db:
            self.db.execute("UPDATE jobs SET promised=0 WHERE promised=1")
            self.db.execute("UPDATE jobs SET promised=1 WHERE id=?", (jid,))

    def read_exit(self, jid: int) -> dict[str, Any] | None:
        """Read the exit hook receipt for a job, if written."""
        row = self.db.execute("SELECT receipt FROM jobs WHERE id=?", (jid,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def finish(
        self,
        job: Mapping[str, Any],
        record: Mapping[str, Any],
        rc: int | None,
        reason: str,
    ) -> None:
        """Retire a job atomically, stripping its private environment and recording its ledger row."""
        result = {"owner": job["owner"], "exit": rc, "reason": reason, "state": "ended"}
        line = json.dumps(record, allow_nan=False)
        with self.db:
            changed = self.db.execute(
                """UPDATE jobs SET data=?, record=?, receipt=NULL,
                promised=0 WHERE id=? AND record IS NULL""",
                (json.dumps(result), line, int(job["id"])),
            )
            if changed.rowcount != 1:
                raise RuntimeError("missing or already completed job")
        self.launch_path(int(job["id"])).unlink(missing_ok=True)
        self.export(line)

    def export(self, append_line: str | None = None) -> None:
        """Append one finished record to the public ledger or rebuild it atomically from SQLite."""
        if append_line is not None and self.ledger.exists():
            with self.ledger.open("a", encoding="utf-8") as f:
                f.write(append_line + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.ledger.chmod(0o644)
            return
        tmp = self.ledger.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for (line,) in self.db.execute(
                "SELECT record FROM jobs WHERE record IS NOT NULL ORDER BY rowid"
            ):
                print(line, file=f)
            f.flush()
            os.fsync(f.fileno())
        tmp.chmod(0o644)
        tmp.replace(self.ledger)

    def launch_path(self, jid: int) -> Path:
        """Return path of the transient systemd credential file for jid."""
        return self.launch / str(int(jid))

    def write_launch(self, jid: int, spec: Mapping[str, Any]) -> Path:
        """Write a root-only 0400 launch credential file consumed exclusively by PID 1."""
        path = self.launch_path(jid)
        with path.open("x", encoding="utf-8") as f:
            json.dump(spec, f)
        path.chmod(0o400)
        return path
