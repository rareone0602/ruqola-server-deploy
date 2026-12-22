"""Root exit hook executed via ExecStopPost to record job exit receipts in SQLite."""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import sys
import time

_IGNORED_SIGNALS = (
    signal.SIGINT,
    signal.SIGTERM,
    signal.SIGHUP,
    signal.SIGQUIT,
    signal.SIGUSR1,
    signal.SIGUSR2,
)


def main(path: str, jid: str) -> None:
    """Record a transient job unit's final status into queue.db."""
    for sig in _IGNORED_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    report = {
        "result": os.getenv("SERVICE_RESULT"),
        "code": os.getenv("EXIT_CODE"),
        "status": os.getenv("EXIT_STATUS"),
        "invocation": os.getenv("INVOCATION_ID"),
        "t": time.time(),
    }
    db = sqlite3.connect(f"file:{path}?mode=rw", uri=True, timeout=15)
    with db:
        changed = db.execute(
            """UPDATE jobs SET receipt=? WHERE id=?
            AND record IS NULL AND receipt IS NULL""",
            (json.dumps(report), int(jid)),
        )
        if changed.rowcount != 1:
            raise RuntimeError("unknown or duplicate job exit")
    db.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
