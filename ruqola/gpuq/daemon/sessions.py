"""Client terminal FD lifecycle and job attachment helpers for gpuqd."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import Any

from ruqola.gpuq.daemon.store import Store


def close_fds(fds: Iterable[int]) -> None:
    """Close each file descriptor in fds."""
    for fd in fds:
        os.close(fd)


def connect_client(
    clients: dict[int, Any],
    fds_map: dict[int, list[int]],
    orphans: dict[int, float],
    conn: Any,
    job: dict[str, Any],
    fds: list[int],
) -> None:
    """Bind a client socket (and queued terminal FDs if applicable) to a job."""
    jid = int(job["id"])
    conn.job = jid
    if job["mode"] != "detached" and job["state"] == "queued":
        fds_map[jid] = fds.copy()
        fds.clear()
    clients[jid] = conn
    orphans.pop(jid, None)


def attach_client(
    store: Store,
    clients: dict[int, Any],
    fds_map: dict[int, list[int]],
    orphans: dict[int, float],
    owned_fn: Callable[[dict[str, Any], int], bool],
    conn: Any,
    msg: dict[str, Any],
    fds: list[int],
) -> tuple[dict[str, Any], bool]:
    """Reattach a returning client to a live or recently ended job."""
    try:
        jid = msg.get("job")
        if type(jid) is not int or not 0 < jid < 2**31 or conn.job is not None:
            return {"ok": False, "error": "invalid job"}, False
        job = store.get(jid)
        if not job or not owned_fn(job, int(conn.peer[1])):
            return {"ok": False, "error": f"no job {jid} of yours here"}, False
        if job["state"] == "ended":
            return (
                {"ok": True, "state": "ended", "exit": job["exit"], "reason": job["reason"]},
                False,
            )
        if jid in clients or job["mode"] == "detached" or len(fds) != 3:
            return {"ok": False, "error": "job is not waiting for a terminal"}, False
        connect_client(clients, fds_map, orphans, conn, job, fds)
        return {"ok": True, "state": job["state"], "cards": job.get("cards")}, True
    finally:
        close_fds(fds)


def disconnect_client(
    jobs: dict[int, dict[str, Any]],
    clients: dict[int, Any],
    orphans: dict[int, float],
    conn: Any,
    now: float,
) -> bool:
    """Detach a closed client socket; return True when an attached job became orphaned."""
    jid = conn.job
    if jid is None or clients.get(jid) is not conn:
        return False
    del clients[jid]
    job = jobs[jid]
    if job["mode"] != "detached":
        orphans[jid] = now
        return True
    return False
