"""Authorize GPU compute contexts strictly by job UID, unit cgroup, and allocated card."""

from __future__ import annotations

import pwd
import re
from collections.abc import Iterable, Mapping
from typing import Any

from ruqola.gpuq.daemon.nvsmi import GpuProc
from ruqola.gpuq.daemon.procinfo import ProcInfo, read_proc


def job_of(cgroup: str) -> int | None:
    """Extract job ID from a gpuq transient unit cgroup path, or None."""
    m = re.match(r"/gpuq\.slice/gpuq-job-([0-9]+)\.service(?:/|$)", cgroup)
    return int(m[1]) if m else None


def outside(
    procs: Iterable[GpuProc],
    jobs: Mapping[int, Mapping[str, Any]],
    proc: str,
) -> dict[tuple[ProcInfo, int], int] | None:
    """Return GPU processes outside authorized gpuq jobs, or None if any process is unreadable."""
    unknown: dict[tuple[ProcInfo, int], int] = {}
    for p in procs:
        info = read_proc(p.pid, proc)
        if not info or not info.cgroup:
            return None
        jid = job_of(info.cgroup)
        job = jobs.get(jid) if jid is not None else None
        if job and info.uid == job["uid"] and p.card in job.get("cards", []):
            continue
        unknown[(info, p.card)] = p.used_mb
    return unknown


def username(uid: int) -> str:
    """Resolve Unix login name for uid, falling back to decimal string."""
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)
