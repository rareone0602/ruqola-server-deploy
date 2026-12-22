"""Read CSV ledger exports as simulator jobs."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import overload

from ruqola.gpuq.scheduler.model import Job
from ruqola.gpuq.sim.engine import TraceJob

CHAIN_S = 60.0


@overload
def _num(text: str | None, default: float) -> float: ...


@overload
def _num(text: str | None, default: None) -> float | None: ...


def _num(text: str | None, default: float | None) -> float | None:
    return float(text) if text not in ("", None) else default


def _chain(
    jobs: Sequence[TraceJob],
    ends: Mapping[str, tuple[str, float]],
) -> list[TraceJob]:
    """Link each job to the same user's job that ended at most CHAIN_S before it."""
    out: list[TraceJob] = []
    for tj in jobs:
        prev = [
            (end, jid)
            for jid, (user, end) in ends.items()
            if user == tj.job.user
            and jid != tj.job.id
            and 0.0 <= tj.job.submit_t - end <= CHAIN_S
        ]
        if prev:
            end, jid = max(prev)
            tj = replace(tj, after=jid, gap_s=tj.job.submit_t - end)
        out.append(tj)
    return out


def load_trace(
    path: str | Path,
    default_mem_gb: float = 120.0,
    default_limit_h: float = 48.0,
    since: float | None = None,
    until: float | None = None,
    max_limit_h: float | None = None,
    fixed_limit_h: float | None = None,
) -> list[TraceJob]:
    """Load simulator TraceJob entries from a CSV trace file."""
    jobs: list[TraceJob] = []
    ends: dict[str, tuple[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            submit = float(row["submit_s"])
            if (since is not None and submit < since) or (until is not None and submit >= until):
                continue
            limit = _num(row["limit_h"], default_limit_h)
            if max_limit_h is not None:
                limit = min(limit, max_limit_h)
            if fixed_limit_h is not None:
                limit = fixed_limit_h
            job = Job(
                id=row["id"],
                user=row["user"],
                gpus=int(row["gpus_requested"]),
                mem_gb=_num(row["memory_gb"], default_mem_gb),
                limit_h=limit,
                submit_t=submit,
            )
            jobs.append(
                TraceJob(
                    job=job,
                    run_h=min(_num(row["elapsed_h"], 0.0), limit),
                    real_start_t=_num(row["start_s"], None),
                )
            )
            end_s = _num(row["end_s"], None)
            if end_s is not None:
                ends[row["id"]] = (row["user"], end_s)
    jobs.sort(key=lambda t: (t.job.submit_t, t.job.id))
    return _chain(jobs, ends)
