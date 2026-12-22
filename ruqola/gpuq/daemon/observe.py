"""Observe GPU hardware state, untracked contexts, and eligible queued jobs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ruqola.gpuq.daemon.holders import outside
from ruqola.gpuq.daemon.jobs import as_job, as_running, format_cards
from ruqola.gpuq.daemon.nvsmi import IDLE_MB, Card, read_cards, read_procs
from ruqola.gpuq.daemon.stopper import Stopper, UntrackedRow
from ruqola.gpuq.scheduler.model import HOUR, Job, Running


@dataclass(frozen=True)
class HostObservation:
    """Coherent GPU and process snapshot for one scheduling pass."""

    cards: dict[int, Card]
    table: dict[str, int]
    free: dict[int, float]
    untracked: list[UntrackedRow]
    running: list[Running]
    starting: list[Running]
    pending: set[int]


def observe_host(
    *,
    nvsmi: str | None,
    minors_fn: Callable[[], dict[str, int] | None],
    proc: str,
    allocated: Mapping[int, dict[str, Any]],
    stopper: Stopper,
    now: float,
    log: Callable[[str], object],
) -> tuple[HostObservation | None, str]:
    """Read cards, processes, driver minors, and untracked occupancy fail-closed."""
    cards = read_cards(nvsmi)
    if not cards or (procs := read_procs(cards, nvsmi)) is None:
        return None, "nvidia-smi did not answer reliably"
    table = minors_fn()
    if not table or set(table) != {c.uuid for c in cards.values()}:
        return None, "incomplete GPU inventory"
    for job in allocated.values():
        if any(c not in cards or cards[c].uuid != u for c, u in zip(job["cards"], job["uuids"])):
            return None, "allocated GPU identity changed"
    other = outside(procs, allocated, proc)
    if other is None:
        return None, "cannot identify GPU process"
    untracked = stopper.observe(now, other, cards, proc, nvsmi, log)
    if untracked is None:
        return None, "GPU context recheck failed"

    blocked = {card for _, card in other}
    running = [as_running(j) for j in allocated.values() if j["state"] == "running"]
    starting = [as_running(j) for j in allocated.values() if j["state"] == "starting"]
    busy = {c for r in running for c in r.cards}
    pending = {c for r in starting for c in r.cards}
    free: dict[int, float] = {}
    for i, c in cards.items():
        if i in blocked:
            continue
        if i in pending:
            free[i] = 0.0
        elif i in busy:
            free[i] = c.free_gb
        elif c.used_mb <= IDLE_MB:
            free[i] = c.total_gb
        else:
            untracked.append(("unknown", i, c.used_mb, now, []))

    obs = HostObservation(
        cards=cards,
        table=table,
        free=free,
        untracked=untracked,
        running=running,
        starting=starting,
        pending=pending,
    )
    return obs, ""


def waiting_jobs(
    *,
    jobs: Mapping[int, dict[str, Any]],
    orphans: Mapping[int, float],
    draining_fn: Callable[[int], bool],
    owned_fn: Callable[[dict[str, Any], int], bool],
    holds_fn: Callable[[list[int | str]], dict[int, float]],
    cancel_fn: Callable[..., None],
    now: float,
) -> list[Job]:
    """Return schedulable queued jobs, cancelling accounts that changed or lost card holds."""
    queue: list[Job] = []
    for job in list(jobs.values()):
        if job["state"] != "queued" or int(job["id"]) in orphans:
            continue
        if draining_fn(int(job["uid"])) or not owned_fn(job, int(job["uid"])):
            cancel_fn(job, "account changed", now)
        elif not job["devices"]:
            queue.append(as_job(job))
        else:
            holds = holds_fn(job["owner"])
            end = min(holds.get(c, 0.0) for c in job["devices"])
            if end <= now:
                cancel_fn(
                    job,
                    "released",
                    now,
                    message=(
                        f"job {job['id']} was cancelled: your job(s) on GPU "
                        f"{format_cards(job['devices'])} ended before there was room. "
                        "Please submit it again without --devices."
                    ),
                )
            else:
                queue.append(as_job(job, (end - now) / HOUR))
    return queue
