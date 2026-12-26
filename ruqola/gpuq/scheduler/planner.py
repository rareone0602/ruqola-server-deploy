"""Least discounted use first, protecting the first blocked job with EASY backfill."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ruqola.gpuq.scheduler.book import CardBook, valid_request
from ruqola.gpuq.scheduler.model import HOUR, Job, Plan, Running, Start
from ruqola.policy import GPUQ

FIFO_H = GPUQ.fifo_promotion_hours


def can_fit(cards: Mapping[int, float], job: Job) -> bool:
    """Return whether the host's static card capacities can ever satisfy job."""
    if not valid_request(job):
        return False
    pool = [cards[c] for c in set(job.join) if c in cards] if job.join else list(cards.values())
    need = 0.0 if job.mem_gb is None else job.mem_gb
    return sum(gb >= need for gb in pool) >= job.gpus


def plan(
    now: float,
    cards: Mapping[int, float],
    running: Sequence[Running],
    queue: Sequence[Job],
    usage: Mapping[str, float],
    free_gb: Mapping[int, float] | None = None,
    promised: Sequence[str] = (),
) -> Plan:
    """Compute immediate starts, reservations, and wait reasons for queued jobs."""
    active = {r.job.user for r in running}
    oldest: dict[str, tuple[float, str]] = {}
    for j in queue:
        if (
            j.user not in active
            and not j.join
            and can_fit(cards, j)
            and now - j.submit_t >= FIFO_H * HOUR
        ):
            arrival = (j.submit_t, j.id)
            oldest[j.user] = min(arrival, oldest.get(j.user, arrival))

    def priority(j: Job) -> tuple[int, float, float, str]:
        if j.join:
            return (0, 0.0, j.submit_t, j.id)
        if j.gpus > 1 and j.id in promised:
            return (1, float(promised.index(j.id)), j.submit_t, j.id)
        if oldest.get(j.user) == (j.submit_t, j.id):
            return (2, 0.0, j.submit_t, j.id)
        return (3, usage.get(j.user, 0.0), j.submit_t, j.id)

    book = CardBook(cards, running, now, free_gb)
    out = Plan()
    for job in sorted(queue, key=priority):
        if not can_fit(cards, job):
            out.waiting[job.id] = "impossible"
        elif picked := book.choose(job, now):
            book.add(job, picked, now)
            out.starts.append(Start(job.id, picked))
        elif job.join:
            out.waiting[job.id] = "room"
        elif not out.reservations and (slot := book.reserve(job)):
            out.reservations.append(slot)
        else:
            out.waiting[job.id] = "queued"
    return out
