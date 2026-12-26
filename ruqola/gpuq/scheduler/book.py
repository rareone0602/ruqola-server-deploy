"""Card availability during one pass; only running jobs of one owner may stack."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from ruqola.gpuq.scheduler.model import HOUR, Job, Reservation, Running


def valid_request(job: Job) -> bool:
    """Return whether a job's numeric fields are non-degenerate and finite."""
    return (
        job.gpus > 0
        and math.isfinite(job.limit_h)
        and job.limit_h >= 0
        and (job.mem_gb is None or (math.isfinite(job.mem_gb) and job.mem_gb > 0))
    )


class CardBook:
    """Tracks per-card time/VRAM spans for scheduling and reservation placement."""

    def __init__(
        self,
        cards: Mapping[int, float],
        running: Iterable[Running],
        now: float,
        free_gb: Mapping[int, float] | None = None,
    ) -> None:
        self.cap: dict[int, float] = dict(cards)
        self.now: float = now
        self.free: dict[int, float] | None = None if free_gb is None else dict(free_gb)
        self.spans: dict[int, list[tuple[float, float, str | None, float]]] = {c: [] for c in cards}
        for r in running:
            for c in r.cards:
                # An overrun still owns its card.
                mem = r.job.mem_gb or self.cap[c]
                self.spans[c].append((r.start_t, max(now + 60, r.end_by), r.job.user, mem))

    def add(self, job: Job, cards: Iterable[int], start: float) -> None:
        """Record a planned start or future reservation on the given cards."""
        for c in cards:
            # Future reservations are exclusive, even for the same user.
            owner: str | None = job.user if start == self.now else None
            mem = job.mem_gb or self.cap[c]
            self.spans[c].append((start, start + job.limit_h * HOUR, owner, mem))
            if start == self.now and self.free is not None:
                self.free[c] -= mem

    def choose(self, job: Job, t: float) -> tuple[int, ...] | None:
        """Select cards for job at time t, packing onto the user's own cards first."""
        if not valid_request(job):
            return None
        end = t + job.limit_h * HOUR
        fits: list[tuple[bool, int]] = []
        for c, cap in self.cap.items():
            if self.free is not None and c not in self.free:
                continue
            if job.join and c not in job.join:
                continue
            spans = [(u, gb) for s, e, u, gb in self.spans[c] if (s < end or s == t) and t < e]
            if (spans and job.mem_gb is None) or any(u != job.user for u, _ in spans):
                continue
            free = (
                self.free.get(c, 0.0)
                if self.free is not None and t == self.now
                else cap - sum(gb for _, gb in spans)
            )
            if (job.mem_gb or cap) <= min(cap, free):
                fits.append((not spans, c))
        if len(fits) >= job.gpus:
            return tuple(sorted(c for _, c in sorted(fits)[: job.gpus]))
        return None

    def reserve(self, job: Job) -> Reservation | None:
        """Reserve the earliest future completion time when job can start."""
        future = {e for spans in self.spans.values() for _, e, *_ in spans if e > self.now}
        for t in sorted(future):
            if cards := self.choose(job, t):
                self.add(job, cards, t)
                return Reservation(job.id, t, cards)
        return None
