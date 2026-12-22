"""Compare the live fair-share scheduler with a first-fit queue on the same trace."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from ruqola.gpuq.scheduler.book import CardBook
from ruqola.gpuq.scheduler.model import Job, Plan, Running, Start
from ruqola.gpuq.scheduler.planner import plan


def _free(cards: Mapping[int, float], vram: str) -> dict[int, float] | None:
    return {c: math.inf for c in cards} if vram == "trust" else None


class FairPolicy:
    """Simulator adapter for the production fair-share planner."""

    def __init__(self, vram: str = "declared") -> None:
        self.vram: str = vram
        self.promised: tuple[str, ...] = ()

    def decide(
        self,
        now: float,
        cards: Mapping[int, float],
        running: Sequence[Running],
        queue: Sequence[Job],
        usage: Mapping[str, float],
    ) -> Plan:
        out = plan(now, cards, running, queue, usage, _free(cards, self.vram), self.promised)
        self.promised = tuple(r.job_id for r in out.reservations)
        return out


class GreedyPolicy:
    """FIFO first-fit baseline policy for simulator comparison."""

    def __init__(self, vram: str = "declared") -> None:
        self.vram: str = vram

    def decide(
        self,
        now: float,
        cards: Mapping[int, float],
        running: Sequence[Running],
        queue: Sequence[Job],
        usage: Mapping[str, float],
    ) -> Plan:
        del usage
        book = CardBook(cards, running, now, _free(cards, self.vram))
        out = Plan()
        for job in sorted(queue, key=lambda j: (j.submit_t, j.id)):
            if picked := book.choose(job, now):
                book.add(job, picked, now)
                out.starts.append(Start(job.id, picked))
        return out
