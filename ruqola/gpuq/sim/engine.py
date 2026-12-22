"""Replay a job trace under a scheduling policy, one event at a time."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from ruqola.gpuq.scheduler.fairshare import UsageMeter
from ruqola.gpuq.scheduler.model import HOUR, Job, Plan, Running

_FINISH, _ARRIVE = 0, 1


class Policy(Protocol):
    """Scheduling policy interface evaluated by the simulator."""

    def decide(
        self,
        now: float,
        cards: Mapping[int, float],
        running: Sequence[Running],
        queue: Sequence[Job],
        usage: Mapping[str, float],
    ) -> Plan: ...


@dataclass(frozen=True)
class TraceJob:
    """Historical or synthetic job entry with real runtime."""

    job: Job
    run_h: float
    real_start_t: float | None = None
    after: str | None = None
    gap_s: float = 0.0


def _empty_float_map() -> dict[str, float]:
    return {}


def _empty_int_map() -> dict[str, int]:
    return {}


def _empty_str_list() -> list[str]:
    return []


@dataclass
class Result:
    """Aggregated simulation timestamps, fair-share usage, and utilisation metrics."""

    arrive: dict[str, float] = field(default_factory=_empty_float_map)
    held_at_arrival: dict[str, int] = field(default_factory=_empty_int_map)
    start: dict[str, float] = field(default_factory=_empty_float_map)
    end: dict[str, float] = field(default_factory=_empty_float_map)
    first_promise: dict[str, float] = field(default_factory=_empty_float_map)
    usage: dict[str, float] = field(default_factory=_empty_float_map)
    held_card_h: float = 0.0
    idle_while_waiting_h: float = 0.0
    span_h: float = 0.0
    never_started: list[str] = field(default_factory=_empty_str_list)


def _held_by_user(running: Mapping[str, Running]) -> dict[str, int]:
    cards: dict[str, set[int]] = {}
    for r in running.values():
        cards.setdefault(r.job.user, set()).update(r.cards)
    return {u: len(c) for u, c in cards.items()}


def _seed_events(
    trace: Sequence[TraceJob],
) -> tuple[list[tuple[float, int, int, str | TraceJob]], dict[str, list[TraceJob]], int]:
    events: list[tuple[float, int, int, str | TraceJob]] = []
    followers: dict[str, list[TraceJob]] = {}
    ids = {tj.job.id for tj in trace}
    seq = 0
    for tj in trace:
        if tj.after is not None and tj.after in ids:
            followers.setdefault(tj.after, []).append(tj)
        else:
            heapq.heappush(events, (tj.job.submit_t, _ARRIVE, seq, tj))
            seq += 1
    return events, followers, seq


def simulate(
    trace: Sequence[TraceJob],
    policy: Policy,
    cards: Mapping[int, float],
) -> Result:
    """Run discrete-event replay of trace under policy across cards."""
    res = Result()
    if not trace:
        return res
    ids = {tj.job.id for tj in trace}
    events, followers, seq = _seed_events(trace)
    if not events:
        res.never_started = sorted(ids)
        return res
    first = min(e[0] for e in events)
    meter = UsageMeter(now=first)
    queue: dict[str, TraceJob] = {}
    running: dict[str, Running] = {}
    runtime: dict[str, float] = {}
    prev = first
    while events:
        t = events[0][0]
        if t > prev:
            meter.advance(t, _held_by_user(running))
            busy = {c for r in running.values() for c in r.cards}
            res.held_card_h += len(busy) * (t - prev) / HOUR
            if queue:
                res.idle_while_waiting_h += (len(cards) - len(busy)) * (t - prev) / HOUR
            prev = t
        while events and events[0][0] == t:
            _, kind, _, item = heapq.heappop(events)
            if kind == _FINISH:
                assert isinstance(item, str)
                running.pop(item)
                res.end[item] = t
                for nxt in followers.pop(item, ()):
                    at = t + nxt.gap_s
                    nxt_job = replace(nxt, job=replace(nxt.job, submit_t=at))
                    heapq.heappush(events, (at, _ARRIVE, seq, nxt_job))
                    seq += 1
            elif kind == _ARRIVE:
                assert isinstance(item, TraceJob)
                queue[item.job.id] = item
                res.arrive[item.job.id] = t
                res.held_at_arrival[item.job.id] = _held_by_user(running).get(item.job.user, 0)
                runtime[item.job.id] = min(item.run_h, item.job.limit_h)
        decision = policy.decide(
            t,
            cards,
            list(running.values()),
            [q.job for q in queue.values()],
            meter.usage,
        )
        for s in decision.starts:
            job = queue.pop(s.job_id).job
            running[job.id] = Running(job=job, cards=s.cards, start_t=t)
            res.start[job.id] = t
            heapq.heappush(events, (t + runtime[job.id] * HOUR, _FINISH, seq, job.id))
            seq += 1
        for r in decision.reservations:
            res.first_promise.setdefault(r.job_id, r.start_t)
    res.usage = dict(meter.usage)
    res.span_h = (prev - first) / HOUR
    res.never_started = sorted(ids - res.start.keys())
    return res
