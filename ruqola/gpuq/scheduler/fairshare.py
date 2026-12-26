"""Charge distinct cards held, discounted continuously with a seven-day half-life."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping

from ruqola.gpuq.scheduler.model import HOUR, Running
from ruqola.policy import GPUQ

HALF_LIFE_H = GPUQ.half_life_hours
HeldSpan = tuple[str, int, float, float]


def _validate_half_life(half_life_h: float) -> None:
    if math.isnan(half_life_h) or half_life_h <= 0:
        raise ValueError("half_life_h must be positive")


def held_intervals(
    history: Iterable[tuple[Running, float | None]],
    now: float,
) -> list[HeldSpan]:
    """Merge overlapping job runs per (user, card) into non-overlapping intervals."""
    spans: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for run, end_t in history:
        end = max(run.start_t, now if end_t is None else end_t)
        for card in run.cards:
            spans[(run.job.user, card)].append((run.start_t, end))
    merged: list[HeldSpan] = []
    for (user, card), items in spans.items():
        items.sort()
        cur_s, cur_e = items[0]
        for s, e in items[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((user, card, cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((user, card, cur_s, cur_e))
    return merged


def _decay(hours: float, half_life: float) -> tuple[float, float]:
    """Return weight of prior use and discounted hours earned over this interval."""
    if math.isinf(half_life):
        return 1.0, hours
    fade = 2.0 ** (-hours / half_life)
    return fade, half_life / math.log(2.0) * (1.0 - fade)


def decayed_usage(
    spans: Iterable[HeldSpan],
    now: float,
    half_life_h: float = HALF_LIFE_H,
) -> dict[str, float]:
    """Compute exponentially decayed card-hours per user at timestamp now."""
    _validate_half_life(half_life_h)
    usage: dict[str, float] = defaultdict(float)
    for user, _, start, end in spans:
        duration_h = max(0.0, (end - start) / HOUR)
        age_h = max(0.0, (now - end) / HOUR)
        _, gain = _decay(duration_h, half_life_h)
        fade, _ = _decay(age_h, half_life_h)
        usage[user] += gain * fade
    return dict(usage)


class UsageMeter:
    """Incremental decayed fair-share accounting for the event-driven simulator."""

    def __init__(
        self,
        now: float,
        half_life_h: float = HALF_LIFE_H,
        usage: Mapping[str, float] | None = None,
    ) -> None:
        _validate_half_life(half_life_h)
        self.half_life_h: float = half_life_h
        self.now: float = now
        self.usage: dict[str, float] = dict(usage or {})

    def advance(self, t: float, held: Mapping[str, int]) -> None:
        """Advance meter to timestamp t given distinct cards held per user."""
        dt = (t - self.now) / HOUR
        if dt < 0:
            raise ValueError("time went backwards")
        fade, gain = _decay(dt, self.half_life_h)
        for user in list(self.usage):
            self.usage[user] *= fade
        for user, cards in held.items():
            if cards:
                self.usage[user] = self.usage.get(user, 0.0) + cards * gain
        self.now = t
