"""Summary metrics from a replay: waits, utilisation, and promise slips."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TypeVar

from ruqola.gpuq.scheduler.model import HOUR
from ruqola.gpuq.sim.engine import Result, TraceJob

SLACK_S = 60.0
_G = TypeVar("_G")


def percentile(xs: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile; None for empty sequences."""
    if not xs:
        return None
    ordered = sorted(xs)
    return ordered[max(0, math.ceil(p / 100.0 * len(ordered)) - 1)]


def wait_stats(
    res: Result,
    trace: Sequence[TraceJob],
    key: Callable[[TraceJob], _G],
    since: float | None = None,
) -> dict[_G, dict[str, int | float | None]]:
    """Compute wait-time summary statistics in hours grouped by key(TraceJob)."""
    waits: dict[_G, list[float]] = defaultdict(list)
    missing: dict[_G, int] = defaultdict(int)
    for tj in trace:
        if since is not None and tj.job.submit_t < since:
            continue
        group = key(tj)
        start = res.start.get(tj.job.id)
        if start is None:
            missing[group] += 1
            waits.setdefault(group, [])
        else:
            arrived = res.arrive.get(tj.job.id, tj.job.submit_t)
            waits[group].append((start - arrived) / HOUR)
    out: dict[_G, dict[str, int | float | None]] = {}
    for group, ws in waits.items():
        out[group] = {
            "n": len(ws),
            "mean": sum(ws) / len(ws) if ws else None,
            "p50": percentile(ws, 50),
            "p90": percentile(ws, 90),
            "p99": percentile(ws, 99),
            "max": max(ws, default=None),
            "over_1h": sum(w > 1 for w in ws),
            "over_6h": sum(w > 6 for w in ws),
            "over_24h": sum(w > 24 for w in ws),
            "never_started": missing[group],
        }
    return out


def promise_slips(
    res: Result,
    trace: Sequence[TraceJob],
) -> dict[str, int | float | None]:
    """Measure how often a promised start time slipped past SLACK_S."""
    slips: list[float] = []
    for tj in trace:
        jid = tj.job.id
        if jid in res.first_promise and jid in res.start:
            slips.append((res.start[jid] - res.first_promise[jid]) / HOUR)
    late = [s for s in slips if s * HOUR > SLACK_S]
    return {
        "promised": len(slips),
        "late": len(late),
        "median_late_h": percentile(late, 50),
        "worst_h": max(late, default=0.0),
    }


def utilisation(res: Result, n_cards: int) -> float | None:
    """Fraction of card-hours occupied over the replay span."""
    return res.held_card_h / (n_cards * res.span_h) if res.span_h else None
