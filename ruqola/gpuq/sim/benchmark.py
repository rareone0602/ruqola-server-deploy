"""Reproducible four-card replays without a private ledger."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator, Sequence

from ruqola.gpuq.scheduler.model import HOUR, MAX_RUNTIME_H, Job
from ruqola.gpuq.sim.engine import TraceJob, simulate
from ruqola.gpuq.sim.policies import FairPolicy
from ruqola.gpuq.sim.report import promise_slips, utilisation, wait_stats
from ruqola.gpuq.sim.run import CARDS


def request(name: str, user: str, t: float, n: int, hours: float) -> TraceJob:
    """Create a synthetic TraceJob submitted at hour t requesting n cards."""
    return TraceJob(Job(name, user, n, 120.0, MAX_RUNTIME_H, t * HOUR), hours)


def mixed() -> Iterator[TraceJob]:
    """Yield a deterministic 400-job mixed-size workload across 8 users."""
    rng = random.Random(168)
    for i in range(400):
        n = rng.choices([1, 2, 3, 4], [78, 18, 3, 1])[0]
        yield request(str(i), str(rng.randrange(8)), i * 0.8, n, rng.choice([0.5, 1.0, 2.0, 3.0, 5.0]))


def stream() -> Iterator[TraceJob]:
    """Yield an incumbent heavy user competing against fresh 1-card users."""
    yield request("prior", "big", 0.0, 4, 12.0)
    for i in range(100):
        yield request(str(i), str(i), 12.0 + i * 0.5, 1, 2.0)
    for i, n in enumerate([2, 3, 4]):
        yield request(f"big{n}", "big", 13.75 + i * 12.0, n, 2.0)


def benchmark(
    trace: Sequence[TraceJob],
) -> tuple[
    dict[int | str, dict[str, int | float | None]],
    float | None,
    float | None,
    dict[str, int | float | None],
]:
    """Run FairPolicy on trace and return wait stats, Jain index, utilisation, and slips."""
    result = simulate(trace, FairPolicy(), CARDS)
    stats: dict[int | str, dict[str, int | float | None]] = dict(
        wait_stats(result, trace, lambda t: t.job.gpus)
    )
    stats["all"] = wait_stats(result, trace, lambda _t: "all")["all"]
    if stats["all"]["never_started"]:
        return stats, None, utilisation(result, len(CARDS)), promise_slips(result, trace)
    service: dict[str, float] = defaultdict(float)
    elapsed: dict[str, float] = defaultdict(float)
    for tj in trace:
        user, jid = tj.job.user, tj.job.id
        service[user] += tj.run_h
        elapsed[user] += (result.end[jid] - result.arrive[jid]) / HOUR
    scores = [service[u] / elapsed[u] for u in service]
    jain = sum(scores) ** 2 / (len(scores) * sum(x * x for x in scores))
    return stats, jain, utilisation(result, len(CARDS)), promise_slips(result, trace)


if __name__ == "__main__":
    for workload in (mixed, stream):
        print(workload.__name__, benchmark(list(workload())))
