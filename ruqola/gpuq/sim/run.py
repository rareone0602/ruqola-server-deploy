"""Replay a trace under first-fit and fair-share policies and print comparison tables."""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Iterator, Mapping, Sequence

from ruqola.gpuq.scheduler.model import HOUR, MAX_RUNTIME_H
from ruqola.gpuq.sim.engine import Result, TraceJob, simulate
from ruqola.gpuq.sim.policies import FairPolicy, GreedyPolicy
from ruqola.gpuq.sim.report import promise_slips, utilisation, wait_stats
from ruqola.gpuq.sim.trace import load_trace

CARDS: dict[int, float] = {i: 143771 / 1024 for i in range(4)}

WAIT_HEAD = (
    "| rules | group | n | mean h | p50 | p90 | p99 | max | >1h | >6h | >24h | never |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def _f(x: int | float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def _wait_rows(
    name: str,
    stats: Mapping[str, Mapping[str, int | float | None]],
) -> Iterator[str]:
    for g, s in sorted(stats.items(), key=lambda kv: str(kv[0])):
        yield (
            f"| {name} | {g} | {s['n']} | {_f(s['mean'])} | {_f(s['p50'])} | {_f(s['p90'])} | "
            f"{_f(s['p99'])} | {_f(s['max'])} | {s['over_1h']} | {s['over_6h']} | "
            f"{s['over_24h']} | {s['never_started']} |"
        )


def real_result(trace: Sequence[TraceJob]) -> Result:
    """Shape historical trace timestamps as a simulator Result."""
    return Result(
        start={t.job.id: t.real_start_t for t in trace if t.real_start_t is not None},
        arrive={t.job.id: t.job.submit_t for t in trace},
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for replaying a CSV trace."""
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--vram", choices=("trust", "declared"), default="trust")
    ap.add_argument("--from", dest="since", help="YYYY-MM-DD: count waits from this date")
    args = ap.parse_args(argv)
    declared = load_trace(args.trace, max_limit_h=MAX_RUNTIME_H)
    no_t = load_trace(args.trace, fixed_limit_h=MAX_RUNTIME_H)
    since = (
        dt.datetime.fromisoformat(args.since).timestamp()
        if args.since
        else declared[0].job.submit_t + 7 * 24 * HOUR
    )

    def size_key(t: TraceJob) -> str:
        return f"{t.job.gpus} GPU"

    def user_key(t: TraceJob) -> str:
        return t.job.user

    chained = sum(t.after is not None for t in declared)
    print(
        f"{len(declared)} jobs ({chained} chained to a predecessor); vram={args.vram}; "
        f"waits counted from {dt.datetime.fromtimestamp(since):%Y-%m-%d %H:%M}.\n"
    )

    runs = {
        "REAL (ledger)": (real_result(declared), declared),
        "first fit": (simulate(no_t, GreedyPolicy(args.vram), CARDS), no_t),
        "fair-share": (simulate(no_t, FairPolicy(args.vram), CARDS), no_t),
    }

    print("### Wait by job size (hours)\n" + WAIT_HEAD)
    for name, (res, trace) in runs.items():
        print("\n".join(_wait_rows(name, wait_stats(res, trace, size_key, since))))

    print("\n### Wait when the user held no card at submit (hours)\n" + WAIT_HEAD)
    for name, (res, trace) in runs.items():
        if name.startswith("REAL"):
            continue
        fresh = [t for t in trace if res.held_at_arrival.get(t.job.id) == 0]
        print("\n".join(_wait_rows(name, wait_stats(res, fresh, size_key, since))))

    users = sorted({t.job.user for t in declared})
    print("\n### Mean wait per user (hours)\n| rules | " + " | ".join(users) + " |")
    print("|---|" + "---|" * len(users))
    for name, (res, trace) in runs.items():
        per = wait_stats(res, trace, user_key, since)
        print(f"| {name} | " + " | ".join(_f(per.get(u, {}).get("mean")) for u in users) + " |")

    print(
        "\n### Cards\n| rules | utilisation | idle card-h while queue non-empty | "
        "promises | late | worst slip h |"
    )
    print("|---|---|---|---|---|---|")
    for name, (res, trace) in runs.items():
        if name.startswith("REAL"):
            continue
        ps = promise_slips(res, trace)
        util = utilisation(res, len(CARDS))
        util_str = "-" if util is None else f"{util:.3f}"
        print(
            f"| {name} | {util_str} | {res.idle_while_waiting_h:.1f} | "
            f"{ps['promised']} | {ps['late']} | {_f(ps['worst_h'])} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
