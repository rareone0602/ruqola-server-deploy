"""Load prior held-card intervals from SQLite and rotated ledgers for fair-share accounting."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import datetime
from typing import Any, cast

from ruqola.gpuq.daemon.store import Store
from ruqola.gpuq.scheduler.fairshare import decayed_usage, held_intervals
from ruqola.gpuq.scheduler.model import MAX_RUNTIME_H, Job, Running

RunInterval = tuple[Running, float]


def run_of(rec: Any) -> RunInterval | None:
    """Convert one completed ledger record into (Running, stop_epoch), or None."""
    if not isinstance(rec, dict):
        return None
    rec_map = cast(dict[str, Any], rec)
    if rec_map.get("event", "end") != "end":
        return None
    try:
        start = datetime.fromisoformat(str(rec_map["started_at"])).timestamp()
        stop = datetime.fromisoformat(str(rec_map["ended_at"])).timestamp()
        cards = tuple(int(c) for c in rec_map["gpus"])
        user = rec_map["user"]
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        return None
    if stop < start or not cards or not isinstance(user, str) or not user:
        return None
    job = Job(str(rec_map.get("id")), user, len(cards), 0.0, MAX_RUNTIME_H, start)
    return Running(job, cards, start), stop


def history(store: Store) -> Iterator[RunInterval]:
    """Yield historical completed runs from rotated JSONL files and SQLite records."""
    candidates = sorted(
        set(store.root.glob("usage*.jsonl")) | set(store.public_dir.glob("usage*.jsonl"))
    )
    for path in candidates:
        if path == store.ledger:
            continue
        with path.open("rb") as f:
            for line in f:
                try:
                    run = run_of(json.loads(line))
                except (ValueError, RecursionError):
                    continue
                if run:
                    yield run
    for (record,) in store.db.execute("SELECT record FROM jobs WHERE record IS NOT NULL"):
        if run := run_of(json.loads(record)):
            yield run


def usage(
    runs: Iterable[RunInterval],
    running_now: Iterable[Running],
    now: float,
) -> dict[str, float]:
    """Compute decayed card-hours per user across completed and currently running jobs."""
    items: list[tuple[Running, float | None]] = [(r, stop) for r, stop in runs]
    items.extend((r, None) for r in running_now)
    spans = held_intervals(items, now)
    return decayed_usage(spans, now)
