"""CLI handlers for gpuq status, gpuq why, and gpuq share."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, cast

from ruqola.gpuq.cli.common import ask, printable


def when(t: float | int | str | None, now: float | None = None) -> str:
    """Format an epoch timestamp as a short local time, 'now', or '?'."""
    if t is None:
        return "now"
    if isinstance(t, str):
        return t
    ts = float(t)
    if now is not None and ts <= now:
        return "now"
    dt = datetime.fromtimestamp(ts)
    if now is not None and ts - now > 6 * 86400:
        return dt.strftime("%m-%d %H:%M")
    return dt.strftime("%a %H:%M")


def cmd_status(args: argparse.Namespace) -> int:
    """Show GPU cards, running jobs, queue order, and untracked GPU use."""
    snapshot = ask({"op": "status"})
    if bool(args.json):
        print(json.dumps(snapshot, indent=2))
        return 0
    now = float(snapshot.get("t") or time.time())
    print(f"=== GPU queue on {snapshot['host']} ===")
    _print_cards(snapshot, now)
    _print_running(cast(list[dict[str, Any]], snapshot["running"]), now)
    _print_queue(snapshot, now)
    joining = cast(list[dict[str, Any]], snapshot.get("joining") or [])
    if joining:
        _print_joining(joining, now)
    if snapshot.get("untracked"):
        _print_untracked(snapshot)
    return 0


def cmd_why(args: argparse.Namespace) -> int:
    """Explain why a queued or running job holds its current state or place."""
    reply = ask({"op": "why", "job": int(args.job_id)})
    print(str(reply["text"]))
    return 0


def cmd_share(args: argparse.Namespace) -> int:
    """Show recent discounted GPU usage and queue positions."""
    user_arg: str | None = args.user
    show_all = bool(args.all)
    reply = ask({"op": "share", "user": user_arg, "all": show_all})
    if bool(args.json):
        print(json.dumps(reply, indent=2))
        return 0
    print(
        "Recent use, in card-hours held (fading by half every "
        f"{reply['half_life_days']} days). Least use first. "
        "If you hold no cards, your oldest job gets priority after 8 h."
    )
    usage_rows = cast(list[dict[str, Any]], reply["usage"])
    you = str(reply["you"])
    for row in usage_rows:
        mark = "  <- you" if row["user"] == you and show_all else ""
        print(f"  {row['user']:<12} {float(row['card_hours']):>8.1f}{mark}")
    places = cast(list[dict[str, Any]], reply["places"])
    for place in places:
        print(f"{you}'s job {place['job']} is number {place['place']} in line.")
    return 0


def _run_for(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 3600}:{whole % 3600 // 60:02d}"


def _trunc(text: str | None, width: int) -> str:
    safe = printable(text or "")
    return safe if len(safe) <= width else safe[: width - 1] + "…"


def _print_cards(snapshot: Mapping[str, Any], now: float) -> None:
    if not snapshot.get("driver"):
        err = snapshot.get("error") or "nvidia-smi is unavailable"
        print(f"\n{err}. Dispatch is paused.")
        return
    print(f"\n{'GPU':<4} {'holder':<16} {'free by':<12} {'memory':<11} next")
    cards = cast(list[dict[str, Any]], snapshot["cards"])
    for card in cards:
        holder_rows = cast(list[dict[str, Any]], card["holders"])
        holders = sorted({str(h["user"]) for h in holder_rows})
        nxt = ""
        held_for = cast(dict[str, Any] | None, card["held_for"])
        if held_for:
            verb = "promised to" if holder_rows else "held for"
            nxt = f"{verb} {held_for['user']} {held_for['job']}"
        mem = f"{float(card['used_mb']) / 1024:.0f}/{float(card['total_mb']) / 1024:.0f} GB"
        free_by = cast(float | int | str | None, card["free_by"])
        print(
            f"{card['index']:<4} {', '.join(holders) or '-':<16} "
            f"{when(free_by, now):<12} {mem:<11} {nxt}"
        )


def _print_running(running: Sequence[Mapping[str, Any]], now: float) -> None:
    print(f"\nrunning ({len(running)})")
    for row in running:
        label = f"{row['name']}: " if row.get("name") else ""
        card_list = cast(Sequence[int], row["cards"])
        cards_str = ",".join(str(c) for c in card_list)
        deadline = cast(float | int | str | None, row["deadline"])
        print(
            f"  {row['job']:<11} {row['user']:<10} GPU {cards_str:<6} "
            f"ran {_run_for(now - float(row['started'])):>6}  until {when(deadline, now):<10} "
            f"{_trunc(label + str(row['command']), 50)}"
        )


def _queue_eta(entry: Mapping[str, Any], now: float) -> str:
    kind = entry["kind"]
    ts = cast(float | int | str | None, entry["t"])
    if kind == "promise":
        cards = cast(Sequence[int], entry["cards"])
        return f"promised: by {when(ts, now)} on GPU {','.join(str(c) for c in cards)}"
    if kind == "estimate" and ts:
        return f"estimate: ~{when(ts, now)}"
    if kind == "impossible":
        return "cannot run on this host as asked"
    return "waiting"


def _print_queue(snapshot: Mapping[str, Any], now: float) -> None:
    queue = cast(list[dict[str, Any]], snapshot["queue"])
    print(f"\nqueue, in the order cards go out ({len(queue)})")
    for pos, entry in enumerate(queue, 1):
        what = _queue_eta(entry, now)
        label = f"  {printable(entry['name'])}" if entry.get("name") else ""
        print(
            f"  {pos}. {entry['user']:<10} {entry['job']:<11} {entry['gpus']} GPU  {what:<34} "
            f"used lately: {float(entry['used']):.1f} card-h{label}"
        )
    waiting_for_client = cast(list[int], snapshot.get("waiting_for_client") or [])
    for jid in waiting_for_client:
        print(f"     {jid}: waiting for its `gpuq submit` to reconnect after a gpuqd restart")
    if queue:
        print("  Reserved cards wait for a 2+ GPU job. Other times are estimates.")
        print("  `gpuq why JOB` explains a place in line.")


def _print_joining(joining: Sequence[Mapping[str, Any]], now: float) -> None:
    print(
        "\njoining their own card, not in line: each starts once its card has room "
        f"({len(joining)})"
    )
    for row in joining:
        label = f"  {printable(row['name'])}" if row.get("name") else ""
        raw_until = cast(float | int | str | None, row.get("until"))
        until = f"  must end by {when(raw_until, now)}" if raw_until else ""
        card_list = cast(Sequence[int], row["cards"])
        cards_str = ",".join(str(c) for c in card_list)
        print(
            f"  {row['user']:<10} {row['job']:<11} GPU {cards_str:<6} "
            f"needs {float(row['need_gb']):g} GB, {float(row['free_gb']):.0f} GB free{until}{label}"
        )


def _print_untracked(snapshot: Mapping[str, Any]) -> None:
    policy = (
        "Stopping is enabled for enrolled logins."
        if snapshot.get("enforcing", True)
        else "Report only."
    )
    print(f"\nGPU use outside gpuq: not allowed. {policy}")
    untracked = cast(list[dict[str, Any]], snapshot["untracked"])
    for row in untracked:
        pids = ",".join(str(pid) for pid in cast(Sequence[int], row["pids"]))
        print(
            f"  {row['user']:<10} GPU {row['card']}  "
            f"{float(row['used_mb']) / 1024:.1f} GB  pids {pids}"
        )
