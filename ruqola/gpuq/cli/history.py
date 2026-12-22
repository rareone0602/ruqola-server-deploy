"""CLI handler for gpuq history reading the public JSONL usage ledger."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

from ruqola.gpuq.cli.common import PUBLIC_DIR, printable


def records(state_dir: str | Path = PUBLIC_DIR) -> Iterator[dict[str, Any]]:
    """Yield parsed ledger records across rotated and active usage JSONL files."""
    directory = Path(state_dir)
    for path in [*sorted(directory.glob("usage-*.jsonl")), directory / "usage.jsonl"]:
        yield from _read_ledger_file(path)


def cmd_history(args: argparse.Namespace) -> int:
    """Display recent completed jobs (and optional queue events) from the ledger."""
    me = os.environ.get("USER") or getpass.getuser()
    show_all = bool(args.all)
    user_arg: str | None = args.user
    who = None if show_all else (user_arg or me)
    recs = [rec for rec in records() if who is None or rec.get("user") == who]
    recs.sort(key=lambda rec: str(rec.get("ended_at") or rec.get("at") or ""))
    if not bool(args.events):
        recs = [rec for rec in recs if rec.get("event") == "end"]
    limit = int(args.limit)
    if limit > 0:
        recs = recs[-limit:]
    if bool(args.json):
        for rec in recs:
            print(json.dumps(rec, separators=(",", ":")))
        return 0
    if not recs:
        suffix = f" for {who}" if who else ""
        print(f"no ledger records{suffix} yet.")
        return 0
    _print_table(recs, who, show_all)
    return 0


def _read_ledger_file(path: Path) -> Iterator[dict[str, Any]]:
    try:
        handle = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with handle:
        for line in handle:
            rec = _parse_ledger_line(line)
            if rec is not None:
                yield rec


def _parse_ledger_line(raw: str) -> dict[str, Any] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        parsed: Any = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    rec = cast(dict[str, Any], parsed)
    rec.setdefault("event", "end")
    return rec


def _float(value: object, default: float = 0.0) -> float:
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _secs(sec: object) -> str:
    if not isinstance(sec, (int, float, str)) or isinstance(sec, bool):
        return "-"
    try:
        whole = int(sec)
    except ValueError:
        return "-"
    if whole < 60:
        return f"{whole}s"
    if whole < 3600:
        return f"{whole // 60}m{whole % 60:02d}s"
    return f"{whole // 3600}h{(whole % 3600) // 60:02d}m"


def _hours(hours: object) -> str:
    if not isinstance(hours, (int, float, str)) or isinstance(hours, bool):
        return "-"
    try:
        return str(timedelta(seconds=int(float(hours) * 3600)))
    except (ValueError, OverflowError):
        return "-"


def _when(iso_text: object) -> str:
    if not isinstance(iso_text, str):
        return "-"
    try:
        return datetime.fromisoformat(iso_text).strftime("%m-%d %H:%M")
    except ValueError:
        return "-"


def _trunc(text: str | None, width: int) -> str:
    clean = text or ""
    return clean if len(clean) <= width else clean[: width - 1] + "…"


def _format_row(rec: Mapping[str, Any], show_all: bool) -> str:
    name = str(rec.get("name") or "")
    command = str(rec.get("command") or "")
    label = f"{name}: {command}" if name else (command or "-")
    user_col = f"{str(rec.get('user') or '?'):<10} " if show_all else ""
    job_id = str(rec.get("id") or "-")
    if rec.get("event") != "end":
        want = rec.get("gpus_requested")
        gpu_col = "?" if want is None else str(want)
        event_text = f"{rec['event']} ({rec.get('reason', '?')})"
        return (
            f"{job_id:<11} {user_col}{_when(rec.get('at')):<12} "
            f"{_secs(rec.get('wait_sec')):>7} {'-':>9} {gpu_col:<5} "
            f"{'-':>7} {'-':>4} {event_text:<10} {_trunc(label, 48)}"
        )
    raw_gpus = rec.get("gpus")
    if isinstance(raw_gpus, list):
        gpus = ",".join(str(g) for g in cast(Sequence[Any], raw_gpus)) or "-"
    else:
        gpus = "-"
    code = rec.get("exit_code")
    code_col = "-" if code is None else str(code)
    result = str(rec.get("end_reason") or "-") + ("*" if rec.get("synthetic") else "")
    return (
        f"{job_id:<11} {user_col}{_when(rec.get('ended_at')):<12} "
        f"{_secs(rec.get('queue_wait_sec')):>7} {_hours(rec.get('elapsed_hours')):>9} "
        f"{gpus:<5} {_float(rec.get('gpu_hours')):>7.2f} {code_col:>4} "
        f"{result:<10} {_trunc(label, 48)}"
    )


def _print_table(recs: Sequence[Mapping[str, Any]], who: str | None, show_all: bool) -> None:
    host = os.uname().nodename
    subject = "all users" if who is None else who
    print(f"Job history on {host} — {subject}, oldest first (see `gpuq history -h` for filters):")
    user_hdr = f"{'USER':<10} " if show_all else ""
    print(
        f"{'JOB':<11} {user_hdr}"
        f"{'ENDED':<12} {'WAIT':>7} {'RUNTIME':>9} {'GPUS':<5} "
        f"{'GPU-H':>7} {'EXIT':>4} {'RESULT':<10} NAME/COMMAND"
    )
    # Sanitize every rendered row because ledger fields originate from untrusted user metadata.
    for rec in recs:
        print(printable(_format_row(rec, show_all)))
    if any(rec.get("synthetic") for rec in recs):
        print(
            "(*synthetic record: the job ended without normal accounting; "
            "charged up to when it was found gone)"
        )
