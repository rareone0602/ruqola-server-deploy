"""Validate submitted job requests and convert between daemon dicts and scheduler models."""

from __future__ import annotations

import math
import os
import signal
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any, cast

from ruqola.gpuq.scheduler.model import HOUR, MAX_RUNTIME_H, Job, Running

COMMAND_LOG_MAX_CHARS = 300
MODES = ("attached", "detached", "shell")
JOIN_MIN_FREE_GB = 2.0
_PY_NOARG_FLAGS = frozenset({"-u", "-B", "-E", "-I", "-O", "-OO", "-P", "-S", "-s", "-v", "-q"})
_LAUNCHERS = frozenset({"torchrun", "accelerate", "deepspeed", "uv"})
_ENV_VALUE_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})


def format_cards(cards: Iterable[int]) -> str:
    """Format GPU index list as comma-separated string."""
    return ",".join(map(str, cards))


def _parse_numeric_fields(
    msg: Mapping[str, Any],
) -> tuple[int, float | None, float | None, float | None, list[int] | None]:
    try:
        raw_gpus = msg.get("gpus")
        raw_mem = msg.get("mem_gb")
        raw_time = msg.get("time_h")
        raw_max_share = msg.get("max_share")
        raw_dev = msg.get("devices")

        gpus = 1 if raw_gpus is None else int(raw_gpus)
        mem = None if raw_mem is None else float(raw_mem)
        time_h = None if raw_time is None else float(raw_time)
        max_share = None if raw_max_share is None else float(raw_max_share)
        dev_items: list[Any] = []
        if raw_dev is not None:
            if not isinstance(raw_dev, list):
                raise ValueError
            dev_items = cast(list[Any], raw_dev)
        if (
            type(raw_gpus) in (bool, float)
            or isinstance(raw_mem, bool)
            or isinstance(raw_time, bool)
            or isinstance(raw_max_share, bool)
            or len(dev_items) > 64
            or any(type(c) not in (int, str) for c in dev_items)
            or not math.isfinite(mem or 0.0)
            or not math.isfinite(time_h or 0.0)
            or not math.isfinite(max_share or 0.0)
        ):
            raise ValueError
        devices = sorted({int(d) for d in dev_items}) or None
    except (TypeError, ValueError, OverflowError):
        raise ValueError("-g, -m, -t and --devices must be numbers") from None
    return gpus, mem, time_h, max_share, devices


def request(msg: Mapping[str, Any], fd_count: int) -> dict[str, Any]:
    """Validate submitted fields before allocating a job ID or retaining FDs."""
    mode = msg.get("mode", "attached")
    argv, env, cwd = msg.get("argv"), msg.get("env"), msg.get("cwd")
    if type(msg.get("notify", False)) is not bool:
        raise ValueError("invalid notify flag")
    if mode not in MODES:
        raise ValueError("unknown mode")
    if not isinstance(argv, list) or not argv:
        raise ValueError("no command given. Use:  gpuq submit [opts] -- COMMAND ARGS...")
    argv_items = cast(list[Any], argv)
    if not all(isinstance(a, str) for a in argv_items):
        raise ValueError("no command given. Use:  gpuq submit [opts] -- COMMAND ARGS...")
    argv_list: list[str] = [str(a) for a in argv_items]
    if not isinstance(env, dict) or not isinstance(cwd, str):
        raise ValueError("the request has no environment or folder")
    env_raw = cast(dict[Any, Any], env)
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in env_raw.items()):
        raise ValueError("the request has no environment or folder")
    env_map: dict[str, str] = {str(k): str(v) for k, v in env_raw.items()}
    gpus, mem, time_h, max_share, devices = _parse_numeric_fields(msg)
    if devices:
        if msg.get("gpus") is not None and gpus != len(devices):
            raise ValueError(
                f"--devices {format_cards(devices)} is {len(devices)} card(s), but -g says {gpus}."
            )
        gpus = len(devices)
    if not 1 <= gpus <= 65535:
        raise ValueError("-g/--gpus must be between 1 and 65535.")
    if mem is not None and mem <= 0:
        raise ValueError("-m/--memory must be more than 0 GB.")
    if max_share is not None and max_share <= 0:
        raise ValueError("--max-share must be more than 0 card-hours.")
    if any("\0" in x for x in [cwd, *argv_list, *env_map, *env_map.values()]) or any(
        "=" in k for k in env_map
    ):
        raise ValueError("invalid command or environment")
    if mode != "detached" and fd_count != 3:
        raise ValueError("an attached job needs the terminal (stdin, stdout, stderr)")
    name = msg.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError("invalid job name")
    return {
        "argv": argv_list,
        "env": env_map,
        "cwd": cwd,
        "mode": mode,
        "name": name[:200] if name else name,
        "gpus": gpus,
        "mem_gb": mem,
        "time_h": time_h,
        "max_share": max_share,
        "devices": devices,
        "notify": bool(msg.get("notify", False)),
    }


def iso(t: float) -> str:
    """Format epoch seconds as local ISO-8601 timestamp with second resolution."""
    return datetime.fromtimestamp(t).isoformat(timespec="seconds")


def _safe_token(tok: str) -> str | None:
    if (
        not tok
        or tok.startswith("-")
        or "=" in tok
        or "://" in tok
        or any(c.isspace() for c in tok)
    ):
        return None
    base = os.path.basename(tok.rstrip("/"))
    if not base or base.startswith("-") or "=" in base:
        return None
    return base[:120]


def _skip_env_prefix(argv: list[str]) -> int:
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if os.path.basename(tok.rstrip("/")) == "env":
            idx += 1
            while idx < len(argv):
                if argv[idx] in _ENV_VALUE_FLAGS:
                    idx += 2
                elif argv[idx].startswith("-"):
                    idx += 1
                else:
                    break
            continue
        if "=" in tok:
            idx += 1
            continue
        break
    return idx


def _public_target(exe: str, rest: list[str]) -> str | None:
    if exe.startswith("python"):
        pos = 0
        while pos < len(rest) and rest[pos] in _PY_NOARG_FLAGS:
            pos += 1
        if pos < len(rest) and rest[pos] == "-m" and pos + 1 < len(rest):
            mod = _safe_token(rest[pos + 1])
            return f"-m {mod}" if mod else None
        return _safe_token(rest[pos]) if pos < len(rest) else None
    if exe in _LAUNCHERS:
        for tok in rest:
            if tok.endswith((".py", ".sh")) and (script := _safe_token(tok)):
                return script
        return None
    return _safe_token(rest[0]) if rest else None


def command_text(job: Mapping[str, Any]) -> str:
    """Return a sanitized public command summary without CLI flags or inline secrets."""
    argv = [str(a) for a in job.get("argv") or ()]
    idx = _skip_env_prefix(argv)
    fallback = str(job.get("name") or "command")[:COMMAND_LOG_MAX_CHARS]
    if idx >= len(argv):
        return fallback
    exe = _safe_token(argv[idx])
    if not exe:
        return fallback
    target = _public_target(exe, argv[idx + 1 :])
    summary = f"{exe} {target}" if target else exe
    return summary[:COMMAND_LOG_MAX_CHARS]


def join_gb(job: Mapping[str, Any]) -> float:
    """Return VRAM required free when joining an existing card."""
    return max(JOIN_MIN_FREE_GB, float(job.get("mem_gb") or 0.0))


def as_job(job: Mapping[str, Any], limit_h: float = MAX_RUNTIME_H) -> Job:
    """Convert a daemon job dict to a pure scheduler Job."""
    join = tuple(int(c) for c in (job.get("devices") or ()))
    mem: float | None = join_gb(job) if join else job.get("mem_gb")
    return Job(str(job["id"]), str(job["user"]), int(job["gpus"]), mem, limit_h, float(job["submitted"]), join)


def as_running(job: Mapping[str, Any]) -> Running:
    """Convert an active daemon job dict to a pure scheduler Running entry."""
    limit_h = (float(job["deadline"]) - float(job["started"])) / HOUR
    cards = tuple(int(c) for c in job["cards"])
    return Running(as_job(job, limit_h), cards, float(job["started"]))


def job_env(job: Mapping[str, Any]) -> dict[str, str]:
    """Build the child process environment with CUDA_VISIBLE_DEVICES and GPUQ_* metadata."""
    base: dict[str, str] = {str(k): str(v) for k, v in job["env"].items()}
    base.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, range(len(job["cards"])))),
        GPUQ_GPUS=",".join(map(str, job["cards"])),
        GPUQ_JOB_ID=str(job["id"]),
        GPUQ_DEADLINE=str(int(job["deadline"])),
    )
    return base


def exit_of(report: Mapping[str, Any]) -> tuple[int | None, str]:
    """Derive (exit_code, end_reason) from a systemd exit hook receipt."""
    code, status, result = report.get("code"), report.get("status"), report.get("result")
    rc: int | None = None
    if code == "exited":
        try:
            rc = int(str(status))
        except (TypeError, ValueError):
            rc = None
    elif code in ("killed", "dumped"):
        sig = getattr(signal, f"SIG{status}", None)
        rc = 128 + int(sig) if sig is not None else None
    if result == "timeout":
        reason = "timed_out"
    elif rc == 0:
        reason = "completed"
    elif code == "killed":
        reason = "killed"
    else:
        reason = "failed"
    return rc, reason


def _common(job: Mapping[str, Any], host: str) -> dict[str, Any]:
    return {
        "v": 2,
        "id": job["id"],
        "user": job["user"],
        "host": host,
        "command": command_text(job)[:COMMAND_LOG_MAX_CHARS],
        "name": job.get("name"),
        "gpus_requested": job["gpus"],
        "devices": job.get("devices"),
        "memory_gb": job.get("mem_gb"),
        "max_time_hours": MAX_RUNTIME_H,
        "priority": "normal",
        "submitted_at": iso(float(job["submitted"])),
    }


def end_record(
    job: Mapping[str, Any],
    ended: float,
    exit_code: int | None,
    reason: str,
    host: str,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Create a v2 ledger record for a finished job."""
    started = float(job["started"])
    clamped_end = max(started, ended)
    elapsed_h = (clamped_end - started) / HOUR
    rec = _common(job, host)
    rec.update(
        {
            "event": "end",
            "gpus": list(job["cards"]),
            "over_quota_at_submit": False,
            "started_at": iso(started),
            "ended_at": iso(clamped_end),
            "queue_wait_sec": max(0, int(started - float(job["submitted"]))),
            "max_time_hours": round((float(job["deadline"]) - started) / HOUR, 4),
            "elapsed_hours": round(elapsed_h, 4),
            "gpu_hours": round(elapsed_h * len(job["cards"]), 4),
            "exit_code": exit_code,
            "end_reason": reason,
        }
    )
    if synthetic:
        rec["synthetic"] = True
    return rec


def cancelled_record(
    job: Mapping[str, Any],
    reason: str,
    now: float,
    host: str,
) -> dict[str, Any]:
    """Create a v2 ledger record for a job cancelled before starting."""
    rec = _common(job, host)
    rec.update(
        {
            "event": "cancelled",
            "at": iso(now),
            "wait_sec": max(0, int(now - float(job["submitted"]))),
            "reason": reason,
        }
    )
    return rec
