"""Format planner snapshots, queue forecasts, and notification mail text."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ruqola.gpuq.daemon.jobs import command_text, format_cards, iso, join_gb
from ruqola.gpuq.daemon.nvsmi import Card
from ruqola.gpuq.daemon.stopper import UntrackedRow
from ruqola.gpuq.scheduler.book import CardBook
from ruqola.gpuq.scheduler.fairshare import HALF_LIFE_H
from ruqola.gpuq.scheduler.model import MAX_RUNTIME_H, Job, Plan, Running
from ruqola.gpuq.scheduler.planner import FIFO_H

LineEntry = tuple[Job, str, float | None, tuple[int, ...] | None]


def _empty_free() -> dict[int, float]:
    return {}


def _empty_usage() -> dict[str, float]:
    return {}


def _empty_untracked() -> list[UntrackedRow]:
    return []


def _empty_line() -> list[LineEntry]:
    return []


@dataclass
class View:
    """Snapshot of the latest observation and planning pass."""

    t: float
    cards: dict[int, Card] | None
    free: dict[int, float] = field(default_factory=_empty_free)
    usage: dict[str, float] = field(default_factory=_empty_usage)
    plan: Plan | None = None
    untracked: list[UntrackedRow] = field(default_factory=_empty_untracked)
    error: str = ""
    line: list[LineEntry] = field(default_factory=_empty_line)


def when(t: float) -> str:
    """Format epoch seconds as short weekday + HH:MM."""
    return datetime.fromtimestamp(t).strftime("%a %H:%M")


def line(
    view: View,
    held: Sequence[Running],
    jobs: Mapping[str, Job],
) -> list[LineEntry]:
    """Compute ordered display queue using committed starts, promises, and full-limit estimates."""
    if view.cards is None or view.plan is None:
        return []
    cap = {i: c.total_gb for i, c in view.cards.items()}
    book = CardBook(cap, held, view.t, view.free)
    out: list[LineEntry] = []
    for r in view.plan.reservations:
        j = jobs[r.job_id]
        book.add(j, r.cards, r.start_t)
        out.append((j, "promise" if j.gpus > 1 else "estimate", r.start_t, r.cards))
    for jid, reason in view.plan.waiting.items():
        j = jobs[jid]
        if j.join:
            continue
        if reason == "impossible":
            out.append((j, reason, None, None))
        elif r := book.reserve(j):
            out.append((j, "estimate", r.start_t, r.cards))
        else:
            out.append((j, "unknown", None, None))
    return out


def _join(
    view: View,
    job: Mapping[str, Any],
    jobs: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    devices: list[int] = list(job["devices"])
    ends = [
        max(
            (
                float(j["deadline"])
                for j in jobs.values()
                if j["state"] == "running" and j["owner"] == job["owner"] and c in j["cards"]
            ),
            default=0.0,
        )
        for c in devices
    ]
    return {
        "job": job["id"],
        "user": job["user"],
        "name": job.get("name"),
        "cards": devices,
        "need_gb": join_gb(job),
        "free_gb": min(view.free.get(c, 0.0) for c in devices),
        "until": min(ends) or None,
    }


def snapshot(
    view: View,
    jobs: Mapping[int, Mapping[str, Any]],
    host: str,
    orphans: Iterable[int],
) -> dict[str, Any]:
    """Build JSON-serializable status payload from the current View and jobs."""
    running = [
        {
            "job": j["id"],
            "user": j["user"],
            "name": j.get("name"),
            "cards": j["cards"],
            "started": j["started"],
            "deadline": j["deadline"],
            "mode": j["mode"],
            "joined": bool(j.get("devices")),
            "command": command_text(j)[:300],
        }
        for j in jobs.values()
        if j["state"] == "running"
    ]
    out: dict[str, Any] = {
        "host": host,
        "t": view.t,
        "driver": bool(view.cards),
        "running": running,
        "queue": [],
        "cards": [],
        "error": view.error,
    }
    if not view.cards or view.plan is None:
        return out
    for i, card in sorted(view.cards.items()):
        held = [j for j in jobs.values() if i in j.get("cards", ())]
        holders = [{"user": j["user"], "what": f"job {j['id']}"} for j in held]
        ends = [float(j["deadline"]) for j in held]
        others = [{"user": u, "what": "outside gpuq"} for u, c, *_ in view.untracked if c == i]
        claim = next(
            (
                {"job": int(r.job_id), "user": jobs[int(r.job_id)]["user"], "t": r.start_t}
                for r in view.plan.reservations
                if i in r.cards
            ),
            None,
        )
        out["cards"].append(
            {
                "index": i,
                "used_mb": card.used_mb,
                "total_mb": card.total_mb,
                "holders": holders + others,
                "held_for": claim,
                "free_by": "?" if others else max(ends, default=None),
            }
        )
    for j, kind, t, cards in view.line:
        job = jobs[int(j.id)]
        out["queue"].append(
            {
                "job": int(j.id),
                "user": j.user,
                "gpus": j.gpus,
                "mem_gb": job["mem_gb"],
                "name": job["name"],
                "submitted": j.submit_t,
                "kind": kind,
                "t": t,
                "cards": cards,
                "used": round(view.usage.get(j.user, 0.0), 1),
            }
        )
    out["joining"] = [
        _join(view, j, jobs) for j in jobs.values() if j["state"] == "queued" and j["devices"]
    ]
    out["waiting_for_client"] = [jid for jid in orphans if jobs[jid]["state"] == "queued"]
    out["untracked"] = [
        {"user": u, "card": c, "used_mb": mb, "since": s, "pids": p}
        for u, c, mb, s, p in view.untracked
    ]
    return out


def place(
    view: View,
    job: Mapping[str, Any],
    jobs: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize a newly queued job's placement and ETA for its submit client."""
    out: dict[str, Any] = {
        "need": job["gpus"],
        "free": 0,
        "kind": "unknown",
        "t": None,
        "cards": None,
        "ahead": None,
    }
    if view.cards and view.plan is not None:
        if job["devices"]:
            return {**out, "kind": "room", **_join(view, job, jobs)}
        taken = {c for j in jobs.values() for c in j.get("cards", [])}
        taken.update(c for r in view.plan.reservations for c in r.cards)
        out["free"] = len(view.free.keys() - taken)
        for n, (j, kind, t, cards) in enumerate(view.line):
            if j.id == str(job["id"]):
                out.update(kind=kind, t=t, cards=list(cards) if cards else None, ahead=n)
    return out


def why(
    view: View,
    jobs: Mapping[int, Mapping[str, Any]],
    jid: int,
    host: str,
) -> str:
    """Explain a job's running state or position in queue."""
    job = jobs.get(jid)
    if not job:
        return f"no running or queued job {jid} on {host} (or it already finished)."
    if job["state"] == "starting":
        return f"job {jid} is starting on GPU(s) {format_cards(job['cards'])}."
    if job["state"] == "running":
        end = (
            "It joined its own card and must end when that hold does"
            if job["devices"]
            else f"It may run for {MAX_RUNTIME_H:g} h, until"
        )
        return (
            f"job {jid} is running on GPU(s) {format_cards(job['cards'])} since "
            f"{when(float(job['started']))}. {end} {when(float(job['deadline']))}."
        )
    if view.error:
        return f"job {jid} is waiting. {view.error}. Dispatch is paused."
    if job["devices"]:
        info = _join(view, job, jobs)
        need = float(info["need_gb"])
        asked = f"-m {need:g}" if job["mem_gb"] == need else "minimum for joining"
        return (
            f"job {jid} is joining GPU {format_cards(job['devices'])} and does not wait in line. "
            f"It needs {need:g} GB free there ({asked}). {info['free_gb']:.1f} GB is free now. "
            "It is cancelled if the original hold ends first."
        )
    for n, (j, kind, t, cards) in enumerate(view.line, 1):
        if j.id != str(jid):
            continue
        if kind == "impossible":
            return f"job {jid} asks for {j.gpus} cards. This host cannot run it as requested."
        lines = [
            f"job {jid} is number {n} in line. {j.user} has used "
            f"{view.usage.get(j.user, 0.0):.1f} card-hours lately.",
            f"Least use goes first. Use halves weekly. After {FIFO_H} h, each user holding no "
            "cards gets priority for their oldest job, behind any existing multi-card promise.",
        ]
        for a, _, _, _ in view.line[: n - 1]:
            lines.append(
                f"  Ahead: {a.user} job {a.id}, {a.gpus} GPU, "
                f"{view.usage.get(a.user, 0.0):.1f} card-h"
            )
        for card in snapshot(view, jobs, host, ())["cards"]:
            h = card["held_for"]
            if h and h["job"] != jid and not card["holders"]:
                lines.append(
                    f"GPU {card['index']} is free but held for {h['user']}'s job {h['job']}."
                )
            elif card["free_by"] == "?":
                lines.append(f"GPU {card['index']} is occupied outside gpuq, with no known end time.")
            elif j.mem_gb and card["index"] in view.free and view.free[card["index"]] < j.mem_gb:
                lines.append(
                    f"GPU {card['index']} has {view.free[card['index']]:.1f} GB free. "
                    f"This job needs {j.mem_gb:g} GB."
                )
        if t is not None and cards is not None:
            label = "Promised" if kind == "promise" else "Estimated start"
            lines.append(
                f"{label} by {when(t)} on GPU(s) {format_cards(cards)} assuming full runtimes."
            )
        return "\n".join(lines)
    return f"job {jid} is waiting for its terminal to reconnect."


def share(view: View, user: str, everyone: bool) -> dict[str, Any]:
    """Return fair-share usage table and queue positions for user."""
    rows = (
        sorted(view.usage.items(), key=lambda x: x[1])
        if everyone
        else [(user, view.usage.get(user, 0.0))]
    )
    places = [
        {"job": int(j.id), "place": n, "kind": kind, "t": t}
        for n, (j, kind, t, _) in enumerate(view.line, 1)
        if j.user == user
    ]
    return {
        "usage": [{"user": u, "card_hours": round(v, 1)} for u, v in rows],
        "you": user,
        "places": places,
        "half_life_days": int(HALF_LIFE_H / 24),
    }


def started_mail(job: Mapping[str, Any], host: str) -> str:
    """Format delayed-start notification mail body."""
    limit = "may run until your hold on them ends" if job["devices"] else "may run until"
    return (
        f"On {host}, job {job['id']} started on GPU {format_cards(job['cards'])} "
        f"and {limit} {iso(float(job['deadline']))}."
    )


def deadline_mail(job: Mapping[str, Any], host: str) -> str:
    """Format one-hour-remaining deadline warning mail body."""
    limit = "it ends when your hold on them does" if job["devices"] else "it reaches its time limit"
    return (
        f"On {host}, {limit} at {iso(float(job['deadline']))} (GPUQ_DEADLINE). "
        "Save a checkpoint now."
    )


def end_mail(
    job: Mapping[str, Any],
    t: float,
    rc: int | None,
    reason: str,
    host: str,
) -> str:
    """Format job-completion notification mail body."""
    return (
        f"Job {job['id']} on {host} ended at {iso(t)} on GPU {format_cards(job['cards'])}, "
        f"{reason} (exit {rc})."
    )
