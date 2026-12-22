"""Reconcile transient systemd job units, exit receipts, helpers, deadlines, and orphans."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from ruqola.gpuq.daemon import explain
from ruqola.gpuq.daemon.jobs import exit_of, format_cards
from ruqola.gpuq.daemon.runner import STOP_GRACE_S, matches
from ruqola.gpuq.daemon.store import Store


class ReconcileContext(Protocol):
    """State surface owned by Daemon and mutated during reconciliation and reaping."""

    store: Store
    runner: Any
    mailer: Any
    host: str
    log: Callable[[str], object]
    jobs: dict[int, dict[str, Any]]
    helpers: dict[int, Any]
    orphans: dict[int, float]
    missing: dict[int, float]
    want_pass: bool

    def owned(self, job: dict[str, Any], uid: int) -> bool: ...
    def tell(self, jid: int, msg: dict[str, Any]) -> None: ...
    def control(self, job: dict[str, Any], sig: int | None = None, reason: str = "killed") -> bool: ...
    def start_failed(self, job: dict[str, Any], message: str) -> None: ...
    def finish(
        self,
        job: dict[str, Any],
        t: float,
        rc: int | None,
        reason: str,
        synthetic: bool = False,
    ) -> None: ...
    def cancel(
        self,
        job: dict[str, Any],
        reason: str,
        now: float,
        exit_code: int | None = None,
        message: str | None = None,
    ) -> None: ...


def process_receipt(ctx: ReconcileContext, job: dict[str, Any], rep: dict[str, Any], now: float) -> bool:
    """Validate and apply an exit hook receipt for a running or starting job."""
    if job.get("invocation") and rep.get("invocation") != job["invocation"]:
        ctx.log(f"ignoring mismatched exit for job {job['id']}")
        return False
    rc, reason = exit_of(rep)
    if rc != 0:
        reason = str(job.get("stop_reason", reason))
    end_t = float(rep.get("t") or now)
    started = float(job["started"])
    ctx.finish(job, max(started, min(end_t, now)), rc, reason)
    return True


def reconcile_units(ctx: ReconcileContext, now: float, pass_s: float) -> bool:
    """Reconcile daemon job records against live systemd transient unit inventory."""
    units = ctx.runner.units()
    if units is None or units.keys() - ctx.jobs.keys():
        return False
    ready = True
    for jid, job in list(ctx.jobs.items()):
        unit = units.get(jid)
        if job["state"] == "queued":
            if unit:
                return False
            continue
        if unit is None:
            if rep := ctx.store.read_exit(jid):
                if not process_receipt(ctx, job, rep, now):
                    return False
                continue
            first_missing = ctx.missing.setdefault(jid, now)
            if now < first_missing:
                ctx.missing[jid] = now
                first_missing = now
            expired = now - first_missing >= pass_s
            if job["state"] == "running":
                if expired:
                    lost_t = max(float(job["started"]), min(now, float(job["deadline"])))
                    ctx.finish(job, lost_t, None, "lost", synthetic=True)
                ready = False
                continue
            if expired:
                ctx.cancel(job, "unconfirmed launch", now)
                continue
        else:
            ctx.missing.pop(jid, None)
            if not matches(job, unit):
                return False
        if job["boot"] != ctx.runner.boot or not ctx.owned(job, int(job["uid"])):
            return False
        if job["state"] == "starting":
            _advance_starting(ctx, jid, job, unit, now)
    return ready


def _advance_starting(
    ctx: ReconcileContext,
    jid: int,
    job: dict[str, Any],
    unit: dict[str, str] | None,
    now: float,
) -> None:
    if unit is None or unit["ActiveState"] != "active":
        if unit and "invocation" not in job:
            job["invocation"] = unit["InvocationID"]
            ctx.store.save(job)
        ctx.want_pass = True
        return
    job.update(state="running", invocation=unit["InvocationID"])
    ctx.store.save(job)
    ctx.tell(
        jid,
        {
            "event": "started",
            "cards": job["cards"],
            "deadline": job["deadline"],
            "joined": bool(job.get("devices")),
        },
    )
    ctx.log(f"start {jid} {job['user']} GPU {format_cards(job['cards'])}")
    if now - float(job["submitted"]) >= 600:
        ctx.mailer.send(
            job["user"],
            f"[gpuq] job {jid} started on GPU(s) {format_cards(job['cards'])}",
            explain.started_mail(job, ctx.host),
        )


def reap_jobs(ctx: ReconcileContext, now: float, warn_before_s: float) -> None:
    """Process finished receipts, exited helpers, deadline warnings/stops, and timed-out orphans."""
    for jid, job in list(ctx.jobs.items()):
        if job["state"] != "queued":
            if rep := ctx.store.read_exit(jid):
                process_receipt(ctx, job, rep, now)
                continue
            if _reap_helper(ctx, jid, job):
                continue
            if not job.get("warned") and now >= float(job["deadline"]) - warn_before_s:
                job["warned"] = True
                ctx.store.save(job)
                if ctx.owned(job, int(job["uid"])):
                    ctx.mailer.send(
                        job["user"],
                        f"[gpuq] job {jid}: 1 hour left",
                        explain.deadline_mail(job, ctx.host),
                    )
            if now >= float(job["deadline"]) + STOP_GRACE_S + 60 and not job.get("stop_reason"):
                ctx.control(job, reason="timed_out")
        if jid in ctx.orphans and now >= ctx.orphans[jid]:
            if job["state"] == "queued":
                ctx.cancel(job, "lost", now)
            elif not job.get("stop_reason") and ctx.control(job):
                ctx.orphans.pop(jid)


def _reap_helper(ctx: ReconcileContext, jid: int, job: dict[str, Any]) -> bool:
    helper = ctx.helpers.get(jid)
    if not helper or (code := helper.poll()) is None:
        return False
    if code and job["state"] == "starting":
        units = ctx.runner.units()
        if units is None:
            return True
        if jid not in units and not ctx.store.read_exit(jid):
            ctx.start_failed(job, f"systemd-run exited {code}")
            return True
    del ctx.helpers[jid]
    if job["mode"] == "shell":
        ctx.control(job)
    return False
