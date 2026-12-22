"""Single-writer GPU queue daemon coordinating RPCs, planning, and job lifecycle."""

from __future__ import annotations

import os
import secrets
import signal
import socket
import subprocess
from collections.abc import Callable
from contextlib import closing
from typing import Any, cast

from ruqola.gpuq.daemon import explain
from ruqola.gpuq.daemon.devices import device_minors
from ruqola.gpuq.daemon.history import RunInterval, history, run_of, usage
from ruqola.gpuq.daemon.holders import username
from ruqola.gpuq.daemon.jobs import (
    as_running,
    cancelled_record,
    end_record,
    format_cards,
    request,
)
from ruqola.gpuq.daemon.launch import identity
from ruqola.gpuq.daemon.observe import observe_host, waiting_jobs
from ruqola.gpuq.daemon.procinfo import read_limits, read_proc, read_umask
from ruqola.gpuq.daemon.reconcile import reap_jobs, reconcile_units
from ruqola.gpuq.daemon.runner import STOP_GRACE_S, StartError, SystemdRunner, matches
from ruqola.gpuq.daemon.server import serve
from ruqola.gpuq.daemon.sessions import attach_client, close_fds, connect_client, disconnect_client
from ruqola.gpuq.daemon.stopper import Stopper
from ruqola.gpuq.daemon.store import Store
from ruqola.gpuq.scheduler.model import HOUR, MAX_RUNTIME_H
from ruqola.gpuq.scheduler.planner import plan
from ruqola.mail import AsyncMailer
from ruqola.policy import GPUQ

PASS_S = 30
REATTACH_S = GPUQ.reattach_grace_s
WARN_BEFORE_S = HOUR
PAUSE_ALERT_AFTER_S = 300.0
PAUSE_ALERT_COOLDOWN_S = 6 * HOUR
MAX_JOBS = 128
MAX_PER_USER = 32


def _err(message: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "error": message, **extra}


class Daemon:
    """Single-writer coordinator for gpuq jobs, scheduling passes, and client sessions."""

    def __init__(
        self,
        store: Store,
        runner: Any,
        mailer: Any,
        *,
        host: str | None = None,
        nvsmi: str | None = None,
        proc: str = "/proc",
        minors: Callable[[], dict[str, int] | None] = device_minors,
        log: Callable[[str], object] = print,
        stopper: Stopper | None = None,
    ) -> None:
        self.store: Store = store
        self.runner: Any = runner
        self.mailer: Any = mailer
        self.host: str = host or socket.gethostname()
        self.nvsmi: str | None = nvsmi
        self.proc: str = proc
        self.minors: Callable[[], dict[str, int] | None] = minors
        self.log: Callable[[str], object] = log
        self.stopper: Stopper = stopper or Stopper(mailer=mailer, host=self.host)
        self.jobs: dict[int, dict[str, Any]] = {}
        self.clients: dict[int, Any] = {}
        self.fds: dict[int, list[int]] = {}
        self.helpers: dict[int, Any] = {}
        self.orphans: dict[int, float] = {}
        self.missing: dict[int, float] = {}
        self.first: set[int] = set()
        self.promised: tuple[str, ...] = ()
        self.runs: list[RunInterval] | None = None
        self.view: explain.View | None = None
        self.want_pass: bool = True
        self._paused_since: float | None = None
        self._pause_alert_at: float | None = None

    def owned(self, job: dict[str, Any], uid: int) -> bool:
        """Return True when uid still maps to the exact account/home identity that submitted job."""
        try:
            return bool(job["owner"] == identity(uid))
        except (KeyError, ValueError, OSError):
            return False

    def recover(self, now: float) -> None:
        """Load active jobs from SQLite, mark attached jobs for reattach, and run a pass."""
        self.jobs, self.promised = self.store.load()
        self.orphans = {i: now + REATTACH_S for i, j in self.jobs.items() if j["mode"] != "detached"}
        self.step(now)

    def tell(self, jid: int, msg: dict[str, Any]) -> None:
        """Push an asynchronous event to the job's connected client, if present."""
        if jid in self.clients:
            self.clients[jid].send({**msg, "job": jid})

    def submit(
        self,
        conn: Any,
        msg: dict[str, Any],
        fds: list[int],
        now: float,
    ) -> dict[str, Any]:
        """Validate and persist a submitted job, always closing unretained terminal FDs."""
        try:
            return self._submit(conn, msg, fds, now)
        finally:
            close_fds(fds)

    def _current_usage(self, now: float) -> dict[str, float]:
        if self.runs is None:
            self.runs = list(history(self.store))
        running = [as_running(j) for j in self.jobs.values() if j["state"] == "running"]
        return usage(self.runs, running, now)

    def _validate_submit_limits(
        self,
        job: dict[str, Any],
        owner: list[int | str],
        now: float,
    ) -> dict[str, Any] | None:
        devices, gpus, mem = job["devices"], int(job["gpus"]), job["mem_gb"]
        if devices:
            holds = self._holds(owner)
            missing = [c for c in devices if c not in holds]
            if missing:
                yours = (
                    f"Your jobs are running on GPU {format_cards(sorted(holds))}."
                    if holds
                    else "You have no job running now."
                )
                return _err(
                    f"--devices {format_cards(devices)}: you have no job running on GPU "
                    f"{format_cards(missing)}. --devices adds a job to a card one of your jobs "
                    f"is already running on. {yours} For a card of its own, leave out "
                    "--devices (-g N asks for N cards; gpuq picks which)."
                )
        if self.view and self.view.cards:
            n = len(self.view.cards)
            biggest = max(c.total_gb for c in self.view.cards.values())
            if gpus > n:
                return _err(f"this host has {n} GPU(s); you asked for {gpus}.")
            if mem and mem > biggest:
                return _err(f"-m {mem:g}: the largest card here has {biggest:.0f} GB.")
        max_share = job.get("max_share")
        if max_share is not None:
            used = self._current_usage(now).get(str(owner[1]), 0.0)
            if used >= float(max_share):
                return _err(
                    f"recent GPU usage {used:.1f} card-h is at or above --max-share {float(max_share):g}",
                    code=GPUQ.max_share_exit_code,
                )
        return None

    def _submit(
        self,
        conn: Any,
        msg: dict[str, Any],
        fds: list[int],
        now: float,
    ) -> dict[str, Any]:
        pid, uid, _ = conn.peer
        self.reap(now)
        if self.proc == "/proc":
            peer = read_proc(pid)
            if peer is None or peer.uid != uid:
                return _err("submitting process changed")
        if self.store.draining(uid):
            return _err("account is being drained")
        if conn.job is not None:
            return _err("one job per connection")
        if len(self.jobs) >= MAX_JOBS or sum(j["uid"] == uid for j in self.jobs.values()) >= MAX_PER_USER:
            return _err("queue full, try later")
        try:
            owner = identity(uid)
        except (KeyError, OSError, ValueError):
            return _err("cannot verify your account and home directory")
        try:
            job = request(msg, len(fds))
        except ValueError as e:
            return _err(str(e))
        if err := self._validate_submit_limits(job, owner, now):
            return err
        while self.store.get(jid := 10**8 + secrets.randbelow(2**31 - 10**8)):
            pass
        job.update(
            id=jid,
            owner=owner,
            user=owner[1],
            uid=uid,
            gid=owner[2],
            umask=read_umask(pid, self.proc),
            limits=read_limits(pid, self.proc),
            submitted=now,
            state="queued",
        )
        if job["mode"] == "detached":
            job["log"] = os.path.join(str(owner[3]), "gpuq-logs", f"{jid}.log")
        self.store.save(job)
        self.jobs[jid] = job
        connect_client(self.clients, self.fds, self.orphans, conn, job, fds)
        self.want_pass = True
        self.first.add(jid)
        self.log(f"submit {jid} {job['user']} {job['gpus']} GPU {job['mode']}")
        return {"ok": True, "job": jid, "log": job.get("log")}

    def _holds(self, owner: list[int | str]) -> dict[int, float]:
        holds: dict[int, float] = {}
        for job in self.jobs.values():
            if job["state"] == "running" and job["owner"] == owner:
                for c in job["cards"]:
                    holds[c] = max(holds.get(c, 0.0), float(job["deadline"]))
        return holds

    def attach(
        self,
        conn: Any,
        msg: dict[str, Any],
        fds: list[int],
        now: float,
    ) -> dict[str, Any]:
        """Reattach a returning client socket to an existing job."""
        del now
        reply, connected = attach_client(
            self.store,
            self.clients,
            self.fds,
            self.orphans,
            self.owned,
            conn,
            msg,
            fds,
        )
        if connected:
            self.want_pass = True
        return reply

    def control(self, job: dict[str, Any], sig: int | None = None, reason: str = "killed") -> bool:
        """Signal an active unit or request a non-blocking stop on a verified unit."""
        jid = int(job["id"])
        units = self.runner.units()
        if (
            not units
            or jid not in units
            or job["boot"] != self.runner.boot
            or not matches(job, units[jid])
        ):
            return False
        if sig is not None:
            unit = units[jid]
            if unit.get("ActiveState") != "active":
                return False
            sub_state = unit.get("SubState")
            if sub_state is not None and sub_state != "running":
                return False
            if isinstance(self.runner, SystemdRunner):
                return bool(self.runner.signal(jid, sig, uid=int(job["uid"])))
            return bool(self.runner.signal(jid, sig))
        if not self.runner.stop(jid):
            return False
        job["stop_reason"] = reason
        self.store.save(job)
        return True

    def signal(self, conn: Any, sig: int, now: float) -> None:
        """Forward a client signal to its queued or active job."""
        job = self.jobs.get(conn.job)
        if not job or self.clients.get(conn.job) is not conn or not self.owned(job, int(conn.peer[1])):
            return
        if job["state"] == "queued":
            self.cancel(job, "user" if sig == signal.SIGINT else "signal", now, 128 + sig)
        else:
            self.control(job, sig)

    def winch(self, conn: Any) -> None:
        """Forward terminal window resize to an interactive shell helper."""
        helper = self.helpers.get(conn.job)
        if helper and self.clients.get(conn.job) is conn and helper.poll() is None:
            helper.send_signal(signal.SIGWINCH)

    def disconnected(self, conn: Any, now: float) -> None:
        """Record client disconnect and reap orphaned attached jobs."""
        if disconnect_client(self.jobs, self.clients, self.orphans, conn, now):
            self.reap(now)

    def kill(self, conn: Any, msg: dict[str, Any], now: float) -> dict[str, Any]:
        """Cancel queued jobs or stop running jobs owned by the caller (or any job for root)."""
        uid = int(conn.peer[1])
        raw_ids = msg.get("jobs", [])
        if type(msg.get("mine", False)) is not bool:
            return _err("invalid --mine flag")
        if msg.get("mine"):
            mine = [j for j in self.jobs.values() if j["uid"] == uid]
            raw_ids = [j["id"] for j in sorted(mine, key=lambda j: j["state"] != "queued")]
        if not isinstance(raw_ids, list):
            return _err("give a list of job IDs")
        ids_any = cast(list[Any], raw_ids)
        if len(ids_any) > MAX_JOBS or any(type(i) is not int or abs(i) >= 2**63 for i in ids_any):
            return _err("give a list of job IDs")
        ids: list[int] = [int(i) for i in ids_any]
        results: list[dict[str, Any]] = []
        for jid in ids:
            job = self.jobs.get(jid)
            ok = False
            if not job:
                message = f"no running or queued job {jid} (or it already finished)."
            elif uid and not self.owned(job, uid):
                message = f"job {jid} belongs to {job['user']}; you can only kill your own jobs."
            elif job["state"] == "queued":
                self.cancel(job, "user", now, 130)
                ok, message = True, f"cancelled queued job {jid}."
            elif self.control(job):
                ok = True
                message = f"stopping job {jid}: SIGTERM now, SIGKILL in {STOP_GRACE_S} s if still running."
            else:
                message = f"could not verify or stop unit for job {jid}."
            results.append({"job": jid, "ok": ok, "message": message})
        return {"ok": True, "results": results}

    def drain(self, conn: Any, msg: dict[str, Any], now: float) -> dict[str, Any]:
        """Root-only RPC to prevent new submissions for uid and stop all active/queued jobs."""
        uid = msg.get("uid")
        if conn.peer[1] != 0 or type(uid) is not int or not 0 < uid < 2**32:
            return _err("root and a non-root UID are required")
        if msg.get("resume") is True:
            self.store.set_drain(uid, False)
            return {"ok": True, "draining": False}
        self.store.set_drain(uid, True)
        self.reap(now)
        ids = [i for i, j in self.jobs.items() if j["uid"] == uid]
        if ids:
            self.kill(conn, {"jobs": ids}, now)
            return _err("draining, retry to verify termination")
        if not reconcile_units(self, now, PASS_S):
            return _err("cannot confirm unit termination")
        return {"ok": True, "draining": self.store.draining(uid)}

    def status(self, conn: Any, msg: dict[str, Any], now: float) -> dict[str, Any]:
        """Return live GPU, running job, queue, and untracked snapshot."""
        del conn, msg
        self._fresh(now)
        assert self.view is not None
        return {
            "ok": True,
            "enforcing": bool(self.stopper.enrolled()),
            **explain.snapshot(self.view, self.jobs, self.host, self.orphans),
        }

    def why(self, conn: Any, msg: dict[str, Any], now: float) -> dict[str, Any]:
        """Explain why a job is queued or running."""
        del conn
        jid = msg.get("job")
        if type(jid) is not int:
            return _err("why: give a job id, e.g. `gpuq why 12345`")
        self._fresh(now)
        assert self.view is not None
        return {"ok": True, "text": explain.why(self.view, self.jobs, jid, self.host)}

    def share(self, conn: Any, msg: dict[str, Any], now: float) -> dict[str, Any]:
        """Return recent discounted fair-share card-hours and queue places."""
        user = msg.get("user") or username(int(conn.peer[1]))
        if not isinstance(user, str) or len(user) > 256 or type(msg.get("all", False)) is not bool:
            return _err("invalid user")
        self.step(now)
        assert self.view is not None
        if self.view.error:
            return _err(f"share unavailable: {self.view.error}")
        return {"ok": True, **explain.share(self.view, user, bool(msg.get("all")))}

    def config(self, conn: Any, msg: dict[str, Any], now: float) -> dict[str, Any]:
        """Return daemon runtime configuration summary."""
        del conn, msg, now
        return {
            "ok": True,
            "host": self.host,
            "max_runtime_h": MAX_RUNTIME_H,
            "state_dir": str(self.store.root),
            "ledger": str(self.store.ledger),
            "mail": bool(self.mailer.enabled),
            "enforcing": bool(self.stopper.enrolled()),
        }

    def _fresh(self, now: float) -> None:
        if self.want_pass or not self.view or now < self.view.t or now - self.view.t >= 5:
            self.step(now)

    def tick(self, now: float) -> None:
        """Periodic daemon tick for reaping and scheduled planning passes."""
        self.reap(now)
        if (
            not self.view
            or now < self.view.t
            or now - self.view.t >= (1 if self.want_pass else PASS_S)
        ):
            self.step(now)

    def _pause(self, now: float, reason: str) -> None:
        self.log(f"{reason}: starting nothing")
        self.stopper.reset()
        self.want_pass = self.want_pass or any(j["state"] == "starting" for j in self.jobs.values())
        self.view = explain.View(now, None, error=reason)
        if self._paused_since is None or now < self._paused_since:
            self._paused_since = now
        if now - self._paused_since >= PAUSE_ALERT_AFTER_S:
            last = self._pause_alert_at
            if last is None or now < last or now - last >= PAUSE_ALERT_COOLDOWN_S:
                self._pause_alert_at = now
                elapsed_m = int((now - self._paused_since) // 60)
                send_admin = getattr(self.mailer, "send_admin", None)
                if callable(send_admin):
                    send_admin(
                        f"[ruqola] gpuqd dispatch paused on {self.host}",
                        (
                            f"gpuqd on {self.host} has had dispatch paused for "
                            f"{elapsed_m} minute(s).\nLatest reason: {reason}\n\n"
                            "Check: sudo journalctl -u gpuqd -n 100 --no-pager\n"
                            "       sudo ruqola-admin deploy doctor\n"
                        ),
                    )
        self._outcomes()

    def step(self, now: float) -> None:
        """Run one full reconcile -> observe -> plan -> launch pass."""
        self.reap(now)
        self.want_pass = False
        if not reconcile_units(self, now, PASS_S):
            self._pause(now, "cannot verify systemd job units")
            return
        allocated = {i: j for i, j in self.jobs.items() if j["state"] != "queued"}
        obs, error = observe_host(
            nvsmi=self.nvsmi,
            minors_fn=self.minors,
            proc=self.proc,
            allocated=allocated,
            stopper=self.stopper,
            now=now,
            log=self.log,
        )
        if obs is None:
            self._pause(now, error)
            return
        queue = waiting_jobs(
            jobs=self.jobs,
            orphans=self.orphans,
            draining_fn=self.store.draining,
            owned_fn=self.owned,
            holds_fn=self._holds,
            cancel_fn=self.cancel,
            now=now,
        )
        if self.runs is None:
            self.runs = list(history(self.store))
        use = usage(self.runs, obs.running, now)
        held = obs.running + obs.starting
        cap = {i: c.total_gb for i, c in obs.cards.items()}
        by_id = {j.id: j for j in queue}
        p = plan(now, cap, held, queue, use, obs.free, self.promised)
        multi_res = tuple(r.job_id for r in p.reservations if by_id[r.job_id].gpus > 1)
        if multi_res:
            promised = multi_res
        elif kept := tuple(
            jid
            for jid in self.promised
            if jid in by_id and p.waiting.get(jid) == "queued" and by_id[jid].gpus > 1
        ):
            promised = kept
        else:
            promised = tuple(r.job_id for r in p.reservations)
        if self.promised != promised:
            self.store.promise(promised[0] if promised else None)
            self.promised = promised
        planned, p.starts = p.starts, []
        for start in planned:
            job = self.jobs[int(start.job_id)]
            if obs.pending.intersection(start.cards):
                p.waiting[start.job_id] = "room" if job["devices"] else "queued"
                continue
            limit = by_id[start.job_id].limit_h
            if not self._launch(job, start.cards, obs.cards, obs.table, now, limit):
                self._pause(now, "cannot verify systemd job units")
                return
            if int(job["id"]) in self.jobs:
                p.starts.append(start)
                held.append(as_running(job))
                if job["state"] == "starting":
                    obs.pending.update(start.cards)
                    obs.free.update(dict.fromkeys(start.cards, 0.0))
        self._paused_since = None
        self._pause_alert_at = None
        self.view = explain.View(now, obs.cards, obs.free, use, p, obs.untracked)
        self.view.line = explain.line(self.view, held, by_id)
        self._outcomes()

    def _outcomes(self) -> None:
        assert self.view is not None
        for jid in self.first:
            if jid in self.jobs and self.jobs[jid]["state"] == "queued":
                self.tell(jid, {"event": "queued", **explain.place(self.view, self.jobs[jid], self.jobs)})
        self.first.clear()

    def _launch(
        self,
        job: dict[str, Any],
        picked: tuple[int, ...],
        cards: dict[int, Any],
        table: dict[str, int],
        now: float,
        limit: float,
    ) -> bool:
        jid = int(job["id"])
        if not self.owned(job, int(job["uid"])):
            self.cancel(job, "account changed", now)
            return False
        job.update(
            state="starting",
            started=now,
            deadline=now + limit * HOUR,
            cards=list(picked),
            uuids=[cards[c].uuid for c in picked],
            boot=self.runner.boot,
            description=f"gpuq job {jid} of {job['user']} {secrets.token_hex(16)}",
        )
        try:
            self.store.save(job)
            helper = self.runner.start(job, [table[u] for u in job["uuids"]], self.fds.get(jid), now)
            if helper:
                self.helpers[jid] = helper
        except subprocess.TimeoutExpired:
            self.log(f"start {jid} timed out, checking unit")
        except StartError as e:
            units = self.runner.units()
            if units is not None and jid not in units and not self.store.read_exit(jid):
                self.start_failed(job, str(e))
        finally:
            close_fds(self.fds.pop(jid, ()))
        return reconcile_units(self, now, PASS_S)

    def start_failed(self, job: dict[str, Any], message: str) -> None:
        """Fail a job whose transient unit could not be created."""
        self.tell(int(job["id"]), {"event": "error", "message": f"the job could not start: {message}"})
        self.finish(job, float(job["started"]), None, "failed")

    def reap(self, now: float) -> None:
        """Reap receipts, helpers, deadlines, and orphans."""
        reap_jobs(self, now, WARN_BEFORE_S)

    def _retire(
        self,
        job: dict[str, Any],
        record: dict[str, Any],
        rc: int | None,
        reason: str,
        event: dict[str, Any],
    ) -> None:
        jid = int(job["id"])
        self.store.finish(job, record, rc, reason)
        if self.runs is not None and (run := run_of(record)):
            self.runs.append(run)
        close_fds(self.fds.pop(jid, ()))
        self.first.discard(jid)
        self.tell(jid, {**event, "exit": rc})
        for table in (self.jobs, self.helpers, self.missing, self.orphans, self.clients):
            table.pop(jid, None)
        self.log(f"end {jid} {job['user']}: {reason} (exit {rc})")
        self.want_pass = True

    def finish(
        self,
        job: dict[str, Any],
        t: float,
        rc: int | None,
        reason: str,
        synthetic: bool = False,
    ) -> None:
        """Complete a started job and optionally email its owner."""
        self._retire(
            job,
            end_record(job, t, rc, reason, self.host, synthetic),
            rc,
            reason,
            {
                "event": "ended",
                "reason": reason,
                "cards": job["cards"],
                "started": job["started"],
                "ended": t,
            },
        )
        if job.get("notify") and self.owned(job, int(job["uid"])):
            self.mailer.send(
                job["user"],
                f"[gpuq] job {job['id']} {reason}",
                explain.end_mail(job, t, rc, reason, self.host),
            )

    def cancel(
        self,
        job: dict[str, Any],
        reason: str,
        now: float,
        exit_code: int | None = None,
        message: str | None = None,
    ) -> None:
        """Cancel a queued job and email detached owners when an explanatory message exists."""
        self._retire(
            job,
            cancelled_record(job, reason, now, self.host),
            exit_code,
            f"cancelled ({reason})",
            {"event": "cancelled", "reason": reason, "message": message},
        )
        if message and job["mode"] == "detached" and self.owned(job, int(job["uid"])):
            self.mailer.send(job["user"], f"[gpuq] job {job['id']} cancelled", message)


def main() -> int:
    """Entrypoint for /opt/ruqola/current/bin/gpuqd."""
    with closing(Store()) as store:
        store.prepare()
        return serve(Daemon(store, SystemdRunner(store), AsyncMailer()))


if __name__ == "__main__":
    raise SystemExit(main())
