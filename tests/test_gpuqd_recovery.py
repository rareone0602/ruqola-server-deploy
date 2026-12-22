"""Interruptions around the database commit and systemd transaction."""
import os
import sqlite3
import subprocess

import pytest

from ruqola.gpuq.daemon import daemon
from ruqola.gpuq.daemon.store import Store
from daemon_world import T, FakeConn, FakeRunner, fake_identity, submit, terminal, unit
from test_gpuqd_daemon import ME, w  # noqa: F401


def reopen(w):
    w.store.close()
    w.store = Store(w.store.root)
    w.store.prepare()
    w.runner.store = w.store
    return w.daemon()


class AsyncRunner(FakeRunner):
    exit_code = None

    def start(self, job, *args):
        helper = super().start(job, *args)
        if helper:  # Popen returns before systemd has registered the unit.
            del self.live[job["id"]]
            helper.rc = self.exit_code
        return helper


@pytest.mark.parametrize("mode", ["attached", "shell"])
def test_starting_reserves_cards_without_pausing_other_jobs(w, mode):
    w.runner = AsyncRunner(w.store)
    w.gpu_proc(501, 3, 1)
    d = w.daemon()
    d.step(T - 10)
    seen = d.stopper.seen.copy()
    _, first = submit(d, T, mode=mode)
    _, second = submit(d, T + 1, mode="detached", gpus=2)
    _, waiting = submit(d, T + 2, conn=FakeConn(uid=1009), mode="detached")
    d.step(T + 2)
    assert d.view.cards and not d.view.error and seen and d.stopper.seen == seen
    assert not first.events() and second.events("started")[0]["cards"] == [1, 2]
    assert not second.events("queued") and waiting.events("queued")[0]["kind"] == "estimate"
    jid = first.job
    assert d.share(first, {}, T + 3)["ok"]
    status = d.status(first, {}, T + 3)
    assert status["driver"] and not status["error"] and status["cards"][0]["holders"]
    assert "starting" in d.why(first, {"job": jid}, T + 3)["text"]
    w.runner.live[jid] = dict(unit(d.jobs[jid]), ActiveState="activating")
    d.tick(T + 4)
    assert not first.events() and not d.view.error and d.stopper.seen == seen
    w.runner.live[jid]["ActiveState"] = "active"
    d.tick(T + 5)
    assert first.events("started")[0]["cards"] == [0] and len(w.runner.started) == 2


def test_starting_card_cannot_be_stacked_even_in_the_same_pass(w):
    w.runner = AsyncRunner(w.store)
    d = w.daemon()
    _, first = submit(d, T, mem_gb=10, gpus=4)
    _, stack = submit(d, T + 1, mem_gb=10, mode="detached")
    d.step(T + 1)
    assert stack.events("queued")[0]["kind"] == "estimate"
    d.step(T + 2)
    assert len(w.runner.started) == 1 and not d.view.error
    w.runner.live[first.job] = unit(d.jobs[first.job])
    d.tick(T + 3)
    assert stack.events("started")


def test_failed_helper_without_unit_or_receipt_fails_on_first_reap(w):
    w.runner = AsyncRunner(w.store)
    w.runner.exit_code = 1
    d = w.daemon()
    _, conn = submit(d, T)
    d.step(T)
    d.reap(T + 1)
    assert conn.events("ended")[0]["reason"] == "failed"
    assert not d.jobs and not d.helpers and w.ledger()[0]["gpu_hours"] == 0


def test_failed_helper_cannot_override_a_live_unit_or_receipt(w):
    w.runner = AsyncRunner(w.store)
    w.runner.exit_code = 1
    d = w.daemon()
    _, live = submit(d, T)
    _, ended = submit(d, T)
    d.step(T)
    w.runner.live[live.job] = unit(d.jobs[live.job])
    w.runner.end(ended.job, t=T + 1)
    w.runner.helpers[ended.job].rc = 1
    d.tick(T + 1)
    assert live.events("started") and ended.events("ended")[0]["reason"] == "completed"


def test_exit_receipt_before_first_unit_poll_does_not_pause_dispatch(w, monkeypatch):
    start = w.runner.start

    def quick(job, *args):
        helper = start(job, *args)
        w.runner.end(job["id"], t=T)
        return helper

    monkeypatch.setattr(w.runner, "start", quick)
    d = w.daemon()
    _, conn = submit(d, T)
    d.step(T)
    assert conn.events("ended")[0]["exit"] == 0 and not d.view.error


def test_changed_invocation_during_activation_pauses_dispatch(w):
    w.runner = AsyncRunner(w.store)
    d = w.daemon()
    _, conn = submit(d, T)
    d.step(T)
    jid = conn.job
    w.runner.live[jid] = dict(unit(d.jobs[jid]), ActiveState="activating")
    assert d.share(conn, {}, T + 1)["ok"]
    w.runner.live[jid].update(ActiveState="active", InvocationID="different")
    assert not d.share(conn, {}, T + 2)["ok"] and not conn.events("started")


def test_second_writer_cannot_touch_queue_or_replace_socket(w):
    sock = w.tmp / "gpuqd.sock"
    sock.write_text("first daemon")
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    with pytest.raises(BlockingIOError):
        Store(w.store.root).prepare()
    assert sock.read_text() == "first daemon"
    assert w.store.get(reply["job"])["state"] == "queued"


def test_crash_after_unit_start_before_running_commit_adopts_once(w, monkeypatch):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    jid = reply["job"]
    start = w.runner.start

    def interrupt(*args):
        assert w.store.get(jid)["state"] == "starting"
        start(*args)
        raise SystemExit

    with monkeypatch.context() as m:
        m.setattr(w.runner, "start", interrupt)
        with pytest.raises(SystemExit):
            d.tick(T)
    w.job_proc(200, jid, 0, 4)
    d = reopen(w)
    d.recover(T + 10)
    assert d.jobs[jid]["state"] == "running"
    assert d.jobs[jid]["invocation"] == w.runner.live[jid]["InvocationID"]
    assert d.view.untracked == [] and not d.view.error and len(w.runner.started) == 1


def test_timeout_is_not_a_failed_or_retried_launch(w, monkeypatch):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    start = w.runner.start

    def timed_out(*args):
        start(*args)
        raise subprocess.TimeoutExpired("fake", 1)

    monkeypatch.setattr(w.runner, "start", timed_out)
    d.step(T)
    d.step(T + 1)
    assert w.store.get(reply["job"])["state"] == "running"
    assert len(w.runner.started) == 1 and not w.ledger()


@pytest.mark.parametrize("change", ["User", "ControlGroup", "Description", "InvocationID", "boot", "unknown", "down"])
def test_ambiguous_units_block_dispatch_control_and_accounting(w, monkeypatch, change):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    d.step(T)
    jid = reply["job"]
    if change == "unknown":
        w.runner.live[7] = w.runner.live.pop(jid)
    elif change == "down":
        monkeypatch.setattr(w.runner, "units", lambda: None)
    elif change == "boot":
        w.runner.boot = "new"
    else:
        w.runner.live[jid][change] = "wrong"
    d = reopen(w)
    d.recover(T + 10)
    submit(d, T + 11, mode="detached")
    assert not d.share(FakeConn(), {}, T + 11)["ok"]
    assert len(w.runner.started) == 1 and not w.ledger()
    assert not d.kill(FakeConn(), {"jobs": [jid]}, T + 12)["results"][0]["ok"]
    assert not w.runner.stops


def test_database_failure_does_not_publish_submit_or_leak_terminal(w):
    d = w.daemon()
    w.store.db.execute("PRAGMA query_only=ON")
    before = len(os.listdir("/proc/self/fd"))
    with pytest.raises(sqlite3.OperationalError):
        submit(d, T)
    assert not d.jobs and not d.clients and not d.fds
    assert len(os.listdir("/proc/self/fd")) == before


def test_failed_commit_keeps_recoverable_exit_and_no_phantom_charge(w):
    d = w.daemon()
    reply, conn = submit(d, T)
    d.step(T)
    jid = reply["job"]
    w.runner.end(jid, t=T + 300)
    w.store.db.execute("PRAGMA query_only=ON")
    with pytest.raises(sqlite3.OperationalError):
        d.reap(T + 301)
    assert not conn.events("ended") and not w.ledger()
    assert w.store.read_exit(jid)
    d = reopen(w)
    d.recover(T + 305)
    assert w.store.read_exit(jid) is None
    assert d.attach(FakeConn(), {"job": jid}, terminal(), T + 306)["exit"] == 0
    assert len(w.ledger()) == 1


def test_crash_after_commit_before_export_is_repaired_without_double_charge(w, monkeypatch):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    jid = reply["job"]
    d.step(T)
    w.runner.end(jid, t=T + 60)
    monkeypatch.setattr(w.store, "export", lambda *_args: pytest.exit("simulated crash"))
    with pytest.raises(pytest.exit.Exception):
        d.reap(T + 61)
    d = reopen(w)
    d.recover(T + 62)
    assert not d.jobs and len(w.ledger()) == len(d.runs) == 1
    assert w.store.get(jid)["state"] == "ended"


@pytest.mark.parametrize("field", [1, 2, 3, 5])
def test_recycled_uid_cannot_control_reattach_or_launch(w, monkeypatch, field):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    jid = reply["job"]
    owner = fake_identity(ME)
    owner[field] = "different"
    monkeypatch.setattr(daemon, "identity", lambda uid: owner)
    assert not d.kill(FakeConn(), {"jobs": [jid]}, T)["results"][0]["ok"]
    d.step(T)
    assert not w.runner.started and w.ledger()[0]["reason"] == "account changed"
    assert not d.attach(FakeConn(), {"job": jid}, terminal(), T + 1)["ok"]


def test_driver_failure_after_good_sample_is_never_zero_share(w):
    d = w.daemon()
    submit(d, T, mode="detached")
    d.step(T)
    assert d.share(FakeConn(), {}, T + 3600)["usage"][0]["card_hours"] > 0
    w.nv.write_text("{}")
    for msg in ({}, {"all": True}):
        result = d.share(FakeConn(), msg, T + 3601)
        assert not result["ok"] and "usage" not in result
    assert not d.status(FakeConn(), {}, T + 3601)["driver"]


def test_no_dispatch_for_unknown_proc_or_incomplete_inventory(w):
    d = w.daemon()
    submit(d, T, mode="detached")
    w.gpu_proc(811, 0, 1, uid=0)
    (w.proc / "811" / "status").unlink()
    d.step(T)
    assert d.view.error and not w.runner.started
    w.apps.clear()
    w.write()
    d.minors = lambda: {"GPU-1": 0}
    d.step(T + 1)
    assert d.view.error and not w.runner.started


def test_failed_launch_and_repeated_refusals_leave_no_fds(w):
    d = w.daemon()
    before = len(os.listdir("/proc/self/fd"))
    w.runner.fail = "cannot start"
    reply, _ = submit(d, T)
    d.step(T)
    for _ in range(10):
        assert not submit(d, T, mem_gb="NaN")[0]["ok"]
        assert not d.attach(FakeConn(uid=1009), {"job": reply["job"]}, terminal(), T)["ok"]
    assert len(os.listdir("/proc/self/fd")) == before


def test_drain_persists_and_never_acknowledges_a_live_or_unknown_unit(w):
    d = w.daemon()
    root = FakeConn(uid=0)
    user = FakeConn(uid=1009)
    msg = {"uid": 1009}
    reply, _ = submit(d, T, conn=user, mode="detached")
    d.step(T)
    assert not d.drain(user, msg, T)["ok"]
    assert not d.drain(root, msg, T)["ok"] and w.runner.stops == [reply["job"]]
    d = reopen(w)
    d.recover(T + 1)
    assert not submit(d, T + 2, conn=FakeConn(uid=1009))[0]["ok"]
    w.runner.end(reply["job"], t=T + 3)
    assert d.drain(root, msg, T + 4) == {"ok": True, "draining": True}
    assert d.drain(root, dict(msg, resume=True), T + 5) == {"ok": True, "draining": False}
    assert submit(d, T + 6, conn=FakeConn(uid=1009), mode="detached")[0]["ok"]

    # Calling drain with resume=True while jobs are running must clear drain WITHOUT killing jobs.
    r_run, _ = submit(d, T + 7, conn=FakeConn(uid=1009), mode="detached")
    d.step(T + 7)
    w.store.set_drain(1009, True)
    stops_before = list(w.runner.stops)
    assert d.drain(root, {"uid": 1009, "resume": True}, T + 8) == {"ok": True, "draining": False}
    assert w.runner.stops == stops_before
    assert r_run["job"] in d.jobs


def test_wal_and_flock_survive_abrupt_process_exit(tmp_path):
    import sys

    code = """
import os, sys
from ruqola.gpuq.daemon.store import Store
store = Store(sys.argv[1])
store.prepare()
store.save(dict(id=9, state="starting"))
store.db.execute("DELETE FROM jobs WHERE id=9")
os._exit(17)
"""
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path)])
    assert r.returncode == 17
    store = Store(tmp_path)
    store.prepare()
    assert store.get(9) == {"id": 9, "state": "starting"}
    store.close()


def test_unconfirmed_start_is_never_retried_or_charged_without_evidence(w, monkeypatch):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    calls = []

    def timeout(*args):
        calls.append(1)
        raise subprocess.TimeoutExpired("fake", 1)

    monkeypatch.setattr(w.runner, "start", timeout)
    d.step(T)
    assert w.store.get(reply["job"])["state"] == "starting"
    d = reopen(w)
    d.recover(T + 1)
    d.step(T + 32)
    assert calls == [1] and not d.jobs
    assert w.ledger()[0]["event"] == "cancelled"
    assert not d.runs


def test_reordered_gpu_uuids_pause_even_with_the_same_number_of_cards(w):
    import json

    d = w.daemon()
    submit(d, T, mode="detached")
    d.step(T)
    data = json.loads(w.nv.read_text())
    first, second = data["gpus"][:2]
    first["uuid"], second["uuid"] = second["uuid"], first["uuid"]
    w.nv.write_text(json.dumps(data))
    assert not d.share(FakeConn(), {}, T + 1)["ok"]
    assert "identity changed" in d.view.error
