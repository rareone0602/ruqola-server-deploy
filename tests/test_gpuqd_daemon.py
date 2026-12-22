"""gpuqd, pass by pass, on a fake host (tests/daemon_world.py): what it starts,
how it ends jobs, what it records, and what it tells clients."""
import json
import os
import pwd
import signal
from collections import namedtuple

import pytest

from ruqola.gpuq.daemon.daemon import PASS_S, REATTACH_S, WARN_BEFORE_S
from ruqola.gpuq.scheduler.model import HOUR

from daemon_world import MINORS, T, FakeConn, World, submit, terminal, unit, fake_identity

Pw = namedtuple("Pw", "pw_name pw_uid pw_gid pw_dir")
ME = os.getuid()
PEOPLE = {ME: Pw("me", ME, os.getgid(), "/home/me"), 1008: Pw("bob", 1008, 1008, "/home/bob"),
          1009: Pw("alice", 1009, 1009, "/home/alice")}


@pytest.fixture
def w(tmp_path, monkeypatch):
    real = pwd.getpwuid
    monkeypatch.setattr("pwd.getpwuid", lambda uid: PEOPLE[uid] if uid in PEOPLE else real(uid))
    world = World(tmp_path, monkeypatch)
    yield world
    world.store.close()


def as_user(uid):
    return FakeConn(uid=uid)


# -- starting -----------------------------------------------------------------------

def test_a_job_on_an_idle_host_starts_at_once_confined_to_its_card(w):
    d = w.daemon()
    reply, conn = submit(d, T)
    assert reply["ok"] and conn.job == reply["job"]
    d.tick(T)
    jid = reply["job"]
    [(started_id, cards, minors, mode)] = w.runner.started
    assert (started_id, mode) == (jid, "attached") and len(cards) == 1
    assert minors == [MINORS[f"GPU-{cards[0]}"]]        # its own /dev/nvidiaN, by UUID
    [ev] = conn.events("started")
    assert ev["cards"] == cards and ev["deadline"] == T + 48 * HOUR
    assert d.jobs[jid]["state"] == "running"


def test_idle_h200_housekeeping_allows_whole_cards_but_never_masks_a_process(w):
    w.used = {0: 16, 1: 64, 2: 65}
    w.gpu_proc(101, 3, 1)
    d = w.daemon()
    _, conn = submit(d, T, gpus=2)
    d.step(T)
    assert conn.events("started")[0]["cards"] == [0, 1]
    assert {c: pids for _, c, _, _, pids in d.view.untracked} == {2: [], 3: [101]}
    assert set(d.view.free) == {0, 1}


def test_the_job_sees_its_cards_from_0_and_the_host_numbers_in_GPUQ_GPUS(w):
    from ruqola.gpuq.daemon.jobs import job_env
    w.gpu_proc(101, 0, 2048)                # someone outside gpuq holds GPU 0
    d = w.daemon()
    reply, _ = submit(d, T, gpus=2)
    d.tick(T)
    env = job_env(d.jobs[reply["job"]])
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["GPUQ_GPUS"] == ",".join(map(str, d.jobs[reply["job"]]["cards"]))
    assert "0" not in env["GPUQ_GPUS"].split(",")
    assert env["GPUQ_DEADLINE"] == str(int(T + 48 * HOUR)) and env["PATH"] == "/usr/bin"


def test_an_impossible_request_is_refused_at_submit(w):
    d = w.daemon()
    d.tick(T)
    reply, _ = submit(d, T, gpus=5)
    assert reply == {"ok": False, "error": "this host has 4 GPU(s); you asked for 5."}
    reply, _ = submit(d, T, mem_gb=200)
    assert not reply["ok"] and "largest card" in reply["error"]


def test_nothing_starts_while_nvidia_smi_does_not_answer(w):
    d = w.daemon()
    d.nvsmi = "/nonexistent/nvidia-smi"
    submit(d, T)
    d.tick(T)
    assert w.runner.started == [] and any("nvidia-smi did not answer" in l for l in w.lines)


def test_a_card_with_someone_elses_process_outside_gpuq_is_not_given_out(w):
    for c in (0, 1, 2):
        w.gpu_proc(100 + c, c, 1024, uid=1008)
    d = w.daemon()
    reply, conn = submit(d, T, mem_gb=10)
    d.tick(T)
    assert [s[1] for s in w.runner.started] == [[3]]


def test_without_m_a_job_has_its_card_to_itself_even_before_it_allocates(w):
    for c in (1, 2, 3):
        w.gpu_proc(100 + c, c, 1024, uid=1008)
    d = w.daemon()
    submit(d, T)
    d.tick(T)
    _, conn = submit(d, T + 5)
    d.tick(T + 5)
    assert len(w.runner.started) == 1 and conn.events("queued")


def test_you_own_your_card_your_m_jobs_join_it_whatever_its_first_job_asked(w):
    """"You own your allocated GPU": stacking on your own card is yours to do."""
    for c in (1, 2, 3):
        w.gpu_proc(100 + c, c, 1024, uid=1008)
    d = w.daemon()
    first, _ = submit(d, T)                         # no -m: a card to itself
    d.tick(T)
    w.job_proc(300, first["job"], 0, 60 * 1024)     # it uses 60 GB of 140
    for n in range(2):
        submit(d, T + 5 + 5 * n, mem_gb=30)
        d.tick(T + 5 + 5 * n)
    assert [s[1] for s in w.runner.started] == [[0], [0], [0]]
    _, conn = submit(d, T + 20, mem_gb=100)          # more than is free: it waits
    d.tick(T + 20)
    assert len(w.runner.started) == 3 and conn.events("queued")
    _, other = submit(d, T + 25, conn=as_user(1009), mem_gb=1)   # never someone else
    d.tick(T + 25)
    assert len(w.runner.started) == 3 and other.events("queued")


def test_stacked_jobs_are_charged_once_per_card_not_once_per_job(w):
    d = w.daemon()
    for n in range(3):
        rec = {"v": 2, "event": "end", "id": n, "user": "me", "gpus": [2],
               "started_at": iso(T - 10 * HOUR), "ended_at": iso(T)}
        with open(w.store.root / "usage.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    rec = {"v": 2, "event": "end", "id": 9, "user": "alice", "gpus": [1],
           "started_at": iso(T - 10 * HOUR), "ended_at": iso(T)}
    with open(w.store.root / "usage.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    share = d.share(FakeConn(), {"all": True}, T)
    use = {r["user"]: r["card_hours"] for r in share["usage"]}
    assert use["me"] == use["alice"] > 9


def test_with_m_you_stack_on_your_own_card_when_that_much_is_measured_free(w):
    d = w.daemon()
    first, _ = submit(d, T, mem_gb=100)
    d.tick(T)
    [card] = w.runner.started[0][1]
    for c in range(4):
        if c != card:
            w.gpu_proc(200 + c, c, 1024, uid=1008)      # every other card is someone's
    w.job_proc(300, first["job"], card, 100 * 1024)       # 100 GB of 140 used
    second, conn = submit(d, T + 5, mem_gb=30)
    d.tick(T + 5)
    assert w.runner.started[1][1] == [card]
    third, conn3 = submit(d, T + 10, mem_gb=50)            # only ~40 GB left
    d.tick(T + 10)
    assert len(w.runner.started) == 2 and conn3.events("queued")


# -- ending -------------------------------------------------------------------------

def test_an_ended_job_is_recorded_in_todays_ledger_format_and_its_client_told(w):
    d = w.daemon()
    reply, conn = submit(d, T, argv=["python", "train.py", "--lr", "3e-4 x"], name="run1")
    d.tick(T)
    jid = reply["job"]
    w.runner.end(jid, status="3", result="exit-code", t=T + 3600)
    d.tick(T + 3601)
    [rec] = w.ledger()
    assert rec["event"] == "end" and rec["id"] == jid and rec["user"] == "me"
    assert rec["command"] == "python train.py" and rec["name"] == "run1"
    assert "--lr" not in rec["command"] and "3e-4" not in rec["command"]
    assert (rec["exit_code"], rec["end_reason"]) == (3, "failed")
    assert rec["elapsed_hours"] == 1.0 and rec["gpu_hours"] == 1.0 and rec["gpus"] == w.runner.started[0][1]
    assert rec["max_time_hours"] == 48.0 and rec["priority"] == "normal" and rec["v"] == 2
    [ev] = conn.events("ended")
    assert (ev["exit"], ev["reason"]) == (3, "failed")
    assert jid not in d.jobs and w.store.read_exit(jid) is None


@pytest.mark.parametrize("report, rc, reason", [
    (dict(code="exited", status="0", result="success"), 0, "completed"),
    (dict(code="killed", status="TERM", result="success"), 143, "killed"),
    (dict(code="killed", status="KILL", result="signal"), 137, "killed"),
    (dict(code="killed", status="TERM", result="timeout"), 143, "timed_out"),
    (dict(code="exited", status="127", result="exit-code"), 127, "failed"),
])
def test_exit_codes_are_what_a_shell_would_report(w, report, rc, reason):
    d = w.daemon()
    reply, conn = submit(d, T)
    d.tick(T)
    w.runner.end(reply["job"], **report, t=T + 60)
    d.tick(T + 61)
    [ev] = conn.events("ended")
    assert (ev["exit"], ev["reason"]) == (rc, reason)


def test_a_freed_card_goes_to_the_next_job_at_once(w):
    for c in (1, 2, 3):
        w.gpu_proc(100 + c, c, 1024, uid=1008)
    d = w.daemon()
    a, _ = submit(d, T)
    d.tick(T)
    b, conn_b = submit(d, T + 10)
    d.tick(T + 11)
    assert conn_b.events("queued") and len(w.runner.started) == 1
    w.runner.end(a["job"], t=T + 20)
    d.tick(T + 21)              # well before the next 30 s pass
    assert [s[0] for s in w.runner.started] == [a["job"], b["job"]]


def test_a_unit_gone_without_a_report_is_recorded_as_lost(w):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    d.tick(T)
    w.runner.live[reply["job"]] = False
    d.step(T + PASS_S)
    assert d.view.error and not d.view.cards
    assert reply["job"] in d.jobs              # one sighting is not enough
    d.step(T + 2 * PASS_S)
    [rec] = w.ledger()
    assert (rec["end_reason"], rec["synthetic"], rec["exit_code"]) == ("lost", True, None)


def test_a_start_that_fails_is_recorded_and_frees_the_cards(w):
    d = w.daemon()
    w.runner.fail = "Unit gpuq-job-1.service already exists"
    reply, conn = submit(d, T)
    d.tick(T)
    assert "could not start" in conn.events("error")[0]["message"]
    [rec] = w.ledger()
    assert (rec["end_reason"], rec["exit_code"]) == ("failed", None)
    assert conn.events("ended")[0]["reason"] == "failed"


# -- the attached client ------------------------------------------------------------

def busy(w):
    for c in range(4):
        w.gpu_proc(100 + c, c, 1024, uid=1008)


def test_ctrl_c_while_waiting_cancels_with_exit_130(w):
    busy(w)
    d = w.daemon()
    reply, conn = submit(d, T)
    d.tick(T)
    d.signal(conn, signal.SIGINT, T + 5)
    [ev] = conn.events("cancelled")
    assert ev["exit"] == 130
    [rec] = w.ledger()
    assert (rec["event"], rec["reason"]) == ("cancelled", "user")


def test_a_closed_terminal_while_waiting_cancels(w):
    busy(w)
    d = w.daemon()
    reply, conn = submit(d, T)
    d.tick(T)
    d.signal(conn, signal.SIGHUP, T + 5)
    assert conn.events("cancelled")[0]["exit"] == 128 + signal.SIGHUP
    assert w.ledger()[0]["reason"] == "signal"


def test_a_client_that_vanishes_takes_its_job_with_it(w):
    d = w.daemon()
    reply, conn = submit(d, T)
    d.tick(T)
    d.disconnected(conn, T + 5)
    assert w.runner.stops == [reply["job"]]
    w.runner.end(reply["job"], code="killed", status="TERM", t=T + 6)
    d.tick(T + 7)
    assert w.ledger()[0]["end_reason"] == "killed"


def test_a_signal_while_running_goes_to_every_process_of_the_job(w):
    d = w.daemon()
    reply, conn = submit(d, T)
    d.tick(T)
    d.signal(conn, signal.SIGINT, T + 5)
    assert w.runner.signals == [(reply["job"], signal.SIGINT)]
    assert reply["job"] in d.jobs


def test_a_detached_job_logs_to_the_home_folder_and_survives_its_client(w):
    d = w.daemon()
    reply, conn = submit(d, T, mode="detached")
    assert reply["log"] == f"/home/me/gpuq-logs/{reply['job']}.log"
    d.tick(T)
    d.disconnected(conn, T + 1)
    assert w.runner.stops == [] and w.runner.started[0][3] == "detached"


# -- kill ---------------------------------------------------------------------------

def test_kill_stops_your_running_job_and_cancels_your_queued_one(w):
    for c in (1, 2, 3):
        w.gpu_proc(100 + c, c, 1024, uid=1008)
    d = w.daemon()
    a, conn_a = submit(d, T)
    d.tick(T)
    b, conn_b = submit(d, T + 1)
    d.tick(T + 2)
    out = d.kill(FakeConn(), {"op": "kill", "mine": True}, T + 3)
    assert [r["job"] for r in out["results"]] == [b["job"], a["job"]]
    assert conn_b.events("cancelled")[0]["exit"] == 130
    assert w.runner.stops == [a["job"]]


def test_you_cannot_kill_someone_elses_job(w):
    d = w.daemon()
    reply, _ = submit(d, T, conn=as_user(1008))
    d.tick(T)
    out = d.kill(as_user(1009), {"op": "kill", "jobs": [reply["job"]]}, T + 1)
    assert out["results"][0]["message"].endswith("you can only kill your own jobs.")
    assert w.runner.stops == []
    assert d.kill(as_user(0), {"op": "kill", "jobs": [reply["job"]]}, T + 2)["results"][0]["ok"]


# -- fair share and promises ----------------------------------------------------------

def test_alice_is_promised_gpus_1_and_2_and_owner_waits(w):
    """GPU 1 frees while owner holds 0 and 2 and bob holds 3."""
    rec = lambda jid, user, card, hours: {"v": 2, "event": "end", "id": jid, "user": user,
                                          "gpus": [card], "started_at": iso(T - 30 * HOUR - hours * HOUR),
                                          "ended_at": iso(T - 30 * HOUR)}
    with open(w.store.root / "usage.jsonl", "w") as f:
        for r in (rec(1, "me", 0, 300), rec(2, "alice", 1, 120)):
            f.write(json.dumps(r) + "\n")
    d = w.daemon()
    d.jobs = {}
    for jid, card, end in ((11, 0, T + 34.8 * HOUR), (12, 2, T + 19.3 * HOUR)):
        d.jobs[jid] = running_job(jid, "me", ME, [card], end)
    d.jobs[13] = running_job(13, "bob", 1008, [3], T + 37.8 * HOUR)
    for jid, card in ((11, 0), (12, 2)):
        w.job_proc(400 + jid, jid, card, 100_000)
    w.job_proc(413, 13, 3, 100_000, uid=1008)
    for jid, job in d.jobs.items():
        w.runner.live[jid] = unit(job)
        w.store.save(job)
    alice, conn_a = submit(d, T - 3600, conn=as_user(1009), gpus=2)
    mine, conn_m = submit(d, T - 60)
    d.tick(T)
    assert w.runner.started == []
    q = conn_a.events("queued")[0]
    assert (q["kind"], q["cards"]) == ("promise", [1, 2])
    assert abs(q["t"] - (T + 19.3 * HOUR)) < 1
    m = conn_m.events("queued")[0]
    assert m["kind"] == "estimate" and m["cards"] == [0] and abs(m["t"] - (T + 34.8 * HOUR)) < 1
    text = d.why(FakeConn(), {"job": mine["job"]}, T + 1)["text"]
    assert "number 2 in line" in text and "GPU 1 is free but held for alice's job" in text


def iso(t):
    from ruqola.gpuq.daemon.jobs import iso as _iso
    return _iso(t)


def running_job(jid, user, uid, cards, deadline):
    return {"id": jid, "user": user, "uid": uid, "gid": uid, "owner": fake_identity(uid),
            "boot": "local-boot", "description": f"job {jid}", "invocation": f"inv-{jid}",
            "uuids": [f"GPU-{c}" for c in cards],
            "argv": ["python", "x.py"], "cwd": "/", "env": {}, "umask": 0o22, "limits": {},
            "gpus": len(cards), "mem_gb": None, "mode": "detached", "name": None, "notify": False,
            "devices": None, "time_h": None, "submitted": deadline - 48 * HOUR,
            "state": "running", "cards": cards, "started": deadline - 48 * HOUR,
            "deadline": deadline}


# -- mail and the deadline ----------------------------------------------------------

def test_a_job_that_waited_ten_minutes_gets_a_started_mail(w):
    busy(w)
    d = w.daemon()
    reply, _ = submit(d, T)
    d.tick(T)
    w.apps = [a for a in w.apps if a["gpu_uuid"] != "GPU-2"]
    w.write()
    d.tick(T + 11 * 60)
    assert [s for _, s, _ in w.mailer.sent] == [f"[gpuq] job {reply['job']} started on GPU(s) 2"]


def test_the_deadline_warning_goes_out_an_hour_before_and_systemd_is_backed_up(w):
    d = w.daemon()
    reply, _ = submit(d, T)
    d.tick(T)
    deadline = T + 48 * HOUR
    d.tick(deadline - WARN_BEFORE_S - 5)
    assert w.mailer.sent == []
    d.tick(deadline - WARN_BEFORE_S + 1)
    assert w.mailer.sent[0][1] == f"[gpuq] job {reply['job']}: 1 hour left"
    assert "GPUQ_DEADLINE" in w.mailer.sent[0][2]
    d.tick(deadline + 30)
    assert w.runner.stops == []              # RuntimeMaxSec's job, not ours, yet
    d.tick(deadline + 75)
    assert w.runner.stops == [reply["job"]]


def test_completion_mail_only_with_notify(w):
    d = w.daemon()
    a, _ = submit(d, T)
    b, _ = submit(d, T, notify=True)
    d.tick(T)
    for j in (a, b):
        w.runner.end(j["job"], t=T + 5)
    d.tick(T + 6)
    assert [s for _, s, _ in w.mailer.sent] == [f"[gpuq] job {b['job']} completed"]


# -- restarts -------------------------------------------------------------------------

def test_after_a_restart_an_attached_client_comes_back_for_its_job(w):
    d = w.daemon()
    reply, _ = submit(d, T)
    d.tick(T)
    d2 = w.daemon()
    d2.recover(T + 10)
    conn = FakeConn()
    back = d2.attach(conn, {"job": reply["job"]}, terminal(), T + 11)
    assert back["state"] == "running"
    w.runner.end(reply["job"], t=T + 20)
    d2.tick(T + 21)
    assert conn.events("ended")[0]["exit"] == 0


def test_a_waiting_attached_job_whose_client_never_comes_back_is_cancelled(w):
    busy(w)
    d = w.daemon()
    reply, _ = submit(d, T)
    d.tick(T)
    d2 = w.daemon()
    d2.recover(T + 10)
    d2.tick(T + 10 + REATTACH_S - 1)
    assert reply["job"] in d2.jobs
    d2.tick(T + 10 + REATTACH_S)
    assert reply["job"] not in d2.jobs and w.ledger()[0]["reason"] == "lost"


def test_a_job_that_ended_while_gpuqd_was_down_is_reported_to_its_returning_client(w):
    d = w.daemon()
    reply, _ = submit(d, T)
    d.tick(T)
    w.runner.end(reply["job"], status="2", result="exit-code", t=T + 5)
    d2 = w.daemon()
    d2.recover(T + 10)
    d2.tick(T + 10)
    back = d2.attach(FakeConn(), {"job": reply["job"]}, terminal(), T + 12)
    assert (back["state"], back["exit"]) == ("ended", 2)


# -- rule 4, reported only ------------------------------------------------------------

def test_external_process_is_reported_once_and_never_shares_its_card(w):
    w.gpu_proc(777, 1, 1, uid=ME)
    d = w.daemon()
    for t in (0, 30, 61, 91):
        d.step(T + t)
    assert not d.config(FakeConn(), {}, T + 92)["enforcing"]
    status = d.status(FakeConn(), {}, T + 92)
    assert status["untracked"][0]["pids"] == [777]
    assert 1 not in d.view.free


def test_a_refused_attached_submit_keeps_no_terminal_open(w):
    d = w.daemon()
    d.tick(T)
    before = len(os.listdir("/proc/self/fd"))
    for bad in ({"gpus": 5}, {"gpus": 0}, {"mem_gb": -1}, {"mem_gb": "x"}, {"devices": ["a"]}):
        reply, _ = submit(d, T, **bad)
        assert not reply["ok"]
    assert len(os.listdir("/proc/self/fd")) == before


def test_recorded_only_fields_are_bounded(w):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached", name="x" * 10_000, time_h="2")
    job = d.jobs[reply["job"]]
    assert len(job["name"]) == 200 and job["time_h"] == 2.0
    for devices in ("1,3", 3, [[1]]):
        reply, _ = submit(d, T, mode="detached", devices=devices)
        assert reply == {"ok": False, "error": "-g, -m, -t and --devices must be numbers"}


def test_user_signal_is_blocked_while_unit_is_deactivating(w):
    import signal as sig

    d = w.daemon()
    reply, conn = submit(d, T)
    jid = reply["job"]
    d.tick(T)
    w.runner.live[jid]["ActiveState"] = "deactivating"
    d.signal(conn, sig.SIGINT, T + 5)
    assert w.runner.signals == []
    w.runner.live[jid]["ActiveState"] = "active"
    d.signal(conn, sig.SIGINT, T + 6)
    assert w.runner.signals == [(jid, sig.SIGINT)]


def test_core_dumped_job_is_classified_as_failed(w):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    jid = reply["job"]
    d.tick(T)
    w.runner.end(jid, code="dumped", status="SEGV", result="core-dump", t=T + 10)
    d.tick(T + 11)
    rec = w.ledger()[0]
    assert rec["exit_code"] == 139
    assert rec["end_reason"] == "failed"


def test_backward_clock_step_still_dispatches_and_keeps_valid_history(w):
    from ruqola.gpuq.daemon.history import run_of

    d = w.daemon()
    r1, _ = submit(d, T, mode="detached")
    jid1 = r1["job"]
    d.tick(T)
    assert d.jobs[jid1]["state"] == "running"
    # Receipt arrives after a backward clock jump (t < started).
    w.runner.end(jid1, code="exited", status="0", result="success", t=T - 30)
    r2, _ = submit(d, T - 20, mode="detached")
    assert r2["ok"] is True
    # Backward tick must NOT suppress want_pass dispatch.
    d.tick(T - 15)
    assert r2["job"] in [s[0] for s in w.runner.started]
    rec = w.ledger()[0]
    assert run_of(rec) is not None


def test_max_share_reaps_pending_exit_receipt_before_evaluating_threshold(w):
    d = w.daemon()
    r1, _ = submit(d, T - 3600, mode="detached")
    jid1 = r1["job"]
    d.step(T - 3600)
    assert d.jobs[jid1]["state"] == "running"
    # Job actually exited 30 minutes ago, but receipt is still pending reap in queue.db.
    w.runner.end(jid1, code="exited", status="0", result="success", t=T - 1800)
    # Without reaping first, 1 full hour would exceed 0.75 card-h; after reaping it is ~0.50 card-h.
    r2, _ = submit(d, T, mode="detached", max_share=0.75)
    assert r2["ok"] is True
    assert jid1 not in d.jobs


def test_lost_job_synthetic_finish_is_capped_at_deadline(w):
    d = w.daemon()
    reply, _ = submit(d, T, mode="detached")
    d.tick(T)
    w.runner.live[reply["job"]] = False
    # Simulate a 10-day host outage past the 48h job deadline.
    outage_now = T + 10 * 24 * HOUR
    d.step(outage_now)
    d.step(outage_now + PASS_S)
    [rec] = w.ledger()
    assert rec["end_reason"] == "lost" and rec["synthetic"] is True
    assert rec["elapsed_hours"] == 48.0 and rec["gpu_hours"] == 48.0


def test_multi_card_promise_survives_transient_outside_gpu_occupation(w):
    d = w.daemon()
    d.jobs = {
        11: running_job(11, "me", ME, [0], T + 20 * HOUR),
        12: running_job(12, "me", ME, [1], T + 10 * HOUR),
        13: running_job(13, "bob", 1008, [2], T + 30 * HOUR),
    }
    for jid, card in ((11, 0), (12, 1)):
        w.job_proc(400 + jid, jid, card, 100_000)
    w.job_proc(413, 13, 2, 100_000, uid=1008)
    for jid, job in d.jobs.items():
        w.runner.live[jid] = unit(job)
        w.store.save(job)
    alice, _ = submit(d, T - 3600, conn=as_user(1009), gpus=2, mode="detached")
    d.step(T)
    assert d.promised == (str(alice["job"]),)

    # Transient outside GPU occupation occupies card 3 and blocks reservation calculation.
    w.gpu_proc(901, 3, 2048, uid=1008)
    w.gpu_proc(902, 0, 2048, uid=1008)
    w.gpu_proc(903, 1, 2048, uid=1008)
    w.gpu_proc(904, 2, 2048, uid=1008)
    d.step(T + 30)
    assert d.promised == (str(alice["job"]),)

    # Once alice's job is cancelled, the promise is cleared.
    d.kill(as_user(1009), {"jobs": [alice["job"]]}, T + 60)
    d.step(T + 61)
    assert d.promised == ()


def test_public_command_sanitizes_flags_inline_scripts_and_env_secrets(w):
    from ruqola.gpuq.daemon.jobs import command_text

    cases = [
        (["/home/u/venv/bin/python3", "-u", "/work/train.py", "--api-key", "sk-secret"], "python3 train.py"),
        (["python", "-m", "pkg.train", "--token=hf_secret"], "python -m pkg.train"),
        (["python", "-c", "import os; SECRET='sk-123'"], "python"),
        (["sh", "-c", "HF_TOKEN=hf_secret python train.py"], "sh"),
        (["env", "HF_TOKEN=hf_secret", "python3", "eval.py", "--key", "abc"], "python3 eval.py"),
        (["torchrun", "--standalone", "--nproc_per_node=2", "train.py", "--key", "x"], "torchrun train.py"),
        (["curl", "-H", "Authorization: Bearer secret", "https://u:p@host/x"], "curl"),
        (["curl", "https://u:p@host/x"], "curl"),
    ]
    for argv, expected in cases:
        got = command_text({"argv": argv, "name": "fallback"})
        assert got == expected
        assert "secret" not in got.lower()

    d = w.daemon()
    reply, _ = submit(
        d, T, argv=["python3", "train.py", "--wandb-key", "super-secret-token"], mode="detached"
    )
    d.tick(T)
    jid = reply["job"]
    # Private queue.db retains full argv; public status and ledger never leak flags/tokens.
    assert w.store.get(jid)["argv"] == ["python3", "train.py", "--wandb-key", "super-secret-token"]
    st = d.status(FakeConn(), {}, T + 1)
    assert st["running"][0]["command"] == "python3 train.py"
    w.runner.end(jid, t=T + 60)
    d.tick(T + 61)
    [rec] = w.ledger()
    assert rec["command"] == "python3 train.py"
    assert "super-secret-token" not in json.dumps(rec)


def test_gpuqd_pause_sends_rate_limited_admin_alert_and_resets_on_recovery(w):
    from ruqola.gpuq.daemon.daemon import Daemon

    # Default Daemon wires mailer and host into Stopper.
    d_default = Daemon(w.store, w.runner, w.mailer, host="wsserver1")
    assert d_default.stopper.mailer is w.mailer
    assert d_default.stopper.host == "wsserver1"

    d = w.daemon()
    d.nvsmi = "/nonexistent/nvidia-smi"
    # Transient pause < 300s must not alert admin.
    d.step(T)
    d.step(T + 240)
    assert w.mailer.admin_sent == []

    # Persisting >= 300s sends 1 admin alert, throttled for 6h.
    d.step(T + 300)
    assert len(w.mailer.admin_sent) == 1
    assert w.mailer.admin_sent[0][0] == "[ruqola] gpuqd dispatch paused on wsserver1"
    d.step(T + 300 + 3600)
    assert len(w.mailer.admin_sent) == 1
    d.step(T + 300 + 6 * HOUR)
    assert len(w.mailer.admin_sent) == 2

    # Healthy pass resets alert state; a subsequent >= 5 min pause alerts again immediately.
    from conftest import FAKE_NVSMI

    d.nvsmi = str(FAKE_NVSMI)
    d.step(T + 300 + 7 * HOUR)
    assert not d.view.error
    d.nvsmi = "/nonexistent/nvidia-smi"
    d.step(T + 300 + 8 * HOUR)
    d.step(T + 300 + 8 * HOUR + 300)
    assert len(w.mailer.admin_sent) == 3
