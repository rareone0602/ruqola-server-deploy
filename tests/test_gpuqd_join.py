"""--devices: adding a job to a card your own job is running on.
It skips the line, waits only for room on that card, and ends when your
hold on the card does."""
import json

from ruqola.gpuq.daemon import explain
from ruqola.gpuq.scheduler.model import HOUR

from daemon_world import unit, H200_MB, T, FakeConn, submit
from test_gpuqd_daemon import ME, as_user, iso, running_job, w  # noqa: F401  (fixture)


def hold(w, d, jid, user, uid, card, deadline, used_gb=60):
    """A job of `user` already running on `card`, using `used_gb` of it."""
    d.jobs[jid] = running_job(jid, user, uid, [card], deadline)
    w.runner.live[jid] = unit(d.jobs[jid])
    w.store.save(d.jobs[jid])
    w.job_proc(400 + jid, jid, card, int(used_gb * 1024), uid=uid)


def test_it_starts_at_once_on_your_card_even_when_that_card_is_promised_to_someone_ahead(w):
    """The case that broke "you own your card": your card frees first, someone
    ahead of you in fair-share is promised it, and a 48-h stack would run into
    that promise. A job joining your card ends with your hold, so it fits."""
    with open(w.store.root / "usage.jsonl", "w") as f:
        f.write(json.dumps({"v": 2, "event": "end", "id": 1, "user": "me", "gpus": [0],
                            "started_at": iso(T - 200 * HOUR), "ended_at": iso(T - 100 * HOUR)})
                + "\n")
    d = w.daemon()
    hold(w, d, 11, "me", ME, 0, T + 8 * HOUR)                  # mine: the first to free
    for jid, card in ((12, 1), (13, 2), (14, 3)):
        hold(w, d, jid, "bob", 1008, card, T + 30 * HOUR)
    _, alice = submit(d, T - 60, conn=as_user(1009))
    plain, plain_conn = submit(d, T - 30, mem_gb=4)             # -m alone: may run 48 h
    join, join_conn = submit(d, T, devices=[0], mem_gb=4)
    d.tick(T)
    assert [(s[0], s[1]) for s in w.runner.started] == [(join["job"], [0])]
    [ev] = join_conn.events("started")
    assert ev["joined"] and ev["deadline"] == T + 8 * HOUR
    assert d.jobs[join["job"]]["deadline"] == T + 8 * HOUR
    assert plain_conn.events("queued") and plain["job"] not in [s[0] for s in w.runner.started]
    q = alice.events("queued")[0]                               # alice's place is untouched
    assert q["cards"] == [0] and abs(q["t"] - (T + 8 * HOUR)) < 1
    status = d.status(FakeConn(), {}, T + 6)
    assert [x["t"] for x in status["queue"] if x["user"] == "alice"] == [T + 8 * HOUR]


def test_a_card_you_have_no_job_on_is_refused_with_what_to_use_instead(w):
    d = w.daemon()
    reply, _ = submit(d, T, devices=[1])
    assert not reply["ok"] and "You have no job running now." in reply["error"]
    hold(w, d, 11, "me", ME, 0, T + 8 * HOUR)
    hold(w, d, 12, "bob", 1008, 1, T + 8 * HOUR)
    for devices in ([1], [2], [0, 2]):                          # someone else's, free, mixed
        reply, _ = submit(d, T, devices=devices)
        assert not reply["ok"]
        assert "--devices adds a job to a card one of your jobs is already running on" in reply["error"]
        assert "Your jobs are running on GPU 0." in reply["error"]
        assert "-g N asks for N cards" in reply["error"]
    reply, _ = submit(d, T, devices=[0], gpus=2)
    assert reply == {"ok": False, "error": "--devices 0 is 1 card(s), but -g says 2."}
    reply, _ = submit(d, T, devices=[0, 0])                    # the same card twice is one
    assert reply["ok"] and d.jobs[reply["job"]]["gpus"] == 1
    assert d.jobs[reply["job"]]["devices"] == [0]


def test_it_waits_only_for_room_on_its_own_card_never_for_another(w):
    d = w.daemon()
    hold(w, d, 11, "me", ME, 0, T + 8 * HOUR, used_gb=135)
    reply, conn = submit(d, T, devices=[0], mem_gb=10)
    d.tick(T)
    assert w.runner.started == []                               # cards 1-3 are free, unused
    [q] = conn.events("queued")
    assert (q["kind"], q["cards"], q["need_gb"]) == ("room", [0], 10.0)
    assert 5 < q["free_gb"] < 6
    s = d.status(FakeConn(), {}, T + 6)
    assert s["queue"] == [] and s["joining"][0]["job"] == reply["job"]
    assert s["joining"][0]["until"] == T + 8 * HOUR
    text = d.why(FakeConn(), {"job": reply["job"]}, T + 6)["text"]
    assert "does not wait in line" in text and "It needs 10 GB free there (-m 10)" in text
    w.apps[0]["used_memory_mb"] = 100 * 1024                    # the training frees some
    w.write()
    d.tick(T + 60)
    assert [(s[0], s[1]) for s in w.runner.started] == [(reply["job"], [0])]


def test_without_m_it_still_needs_2_gb_free(w):
    d = w.daemon()
    hold(w, d, 11, "me", ME, 0, T + 8 * HOUR, used_gb=H200_MB / 1024 - 1.5)
    reply, conn = submit(d, T, devices=[0])
    d.tick(T)
    assert w.runner.started == [] and conn.events("queued")[0]["need_gb"] == 2.0


def test_it_is_cancelled_if_your_jobs_on_that_card_end_before_there_is_room(w):
    d = w.daemon()
    hold(w, d, 11, "me", ME, 0, T + 8 * HOUR, used_gb=135)
    attached, conn = submit(d, T, devices=[0], mem_gb=10)
    detached, _ = submit(d, T, devices=[0], mem_gb=10, mode="detached")
    d.tick(T)
    w.runner.end(11, t=T + 50)
    d.tick(T + 60)
    assert w.runner.started == [] and d.jobs == {}
    [ev] = conn.events("cancelled")
    assert ev["reason"] == "released" and "submit it again without --devices" in ev["message"]
    recs = {r["id"]: r for r in w.ledger() if r["event"] == "cancelled"}
    assert recs[attached["job"]]["reason"] == recs[detached["job"]]["reason"] == "released"
    assert [s for _, s, _ in w.mailer.sent] == [f"[gpuq] job {detached['job']} cancelled"]


def test_stacking_on_a_stack_never_keeps_the_card_past_the_first_hold(w):
    d = w.daemon()
    hold(w, d, 11, "me", ME, 0, T + 8 * HOUR)
    first, _ = submit(d, T, devices=[0], mem_gb=4)
    d.tick(T)
    w.runner.end(11, t=T + 3600)
    w.apps.clear()
    w.write()                                # the training ends early
    d.tick(T + 3601)
    second, _ = submit(d, T + 3700, devices=[0], mem_gb=4)     # the card is still mine
    d.tick(T + 3700)
    assert [s[0] for s in w.runner.started] == [first["job"], second["job"]]
    assert d.jobs[second["job"]]["deadline"] == T + 8 * HOUR


def test_its_mail_and_why_say_when_it_must_end_and_why(w):
    d = w.daemon()
    hold(w, d, 11, "me", ME, 0, T + 8 * HOUR)
    reply, _ = submit(d, T, devices=[0], mem_gb=4)
    d.tick(T)
    job = d.jobs[reply["job"]]
    assert "it ends when your hold on them does" in explain.deadline_mail(job, "h")
    assert "may run until your hold on them ends" in explain.started_mail(job, "h")
    assert "must end when that hold does" in d.why(FakeConn(), {"job": reply["job"]}, T + 6)["text"]
    w.runner.end(reply["job"], t=T + 600)
    d.tick(T + 601)
    rec = [r for r in w.ledger() if r["id"] == reply["job"]][0]
    assert rec["devices"] == [0] and rec["max_time_hours"] == 8.0
