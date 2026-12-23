"""End-to-end tests for the gpuq CLI against a live gpuqd socket loop.

Jobs execute as child processes via launch.py and exithook.py (LocalRunner)
without systemd.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import pytest

from conftest import FAKE_NVSMI
from daemon_world import HOST, MINORS, LocalRunner, World
from ruqola.gpuq.cli.common import printable
from ruqola.gpuq.cli.main import HANDLERS, main
from ruqola.gpuq.daemon import protocol, server
from ruqola.gpuq.daemon.daemon import Daemon
from ruqola.gpuq.daemon.server import serve

GPUQ = Path(__file__).resolve().parent.parent
Pw = namedtuple("Pw", "pw_name pw_uid pw_gid pw_dir")


class Host:
    """gpuqd socket loop on a background thread with restart support."""

    def __init__(self, tmp_path, monkeypatch):
        self.world = World(tmp_path, monkeypatch)
        self.home = tmp_path / "home"
        self.home.mkdir()
        monkeypatch.setattr(
            "pwd.getpwuid",
            lambda uid: Pw("me", uid, os.getgid(), str(self.home)),
        )
        self.runner = LocalRunner(self.world.store)
        self.sock = tmp_path / "gpuqd.sock"
        self.tmp = tmp_path
        self.env = dict(
            os.environ,
            PYTHONPATH=str(GPUQ),
            GPUQ_SOCKET=str(self.sock),
            GPUQD_STATE_DIR=str(self.world.store.root),
            FOO="bar",
            USER="me",
        )
        self.thread = None

    def start(self):
        w = self.world
        self.daemon = Daemon(
            w.store,
            self.runner,
            w.mailer,
            host=HOST,
            nvsmi=str(FAKE_NVSMI),
            proc=str(w.proc),
            minors=lambda: MINORS,
            log=w.lines.append,
        )
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=serve,
            args=(self.daemon,),
            daemon=True,
            kwargs={"path": str(self.sock), "stop": self.stop_event},
        )
        self.sock.unlink(missing_ok=True)
        self.thread.start()
        until(self.sock.exists)

    def stop(self):
        self.stop_event.set()
        self.thread.join(5)
        self.sock.unlink(missing_ok=True)

    def restart(self, down_s=0.0):
        self.stop()
        time.sleep(down_s)
        self.start()


@pytest.fixture
def host(tmp_path, monkeypatch):
    h = Host(tmp_path, monkeypatch)
    h.start()
    yield h
    h.stop()
    for proc in h.runner.procs.values():
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    h.world.store.close()


def gpuq(host, *args, **kw):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from ruqola.gpuq.cli.main import main; sys.exit(main())",
            *args,
        ],
        env=host.env,
        cwd=host.tmp,
        capture_output=True,
        text=True,
        timeout=kw.pop("timeout", 60),
        **kw,
    )


def gpuq_bg(host, *args):
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from ruqola.gpuq.cli.main import main; sys.exit(main())",
            *args,
        ],
        env=host.env,
        cwd=host.tmp,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def until(cond, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_cli_exposes_only_seven_core_subcommands(capsys):
    assert set(HANDLERS) == {"submit", "shell", "status", "why", "share", "history", "kill"}
    assert main([]) == 2
    captured = capsys.readouterr()
    assert "{submit,shell,status,why,share,history,kill}" in captured.err


def test_shell_requires_a_terminal(host):
    r = gpuq(host, "shell")
    assert r.returncode == 1
    assert "gpuq shell needs a terminal" in r.stderr


@pytest.mark.parametrize(
    "argv",
    [
        ("audit",),
        ("audit", "--enforce", "--quiet"),
        ("quota",),
        ("quota", "--report", "--weeks", "4"),
        ("config",),
        ("config", "--show"),
        ("submit", "-t", "2", "--", "true"),
        ("submit", "--time", "2", "--", "true"),
        ("submit", "--queue", "--", "true"),
        ("submit", "--notify=x@y.z", "--", "true"),
        ("share", "--report"),
        ("share", "--weeks", "4"),
        ("kill", "--job-id", "1"),
    ],
)
def test_retired_commands_and_flags_are_refused_with_exit_2(host, argv):
    r = gpuq(host, *argv)
    assert r.returncode == 2, (argv, r.stdout, r.stderr)


def test_submit_runs_the_command_on_your_terminal_and_returns_its_exit_code(host):
    r = gpuq(host, "submit", "--", "sh", "-c", "echo hello; echo oops >&2; exit 3")
    assert r.returncode == 3
    assert r.stdout == "hello\n"
    assert "oops" in r.stderr and "starting on GPU(s)" in r.stderr
    assert "failed: ran" in r.stderr and "(exit 3)" in r.stderr


def test_the_job_has_your_environment_and_folder_and_its_cards_from_0(host):
    r = gpuq(
        host,
        "submit",
        "-g",
        "2",
        "--",
        "sh",
        "-c",
        'echo "$FOO $CUDA_VISIBLE_DEVICES $GPUQ_JOB_ID"; pwd',
    )
    foo, cvd, jid = r.stdout.splitlines()[0].split()
    assert (foo, cvd) == ("bar", "0,1") and jid.isdigit()
    assert r.stdout.splitlines()[1] == str(host.tmp)


def test_arguments_reach_the_job_exactly(host):
    r = gpuq(
        host,
        "submit",
        "--",
        sys.executable,
        "-c",
        "import sys; print(sys.argv[1:])",
        "a b",
        "$HOME",
        "*",
        "",
    )
    assert r.stdout.strip() == "['a b', '$HOME', '*', '']"


def test_command_string_is_split_like_a_shell_would(host):
    r = gpuq(host, "submit", "--command", "printf '%s|' 'a b' c")
    assert r.stdout == "a b|c|"


def test_submit_notify_boolean_flag_emails_on_completion(host):
    r = gpuq(
        host,
        "submit",
        "-g",
        "2",
        "--notify",
        "-m",
        "20",
        "--name",
        "notified",
        "--",
        "sh",
        "-c",
        'echo "$CUDA_VISIBLE_DEVICES"',
    )
    assert r.returncode == 0 and r.stdout == "0,1\n"
    assert len(host.world.mailer.sent) == 1
    user, subject, _ = host.world.mailer.sent[0]
    assert user == "me" and "completed" in subject

    r_quiet = gpuq(host, "submit", "--", "true")
    assert r_quiet.returncode == 0
    assert len(host.world.mailer.sent) == 1


def test_submit_max_share_allows_below_threshold_and_atomically_refuses_at_or_above(host):
    now = time.time()
    prior_run = {
        "v": 2,
        "event": "end",
        "id": 99,
        "user": "me",
        "gpus": [0, 1],
        "started_at": datetime.fromtimestamp(now - 10 * 3600).isoformat(timespec="seconds"),
        "ended_at": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
    }
    (host.world.store.root / "usage-prior.jsonl").write_text(json.dumps(prior_run) + "\n")
    host.restart()

    share_res = gpuq(host, "share", "--json")
    assert share_res.returncode == 0, share_res.stderr
    used = json.loads(share_res.stdout)["usage"][0]["card_hours"]
    assert used > 15.0

    refused = gpuq(host, "submit", "--max-share", "10", "--", "echo", "should-not-run")
    assert refused.returncode == 75
    assert refused.stdout == ""
    assert "--max-share" in refused.stderr
    assert host.daemon.jobs == {}
    assert host.world.ledger() == []

    refused_detached = gpuq(host, "submit", "--detach", "--max-share", "10", "--", "true")
    assert refused_detached.returncode == 75
    assert refused_detached.stdout == ""
    assert host.daemon.jobs == {}
    assert host.world.ledger() == []

    invalid = gpuq(host, "submit", "--max-share", "0", "--", "true")
    assert invalid.returncode == 1
    assert "--max-share" in invalid.stderr
    assert host.daemon.jobs == {}

    allowed = gpuq(host, "submit", "--max-share", str(used + 10), "--", "echo", "allowed")
    assert allowed.returncode == 0, allowed.stderr
    assert allowed.stdout == "allowed\n"
    assert len(host.world.ledger()) == 1


def test_devices_adds_a_job_to_your_own_card_and_refuses_any_other(host):
    r = gpuq(host, "submit", "--devices", "1,3", "--", "true")
    assert r.returncode != 0
    assert "--devices 1,3: you have no job running on GPU 1,3" in r.stderr
    first = gpuq(host, "submit", "--detach", "--", "sleep", "30")
    jid = first.stdout.strip()
    until(lambda: host.daemon.jobs.get(int(jid), {}).get("state") == "running")
    card = host.daemon.jobs[int(jid)]["cards"][0]
    r = gpuq(
        host,
        "submit",
        "--devices",
        str(card),
        "-m",
        "1",
        "--",
        "sh",
        "-c",
        'echo "$CUDA_VISIBLE_DEVICES $GPUQ_GPUS"',
    )
    assert r.returncode == 0 and r.stdout == f"0 {card}\n"
    assert "beside your job(s) there. It must end by" in r.stderr


def test_a_missing_command_is_exit_127_like_a_shell(host):
    r = gpuq(host, "submit", "--", "no-such-command-xyz")
    assert r.returncode == 127 and "command not found" in r.stderr


def test_ctrl_c_reaches_the_running_job(host):
    p = gpuq_bg(host, "submit", "--", "sleep", "30")
    until(lambda: host.runner.procs)
    until(
        lambda: any(
            Path(f"/proc/{q.pid}/comm").read_text().strip() == "sleep"
            for q in host.runner.procs.values()
        )
    )
    p.send_signal(signal.SIGINT)
    _out, err = p.communicate(timeout=20)
    assert p.returncode == 130, err


def test_a_killed_client_takes_its_job_with_it(host):
    p = gpuq_bg(host, "submit", "--", "sleep", "30")
    until(lambda: host.runner.procs)
    job = next(iter(host.runner.procs.values()))
    p.kill()
    until(lambda: job.poll() is not None)
    until(lambda: host.world.ledger())
    assert host.world.ledger()[0]["end_reason"] == "killed"


def test_waiting_then_ctrl_c_cancels(host):
    for c in range(4):
        host.world.gpu_proc(100 + c, c, 1024, uid=1008)
    p = gpuq_bg(host, "submit", "--", "true")
    until(lambda: host.daemon.jobs)
    time.sleep(1.5)  # Allow the initial scheduling pass to report queued placement.
    p.send_signal(signal.SIGINT)
    _out, err = p.communicate(timeout=20)
    assert p.returncode == 130
    assert "queued: needs 1 card(s), 0 free" in err and "cancelled while queued" in err
    assert host.world.ledger()[0]["event"] == "cancelled"


def test_detach_returns_at_once_and_logs_to_your_home(host):
    r = gpuq(host, "submit", "--detach", "--", "sh", "-c", "echo to-the-log")
    jid = r.stdout.strip()
    assert r.returncode == 0 and jid.isdigit()
    log = host.home / "gpuq-logs" / f"{jid}.log"
    until(lambda: log.exists() and log.read_text() == "to-the-log\n")


def test_status_why_share_history_kill(host):
    for c in range(1, 4):
        host.world.gpu_proc(100 + c, c, 1024, uid=1008)
    a = gpuq_bg(host, "submit", "--name", "first", "--", "sleep", "30")
    until(lambda: host.runner.procs)
    b = gpuq_bg(host, "submit", "--", "true")
    until(lambda: len(host.daemon.jobs) == 2)
    queued = next(j for j in host.daemon.jobs.values() if j["state"] == "queued")["id"]

    s = gpuq(host, "status")
    assert s.returncode == 0, s.stderr
    assert "running (1)" in s.stdout and "first: sleep 30" in s.stdout
    assert "queue, in the order cards go out (1)" in s.stdout and str(queued) in s.stdout, s.stdout
    assert "GPU use outside gpuq" in s.stdout

    why = gpuq(host, "why", str(queued))
    assert why.returncode == 0 and "number 1 in line" in why.stdout

    share = gpuq(host, "share")
    assert share.returncode == 0
    assert "Recent use" in share.stdout and f"job {queued} is number 1" in share.stdout

    k = gpuq(host, "kill", "--mine")
    assert k.returncode == 0 and f"cancelled queued job {queued}" in k.stdout
    a.communicate(timeout=20)
    b.communicate(timeout=20)
    assert (a.returncode, b.returncode) == (143, 130)

    h = gpuq(host, "history", "--events")
    assert h.returncode == 0
    assert "killed" in h.stdout and "cancelled (user)" in h.stdout


def test_status_json_and_share_json_emit_valid_payloads(host):
    for c in range(1, 4):
        host.world.gpu_proc(100 + c, c, 1024, uid=1008)
    a = gpuq_bg(host, "submit", "--name", "first", "--", "sleep", "30")
    until(lambda: host.runner.procs)
    b = gpuq_bg(host, "submit", "--", "true")
    until(lambda: len(host.daemon.jobs) == 2)
    queued = next(j for j in host.daemon.jobs.values() if j["state"] == "queued")["id"]

    try:
        s = gpuq(host, "status", "--json")
        assert s.returncode == 0, s.stderr
        assert s.stderr == ""
        status_data = json.loads(s.stdout)
        assert status_data["ok"] is True
        assert status_data["host"] == HOST
        assert status_data["driver"] is True
        assert isinstance(status_data["enforcing"], bool)
        assert len(status_data["cards"]) == 4
        assert len(status_data["running"]) == 1
        assert status_data["running"][0]["name"] == "first"
        assert len(status_data["queue"]) == 1
        assert status_data["queue"][0]["job"] == queued
        assert len(status_data["untracked"]) == 3

        sh = gpuq(host, "share", "--json")
        assert sh.returncode == 0, sh.stderr
        assert sh.stderr == ""
        share_data = json.loads(sh.stdout)
        assert share_data["ok"] is True
        assert share_data["you"] == "me"
        assert share_data["half_life_days"] == 7
        assert len(share_data["usage"]) == 1
        assert share_data["usage"][0]["user"] == "me"
        assert len(share_data["places"]) == 1
        assert share_data["places"][0]["job"] == queued
        assert share_data["places"][0]["place"] == 1
    finally:
        gpuq(host, "kill", "--mine")
        a.communicate(timeout=20)
        b.communicate(timeout=20)


def test_printable_keeps_text_and_defuses_control_characters():
    assert printable("訓練 run-1 (β=0.5)") == "訓練 run-1 (β=0.5)"
    assert printable("a\tb\nc\rd\x1b[2Je\u202ef\x07") == "a b c d?[2Je?f?"


def test_names_and_commands_cannot_put_control_characters_on_others_terminals(host):
    for c in range(1, 4):
        host.world.gpu_proc(100 + c, c, 1024, uid=1008)
    evil = "x\x1b[2J\rroot\u202e"
    a = gpuq_bg(host, "submit", "--name", evil, "--", "sh", "-c", "sleep 30 # \x1b[31m")
    until(lambda: host.runner.procs)
    b = gpuq_bg(host, "submit", "--name", evil, "--", "true")
    until(lambda: len(host.daemon.jobs) == 2)
    s = gpuq(host, "status")
    assert s.returncode == 0, s.stderr
    assert "x?[2J root?: sh" in s.stdout
    assert "[31m" not in s.stdout
    assert "card-h  x?[2J root?" in s.stdout
    gpuq(host, "kill", "--mine")
    a.communicate(timeout=20)
    b.communicate(timeout=20)
    with open(host.world.store.root / "usage.jsonl", "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "v": 2,
                    "event": "end",
                    "id": 7,
                    "user": "m\x1b[1Amallory",
                    "name": "n\r",
                    "command": "c",
                    "gpus": [0],
                    "exit_code": 0,
                    "ended_at": "2026-10-01T10:00:00",
                    "end_reason": "done\x1b[0m",
                    "elapsed_hours": 1.0,
                    "gpu_hours": 1.0,
                }
            )
            + "\n"
        )
    h = gpuq(host, "history", "--all", "--events")
    assert h.returncode == 0, h.stderr
    assert "m?[1Amallory" in h.stdout and "done?[0m" in h.stdout and "x?[2J root?" in h.stdout
    for out in (s.stdout, h.stdout):
        assert not any(c in out for c in "\x1b\r\u202e")


def test_a_clear_message_when_gpuqd_is_not_running(host):
    host.env.update(GPUQ_SOCKET=str(host.tmp / "nothing.sock"), GPUQ_CONNECT_FOR_S="1")
    r = gpuq(host, "status")
    assert r.returncode == 1 and "cannot reach gpuqd" in r.stderr
    r = gpuq(host, "submit", "--", "true")
    assert r.returncode == 1 and "cannot reach gpuqd" in r.stderr


def test_kill_needs_a_job_or_mine(host):
    r = gpuq(host, "kill")
    assert r.returncode == 1 and "provide a job ID" in r.stderr


def test_an_attached_client_rides_through_a_gpuqd_restart(host):
    p = gpuq_bg(host, "submit", "--", "sh", "-c", "sleep 4; echo done; exit 4")
    until(lambda: host.runner.procs)
    host.restart(down_s=1.0)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 4, err
    assert out == "done\n" and "reconnected; job" in err
    assert host.world.ledger()[0]["exit_code"] == 4


def test_ctrl_c_interrupts_reconnect_loop_immediately(host):
    p = gpuq_bg(host, "submit", "--", "sleep", "30")
    try:
        until(lambda: host.runner.procs)
        host.stop()
        assert p.stderr is not None
        lines = []
        while True:
            line = p.stderr.readline()
            assert line, lines
            lines.append(line)
            if "reconnecting" in line:
                break
        t0 = time.monotonic()
        p.send_signal(signal.SIGINT)
        rc = p.wait(timeout=5)
        assert rc == 130, "".join(lines)
        assert time.monotonic() - t0 < 5.0
    finally:
        if p.stdout is not None:
            p.stdout.close()
        if p.stderr is not None:
            p.stderr.close()


def test_broken_pipe_exits_cleanly_without_traceback(host):
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from ruqola.gpuq.cli.main import main; sys.exit(main())",
                "status",
            ],
            env=host.env,
            cwd=host.tmp,
            stdout=write_fd,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
            check=False,
        )
    finally:
        os.close(write_fd)
    assert proc.returncode == 141, proc.stderr
    assert proc.stderr == ""


def test_a_command_waits_out_a_short_gpuqd_restart(host):
    host.stop()
    p = gpuq_bg(host, "status")
    time.sleep(1.5)
    host.start()
    out, err = p.communicate(timeout=30)
    assert p.returncode == 0 and f"GPU queue on {HOST}" in out, err


def test_unavailable_driver_is_an_error_for_share(host):
    host.world.nv.write_text("{}")
    for args in (("share",), ("share", "--json")):
        r = gpuq(host, *args)
        assert r.returncode == 1 and "share unavailable" in r.stderr
        assert not r.stdout


def test_client_limit_is_per_uid_and_released_on_close(host, monkeypatch):
    monkeypatch.setattr(server, "MAX_PER_UID", 1)
    with protocol.connect(str(host.sock), 5) as first:
        with protocol.connect(str(host.sock), 5) as second:
            assert "too many" in protocol.reply(second)["error"]
        protocol.send(first, {"op": "config"})
        assert protocol.reply(first)["ok"]
    assert gpuq(host, "status").returncode == 0


def test_malformed_request_does_not_kill_the_loop(host):
    for msg in (
        {"op": "kill", "jobs": 7},
        {"op": "share", "user": ["bad"]},
        {"op": "kill", "mine": "false"},
        {"op": "why", "job": {}},
        {"op": "submit", "mem_gb": float("inf")},
    ):
        assert not protocol.call(msg, str(host.sock))["ok"]
    assert gpuq(host, "status").returncode == 0


def test_isolated_bin_launchers_execute_without_pythonpath():
    repo_root = Path(__file__).resolve().parents[1]
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    for name in ("gpuq", "ruqola-admin"):
        proc = subprocess.run(
            [str(repo_root / "bin" / name), "--help"],
            capture_output=True,
            text=True,
            env=clean_env,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert name in proc.stdout
