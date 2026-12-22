"""Enforcement is opt-in, and every signal needs fresh ownership evidence."""
import os
import signal
from dataclasses import replace

import pytest

from ruqola.gpuq.daemon import stopper
from ruqola.gpuq.daemon.nvsmi import Card, GpuProc
from ruqola.gpuq.daemon.procinfo import ProcInfo
from ruqola.gpuq.daemon.stopper import Stopper

INFO = ProcInfo(42, 1004, 1, 42, 1234, "/user.slice/user-1004.slice/session-1.scope")
CARDS = {0: Card(0, "GPU-1", 1024, 8)}


@pytest.fixture
def watch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(stopper, "username", lambda uid: "me")
    monkeypatch.setattr(stopper, "read_cards", lambda _: CARDS)
    monkeypatch.setattr(stopper, "read_procs", lambda *_: [GpuProc(42, 0, 8)])
    monkeypatch.setattr(stopper, "read_proc", lambda pid: INFO)
    monkeypatch.setattr(os, "pidfd_open", lambda pid: os.open(os.devnull, os.O_RDONLY))
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: calls.append(sig))
    s = Stopper(tmp_path)

    def see(t, info=INFO, proc="/proc"):
        s.observe(t, {(info, 0): 8} if info else {}, CARDS, proc, None, lambda _: None)
        return calls

    return see


def test_default_is_report_only_and_enrollment_starts_a_fresh_grace(watch, tmp_path):
    watch(0)
    assert watch(60) == []
    (tmp_path / "enforce-users").write_text("me")
    assert watch(61) == watch(120) == []
    assert watch(121) == [signal.SIGTERM]
    (tmp_path / "report-only").touch()
    assert watch(140) == [signal.SIGTERM]


def test_escalation_requires_continuous_observation(watch, tmp_path):
    (tmp_path / "enforce-users").write_text("me")
    watch(0)
    watch(30, None)
    assert watch(60) == []
    assert watch(120) == [signal.SIGTERM]
    assert watch(129) == [signal.SIGTERM]
    assert watch(130) == [signal.SIGTERM, signal.SIGKILL]


@pytest.mark.parametrize("change", ["start", "uid", "cgroup", "gpu", "missing", "driver"])
def test_disagreement_after_pin_prevents_signals_and_closes_fd(watch, tmp_path, monkeypatch, change):
    (tmp_path / "enforce-users").write_text("me")
    watch(0)
    if change == "driver":
        monkeypatch.setattr(stopper, "read_cards", lambda _: None)
    elif change in ("missing", "gpu"):
        monkeypatch.setattr(stopper, "read_procs", lambda *_: [] if change == "missing" else [GpuProc(42, 1, 8)])
    else:
        new = replace(INFO, **{change: "/other" if change == "cgroup" else 99})
        monkeypatch.setattr(stopper, "read_proc", lambda _: new)
    before = len(os.listdir("/proc/self/fd"))
    assert watch(60) == []
    assert len(os.listdir("/proc/self/fd")) == before


def test_service_and_fake_proc_are_never_signalled(watch, tmp_path):
    (tmp_path / "enforce-users").write_text("me")
    for t in (0, 90):
        assert watch(t, replace(INFO, cgroup="/system.slice/foo.service")) == []
        assert watch(t, proc="/fake") == []


def test_respawning_pids_for_same_user_and_card_preserve_violation_clock(tmp_path, monkeypatch):
    calls = []
    p1 = ProcInfo(42, 1004, 1, 42, 100, "/user.slice/user-1004.slice/session-1.scope")
    p2 = ProcInfo(43, 1004, 1, 43, 200, "/user.slice/user-1004.slice/session-1.scope")
    p3 = ProcInfo(44, 1004, 1, 44, 300, "/user.slice/user-1004.slice/session-1.scope")
    current = {"info": p1}

    monkeypatch.setattr(stopper, "username", lambda uid: "me")
    monkeypatch.setattr(stopper, "read_cards", lambda _: CARDS)
    monkeypatch.setattr(stopper, "read_procs", lambda *_: [GpuProc(current["info"].pid, 0, 8)])
    monkeypatch.setattr(stopper, "read_proc", lambda pid: current["info"] if pid == current["info"].pid else None)
    monkeypatch.setattr(os, "pidfd_open", lambda pid: os.open(os.devnull, os.O_RDONLY))
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: calls.append((current["info"].pid, sig)))

    (tmp_path / "enforce-users").write_text("me")
    s = Stopper(tmp_path)
    s.observe(0, {(p1, 0): 8}, CARDS, "/proc", None, lambda _: None)
    current["info"] = p2
    s.observe(35, {(p2, 0): 8}, CARDS, "/proc", None, lambda _: None)
    assert calls == []
    current["info"] = p3
    s.observe(61, {(p3, 0): 8}, CARDS, "/proc", None, lambda _: None)
    assert calls == [(44, signal.SIGTERM)]


def test_real_pidfd_rechecks_the_child_and_stops_only_that_process(tmp_path, monkeypatch):
    import subprocess
    from ruqola.gpuq.daemon.procinfo import read_proc

    s = Stopper(tmp_path)
    (tmp_path / "enforce-users").write_text("me")
    monkeypatch.setattr(stopper, "username", lambda uid: "me")
    monkeypatch.setattr(stopper, "read_cards", lambda _: CARDS)
    with subprocess.Popen(["sleep", "15"]) as child:
        try:
            info = read_proc(child.pid)
            monkeypatch.setattr(stopper, "read_procs", lambda *_: [GpuProc(child.pid, 0, 8)])
            stale = replace(info, start=info.start + 1)
            assert not s._signal(stale, 0, "GPU-1", "me", signal.SIGTERM, None)
            assert child.poll() is None
            assert s._signal(info, 0, "GPU-1", "me", signal.SIGTERM, None)
            assert child.wait(timeout=5) == -signal.SIGTERM
        finally:
            if child.poll() is None:
                child.kill()


def test_concurrent_eligible_pids_and_mixed_cgroups_escalate_independently(tmp_path, monkeypatch):
    calls: list[tuple[int, signal.Signals]] = []
    p1 = ProcInfo(42, 1004, 1, 42, 100, "/user.slice/user-1004.slice/session-1.scope")
    p2 = ProcInfo(43, 1004, 1, 43, 101, "/user.slice/user-1004.slice/session-1.scope")
    svc = ProcInfo(44, 1004, 1, 44, 102, "/system.slice/worker.service")
    by_pid = {42: p1, 43: p2, 44: svc}
    opened: dict[int, int] = {}

    def fake_open(pid: int) -> int:
        fd = os.open(os.devnull, os.O_RDONLY)
        opened[fd] = pid
        return fd

    monkeypatch.setattr(stopper, "username", lambda uid: "me")
    monkeypatch.setattr(stopper, "read_cards", lambda _: CARDS)
    monkeypatch.setattr(
        stopper, "read_procs", lambda *_: [GpuProc(pid, 0, 8) for pid in by_pid]
    )
    monkeypatch.setattr(stopper, "read_proc", lambda pid: by_pid.get(pid))
    monkeypatch.setattr(os, "pidfd_open", fake_open)
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: calls.append((opened[fd], sig)))

    (tmp_path / "enforce-users").write_text("me")
    s = Stopper(tmp_path)
    # Non-user-slice process at t=0 must NOT start the violation clock for eligible PIDs.
    s.observe(0, {(svc, 0): 8}, CARDS, "/proc", None, lambda _: None)
    s.observe(30, {(svc, 0): 8, (p1, 0): 8, (p2, 0): 8}, CARDS, "/proc", None, lambda _: None)
    assert calls == []
    s.observe(89, {(svc, 0): 8, (p1, 0): 8, (p2, 0): 8}, CARDS, "/proc", None, lambda _: None)
    assert calls == []
    # At t=90 (60s after eligible PIDs appeared), BOTH eligible PIDs get SIGTERM; svc never does.
    s.observe(90, {(svc, 0): 8, (p1, 0): 8, (p2, 0): 8}, CARDS, "/proc", None, lambda _: None)
    assert sorted(calls) == [(42, signal.SIGTERM), (43, signal.SIGTERM)]
    # Coexisting non-user-slice process at t=95 must NOT reset sent timestamp.
    calls.clear()
    s.observe(95, {(svc, 0): 8, (p1, 0): 8, (p2, 0): 8}, CARDS, "/proc", None, lambda _: None)
    assert calls == []
    # At t=100 (10s after SIGTERM), BOTH eligible PIDs get SIGKILL.
    s.observe(100, {(svc, 0): 8, (p1, 0): 8, (p2, 0): 8}, CARDS, "/proc", None, lambda _: None)
    assert sorted(calls) == [(42, signal.SIGKILL), (43, signal.SIGKILL)]


def test_disappearing_pid_skips_benignly_without_pausing_other_offenders(tmp_path, monkeypatch):
    calls: list[tuple[int, signal.Signals]] = []
    cards = {0: Card(0, "GPU-0", 1024, 8), 1: Card(1, "GPU-1", 1024, 8)}
    p_gone = ProcInfo(42, 1004, 1, 42, 100, "/user.slice/user-1004.slice/session-1.scope")
    p_stay = ProcInfo(43, 1005, 1, 43, 101, "/user.slice/user-1005.slice/session-1.scope")
    users = {1004: "alice", 1005: "bob"}
    opened: dict[int, int] = {}

    def fake_open(pid: int) -> int:
        if pid == 42:
            raise ProcessLookupError(3, "No such process")
        fd = os.open(os.devnull, os.O_RDONLY)
        opened[fd] = pid
        return fd

    monkeypatch.setattr(stopper, "username", lambda uid: users[uid])
    monkeypatch.setattr(stopper, "read_cards", lambda _: cards)
    monkeypatch.setattr(stopper, "read_procs", lambda *_: [GpuProc(43, 1, 8)])
    monkeypatch.setattr(stopper, "read_proc", lambda pid: p_stay if pid == 43 else None)
    monkeypatch.setattr(os, "pidfd_open", fake_open)
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: calls.append((opened[fd], sig)))

    (tmp_path / "enforce-users").write_text("alice bob\n")
    s = Stopper(tmp_path)
    assert s.observe(0, {(p_gone, 0): 8, (p_stay, 1): 8}, cards, "/proc", None, lambda _: None) is not None
    rows = s.observe(61, {(p_gone, 0): 8, (p_stay, 1): 8}, cards, "/proc", None, lambda _: None)
    assert rows is not None
    assert calls == [(43, signal.SIGTERM)]

    # Genuine nvidia-smi read_procs failure must still return None.
    monkeypatch.setattr(stopper, "read_procs", lambda *_: None)
    assert s.observe(72, {(p_stay, 1): 8}, cards, "/proc", None, lambda _: None) is None


def test_wildcard_enrollment_and_rate_limited_rule4_emails(tmp_path, monkeypatch):
    class _MailDouble:
        enabled = True

        def __init__(self) -> None:
            self.sent: list[tuple[str, str, str]] = []

        def send(self, user: str, subject: str, body: str) -> None:
            self.sent.append((user, subject, body))

    calls: list[tuple[int, signal.Signals]] = []
    alice = ProcInfo(42, 1004, 1, 42, 100, "/user.slice/user-1004.slice/session-1.scope")
    root_p = ProcInfo(43, 0, 1, 43, 101, "/user.slice/user-0.slice/session-1.scope")
    svc = ProcInfo(44, 1005, 1, 44, 102, "/system.slice/worker.service")
    num_p = ProcInfo(45, 2000, 1, 45, 103, "/user.slice/user-2000.slice/session-1.scope")
    names = {1004: "alice", 0: "root", 1005: "bob", 2000: "2000"}
    by_pid = {42: alice, 43: root_p, 44: svc, 45: num_p}
    opened: dict[int, int] = {}

    def fake_open(pid: int) -> int:
        fd = os.open(os.devnull, os.O_RDONLY)
        opened[fd] = pid
        return fd

    monkeypatch.setattr(stopper, "username", lambda uid: names[uid])
    monkeypatch.setattr(stopper, "read_cards", lambda _: CARDS)
    monkeypatch.setattr(stopper, "read_procs", lambda *_: [GpuProc(p, 0, 512) for p in by_pid])
    monkeypatch.setattr(stopper, "read_proc", lambda pid: by_pid.get(pid))
    monkeypatch.setattr(os, "pidfd_open", fake_open)
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig: calls.append((opened[fd], sig)))

    mailer = _MailDouble()
    s = Stopper(tmp_path, mailer=mailer, host="wsserver1")
    outside = {(alice, 0): 512, (root_p, 0): 128, (svc, 0): 128, (num_p, 0): 128}

    # Report-only mode: no email before 60s, 1 email/6h after 60s, ONLY for human user-slice alice.
    s.observe(0, outside, CARDS, "/proc", None, lambda _: None)
    assert mailer.sent == []
    s.observe(60, outside, CARDS, "/proc", None, lambda _: None)
    assert len(mailer.sent) == 1
    assert mailer.sent[0][0] == "alice"
    assert mailer.sent[0][1] == "[gpuq] GPU used outside gpuq on wsserver1"
    assert "PID 42" in mailer.sent[0][2] and "gpuq submit" in mailer.sent[0][2]
    # Throttled within 6h.
    s.observe(3600, outside, CARDS, "/proc", None, lambda _: None)
    assert len(mailer.sent) == 1
    # Re-sends after 6h.
    s.observe(60 + 6 * 3600, outside, CARDS, "/proc", None, lambda _: None)
    assert len(mailer.sent) == 2

    # Enable '*' wildcard enforcement: stops alice (human user-slice) and emails max 1/hour;
    # never signals or emails root, numeric UID, or system service.
    (tmp_path / "enforce-users").write_text("*\n")
    mailer.sent.clear()
    t0 = 100_000.0
    s.observe(t0, outside, CARDS, "/proc", None, lambda _: None)
    s.observe(t0 + 60, outside, CARDS, "/proc", None, lambda _: None)
    assert calls == [(42, signal.SIGTERM)]
    assert len(mailer.sent) == 1
    assert mailer.sent[0][0] == "alice"
    assert mailer.sent[0][1] == "[gpuq] stopped your GPU process on wsserver1"
    assert "PID 42" in mailer.sent[0][2] and "512 MiB" in mailer.sent[0][2]
    # SIGKILL 10s later must NOT send another stop email within 1h.
    s.observe(t0 + 70, outside, CARDS, "/proc", None, lambda _: None)
    assert calls == [(42, signal.SIGTERM), (42, signal.SIGKILL)]
    assert len(mailer.sent) == 1
    # New violation >1h later sends another stop email.
    s.observe(t0 + 100, {}, CARDS, "/proc", None, lambda _: None)
    s.observe(t0 + 4000, {(alice, 0): 512}, CARDS, "/proc", None, lambda _: None)
    s.observe(t0 + 4060, {(alice, 0): 512}, CARDS, "/proc", None, lambda _: None)
    assert len(mailer.sent) == 2
