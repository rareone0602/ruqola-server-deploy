"""The systemd unit each job runs as: what systemd-run is asked for. (The same
argv was run for real under a user manager on 2026-10-01; root-only parts, the
uid and the device list, were checked by gpuqd.confine on 2026-09-30.)"""
import os
import subprocess
import sys

import pytest

from ruqola.gpuq.daemon.runner import STOP_GRACE_S, StartError, SystemdRunner, unit_name
from ruqola.gpuq.daemon.store import Store

T = 1_790_000_000.0


def job(mode="attached", **kw):
    j = {"id": 123456789, "user": "alice", "uid": 1009, "gid": 1009, "argv": ["python", "x.py"],
         "cwd": "/home/alice", "env": {"PATH": "/usr/bin"}, "mode": mode, "umask": 0o002,
         "limits": {"LimitNOFILE": "1048576:1048576", "LimitMEMLOCK": "infinity:infinity"},
         "cards": [1, 2], "deadline": T + 48 * 3600}
    j.update(description="gpuq job 123456789 of alice", owner=[])
    j.update(kw)
    return j


@pytest.fixture
def runner(tmp_path):
    store = Store(tmp_path / "gpuq")
    store.prepare()
    yield SystemdRunner(store, lib="/opt/ruqola/releases/test")
    store.close()


def props(argv):
    return [a.split("=", 1)[1] for a in argv if a.startswith("--property=")]


def test_each_job_is_its_own_unit_in_gpuq_slice_run_as_its_submitter(runner):
    argv = runner.argv(job(), [3, 2], "/var/lib/gpuq/launch/123456789.json", T)
    assert argv[:9] == ["systemd-run", "--unit=gpuq-job-123456789.service", "--slice=gpuq",
                        "--uid=1009", "--collect", "--quiet", "--expand-environment=no",
                        "--description=gpuq job 123456789 of alice", "--pipe"]
    assert argv[-4:] == [
        "--",
        "/usr/bin/python3",
        "-I",
        "/opt/ruqola/releases/test/ruqola/gpuq/daemon/launch.py",
    ]
    assert "LoadCredential=job:/var/lib/gpuq/launch/123456789.json" in props(argv)


def test_the_unit_is_limited_to_its_cards_and_to_48_hours(runner):
    p = props(runner.argv(job(), [3, 2], "spec", T))
    assert "RuntimeMaxSec=172800" in p and f"TimeoutStopSec={STOP_GRACE_S}" in p
    assert "DevicePolicy=closed" in p
    import re
    assert [x for x in p if re.fullmatch(r"DeviceAllow=/dev/nvidia\d+ rw", x)] == [
        "DeviceAllow=/dev/nvidia2 rw", "DeviceAllow=/dev/nvidia3 rw"]


def test_the_unit_keeps_the_submitters_limits_and_umask(runner):
    p = props(runner.argv(job(), [1], "spec", T))
    assert "LimitNOFILE=1048576:1048576" in p and "LimitMEMLOCK=infinity:infinity" in p
    assert "UMask=0002" in p and "OOMPolicy=continue" in p


def test_the_exit_hook_runs_as_root_and_writes_to_the_database(runner):
    [hook] = [x for x in props(runner.argv(job(), [1], "spec", T)) if x.startswith("ExecStopPost=")]
    assert hook == (
        "ExecStopPost=+/usr/bin/python3 -I "
        "/opt/ruqola/releases/test/ruqola/gpuq/daemon/exithook.py "
        f"{runner.store.state} 123456789"
    )


@pytest.mark.parametrize("mode, flags", [("attached", ["--pipe", "--wait"]),
                                         ("shell", ["--pty", "--wait"]), ("detached", [])])
def test_how_the_terminal_is_handled_per_mode(runner, mode, flags):
    argv = runner.argv(job(mode), [1], "spec", T)
    assert [a for a in argv if a in ("--pipe", "--pty", "--wait")] == flags


def test_the_time_limit_counts_from_now(runner):
    p = props(runner.argv(job(), [1], "spec", T + 3600))
    assert "RuntimeMaxSec=169200" in p


def test_a_detached_start_that_systemd_refuses_raises(tmp_path, runner):
    fake = tmp_path / "systemd-run"
    fake.write_text("#!/bin/sh\necho 'Failed to start transient service unit: exists' >&2\nexit 1\n")
    fake.chmod(0o755)
    runner.systemd_run = str(fake)
    with pytest.raises(StartError, match="exists"):
        runner.start(job("detached", uid=os.getuid(), gid=os.getgid()), [1], None, T)


def test_the_launch_spec_is_written_for_the_job_to_read(tmp_path, runner):
    fake = tmp_path / "systemd-run"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    runner.systemd_run = str(fake)
    runner.start(job("detached", uid=os.getuid(), gid=os.getgid()), [1], None, T)
    spec = runner.store.launch_path(123456789)
    assert oct(spec.stat().st_mode & 0o777) == "0o400"
    import json
    s = json.loads(spec.read_text())
    assert s["argv"] == ["python", "x.py"] and s["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert s["env"]["GPUQ_GPUS"] == "1,2" and s["cwd"] == "/home/alice"


def test_stop_and_signal_reach_every_process_of_the_unit(tmp_path, runner):
    log = tmp_path / "calls"
    fake = tmp_path / "systemctl"
    fake.write_text(f'#!/bin/sh\necho "$@" >> {log}\necho active\n')
    fake.chmod(0o755)
    runner.systemctl = str(fake)
    runner.stop(7)
    runner.signal(7, 2)
    assert log.read_text().splitlines() == [
        "stop --no-block gpuq-job-7.service",
        "kill --kill-whom=all --signal=2 gpuq-job-7.service"]


def test_unit_names_are_only_digits():
    assert unit_name("42") == "gpuq-job-42.service"
    with pytest.raises(ValueError):
        unit_name("42; rm -rf /")


def test_systemd_inventory_distinguishes_empty_failure_and_two_live_units(runner, monkeypatch):
    sample = """Id=gpuq-job-7.service
User=1004
ActiveState=active
ControlGroup=/gpuq.slice/gpuq-job-7.service
InvocationID=abc
Description=job 7"""
    monkeypatch.setattr(runner, "_systemctl", lambda *args: sample + "\n\n" + sample.replace("7", "8"))
    assert set(runner.units()) == {7, 8}
    for raw in [None, "not a unit"]:
        monkeypatch.setattr(runner, "_systemctl", lambda *args: raw)
        assert runner.units() is None
    monkeypatch.setattr(runner, "_systemctl", lambda *args: "")
    assert runner.units() == {}


def test_cgroup_uid_signal_reaches_user_process_and_never_root_exithook(tmp_path, monkeypatch):
    import signal as sg
    from ruqola.gpuq.daemon.procinfo import ProcInfo

    store = Store(tmp_path / "gpuq")
    store.prepare()
    try:
        cg_root = tmp_path / "cgroup"
        unit_cg = cg_root / "gpuq.slice" / "gpuq-job-77.service"
        unit_cg.mkdir(parents=True)
        r = SystemdRunner(store, lib="/opt/ruqola/releases/test", cgroup_root=cg_root)

        with subprocess.Popen(["sleep", "20"]) as user_proc, subprocess.Popen(["sleep", "20"]) as hook_proc:
            try:
                (unit_cg / "cgroup.procs").write_text(
                    f"{user_proc.pid}\n{hook_proc.pid}\n", encoding="utf-8"
                )
                fake_infos = {
                    user_proc.pid: ProcInfo(
                        user_proc.pid, 1009, 1, user_proc.pid, 10, "/gpuq.slice/gpuq-job-77.service"
                    ),
                    hook_proc.pid: ProcInfo(
                        hook_proc.pid, 0, 1, hook_proc.pid, 11, "/gpuq.slice/gpuq-job-77.service"
                    ),
                }
                monkeypatch.setattr(
                    "ruqola.gpuq.daemon.runner.read_proc",
                    lambda pid, _proc="/proc": fake_infos.get(pid),
                )
                assert r.signal(77, int(sg.SIGTERM), uid=1009) is True
                assert user_proc.wait(timeout=5) == -int(sg.SIGTERM)
                assert hook_proc.poll() is None
            finally:
                for p in (user_proc, hook_proc):
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=5)

        # Missing cgroup root must fail closed when uid is supplied (never fall back to --kill-whom=all).
        r_missing = SystemdRunner(store, lib="/opt/ruqola/releases/test", cgroup_root=tmp_path / "no-cg")
        seen_cmds: list[tuple[str, ...]] = []
        monkeypatch.setattr(r_missing, "_systemctl", lambda *a: (seen_cmds.append(a) or ""))
        assert r_missing.signal(77, int(sg.SIGTERM), uid=1009) is False
        assert seen_cmds == []
    finally:
        store.close()
