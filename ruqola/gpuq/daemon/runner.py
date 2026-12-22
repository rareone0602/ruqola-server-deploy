"""Run each GPU job inside its own confined transient systemd service unit."""

from __future__ import annotations

import os
import re
import signal
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ruqola.gpuq.daemon.devices import device_properties
from ruqola.gpuq.daemon.jobs import job_env
from ruqola.gpuq.daemon.procinfo import read_proc
from ruqola.gpuq.daemon.store import Store
from ruqola.policy import GPUQ

LIB = os.environ.get("GPUQD_LIB", str(Path(__file__).resolve().parents[3]))
PYTHON = "/usr/bin/python3"
STOP_GRACE_S = GPUQ.stop_grace_s
_DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")


class StartError(Exception):
    """Raised when systemd-run fails to launch a transient job unit."""


def unit_name(job_id: int) -> str:
    """Return canonical transient systemd service name for job_id."""
    return f"gpuq-job-{int(job_id)}.service"


def matches(job: Mapping[str, Any], unit: Mapping[str, str]) -> bool:
    """Verify a live systemd unit matches the daemon's recorded job metadata."""
    return (
        unit.get("ActiveState") in ("active", "activating", "deactivating", "reloading")
        and unit.get("User") in (str(job["uid"]), job["user"])
        and unit.get("ControlGroup") == f"/gpuq.slice/{unit_name(int(job['id']))}"
        and unit.get("Description") == job["description"]
        and bool(unit.get("InvocationID"))
        and job.get("invocation", unit["InvocationID"]) == unit["InvocationID"]
    )


class SystemdRunner:
    """Adapter managing transient gpuq-job-*.service units via systemd-run and systemctl."""

    def __init__(
        self,
        store: Store,
        lib: str = LIB,
        python: str = PYTHON,
        systemd_run: str = "systemd-run",
        systemctl: str = "systemctl",
        cgroup_root: Path = _DEFAULT_CGROUP_ROOT,
        proc_root: str = "/proc",
    ) -> None:
        self.store: Store = store
        self.lib: str = lib
        self.python: str = python
        self.systemd_run: str = systemd_run
        self.systemctl: str = systemctl
        self.cgroup_root: Path = cgroup_root
        self.proc_root: str = proc_root
        self.boot: str = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()

    def argv(
        self,
        job: Mapping[str, Any],
        minors: Iterable[int],
        spec_path: str | Path,
        now: float,
    ) -> list[str]:
        """Build the systemd-run command line for launching a job unit."""
        runtime = max(1, int(float(job["deadline"]) - now))
        argv = [
            self.systemd_run,
            f"--unit={unit_name(int(job['id']))}",
            "--slice=gpuq",
            f"--uid={job['uid']}",
            "--collect",
            "--quiet",
            "--expand-environment=no",
            f"--description={job['description']}",
        ]
        mode_flags = {"attached": ["--pipe", "--wait"], "shell": ["--pty", "--wait"], "detached": []}
        argv += mode_flags[str(job["mode"])]
        props = [
            f"RuntimeMaxSec={runtime}",
            f"TimeoutStopSec={STOP_GRACE_S}",
            "OOMPolicy=continue",
            f"UMask={int(job['umask']):04o}",
            f"LoadCredential=job:{spec_path}",
        ]
        limits: Mapping[str, str] = job.get("limits", {})
        props += [f"{k}={v}" for k, v in sorted(limits.items())]
        props += device_properties(minors)
        props.append(
            f"ExecStopPost=+{self.python} -I {self.lib}/ruqola/gpuq/daemon/exithook.py "
            f"{self.store.state} {job['id']}"
        )
        argv += [f"--property={p}" for p in props]
        return argv + ["--", self.python, "-I", f"{self.lib}/ruqola/gpuq/daemon/launch.py"]

    def start(
        self,
        job: Mapping[str, Any],
        minors: Iterable[int],
        fds: Sequence[int] | None,
        now: float,
    ) -> subprocess.Popen[bytes] | None:
        """Start the job's transient unit, returning the helper Popen for attached/shell modes."""
        spec = {
            "argv": job["argv"],
            "env": job_env(job),
            "cwd": job["cwd"],
            "log": job.get("log"),
            "owner": job["owner"],
        }
        path = self.store.write_launch(int(job["id"]), spec)
        argv = self.argv(job, minors, path, now)
        try:
            if job["mode"] == "detached":
                r = subprocess.run(
                    argv,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if r.returncode:
                    raise StartError(r.stderr.strip() or f"systemd-run exited {r.returncode}")
                return None
            assert fds is not None
            return subprocess.Popen(
                argv,
                stdin=fds[0],
                stdout=fds[1],
                stderr=fds[2],
                start_new_session=True,
                close_fds=True,
            )
        except OSError as e:
            raise StartError(str(e)) from None

    def _systemctl(self, *args: str) -> str | None:
        try:
            return subprocess.check_output(
                [self.systemctl, *args],
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return None

    def units(self) -> dict[int, dict[str, str]] | None:
        """Return one coherent inventory of live gpuq-job units, or None on error."""
        raw = self._systemctl(
            "show",
            "--all",
            "-p",
            "Id,ActiveState,SubState,User,ControlGroup,InvocationID,Description",
            "gpuq-job-*.service",
        )
        if raw is None:
            return None
        units: dict[int, dict[str, str]] = {}
        blocks = raw.strip().split("\n\n") if raw.strip() else []
        for block in blocks:
            fields = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
            match = re.fullmatch(r"gpuq-job-([0-9]+)\.service", fields.get("Id", ""))
            if not match or not fields.get("ActiveState"):
                return None
            if fields["ActiveState"] not in ("inactive", "failed") or fields.get("ControlGroup"):
                units[int(match[1])] = fields
        return units

    def _signal_cgroup_uid(self, jid: int, sig: int, uid: int) -> bool:
        expected_cg = f"/gpuq.slice/{unit_name(jid)}"
        procs_file = self.cgroup_root / "gpuq.slice" / unit_name(jid) / "cgroup.procs"
        try:
            raw_pids = procs_file.read_text(encoding="utf-8").split()
        except OSError:
            return False
        signalled = False
        for token in raw_pids:
            if not token.isdigit():
                continue
            pid = int(token)
            try:
                fd = os.pidfd_open(pid)
            except OSError:
                continue
            try:
                info = read_proc(pid, self.proc_root)
                if info is None or info.uid != uid:
                    continue
                if info.cgroup != expected_cg and not info.cgroup.startswith(f"{expected_cg}/"):
                    continue
                signal.pidfd_send_signal(fd, int(sig))
                signalled = True
            except OSError:
                continue
            finally:
                os.close(fd)
        return signalled

    def signal(self, jid: int, sig: int, uid: int | None = None) -> bool:
        """Forward a signal to user processes in the active job unit without hitting ExecStopPost."""
        if uid is not None:
            if not self.cgroup_root.is_dir():
                return False
            return self._signal_cgroup_uid(jid, sig, uid)
        return (
            self._systemctl("kill", "--kill-whom=all", f"--signal={int(sig)}", unit_name(jid))
            is not None
        )

    def stop(self, jid: int) -> bool:
        """Request non-blocking stop of the job unit."""
        return self._systemctl("stop", "--no-block", unit_name(jid)) is not None
