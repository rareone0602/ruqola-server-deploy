"""Read-only host health, security, mount, quota, unit, and daemon doctor checks."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from ruqola.deploy.plan import DoctorCheck, dest_path, find_retired_paths, plan_deploy
from ruqola.gpuq.daemon import protocol
from ruqola.policy import ENABLED_SYSTEMD_UNITS, PATHS, QUOTA
from ruqola.sysops import HostOps, RealHostOps, SysOpsError

_MODE_CHECKS = (
    (PATHS.gpuq_state_dir, 0o700),
    (PATHS.ruqola_state_dir, 0o700),
    (PATHS.run_ruqola, 0o700),
)
_SYSCTL_CHECKS = (
    ("sysctl:fs.protected_hardlinks", Path("/proc/sys/fs/protected_hardlinks")),
    ("sysctl:fs.protected_symlinks", Path("/proc/sys/fs/protected_symlinks")),
)
_LEGACY_ENFORCE_FILE = Path("/etc/gpuq/enforce-users")
_NVIDIA_UVM_DEV = Path("/dev/nvidia-uvm")


def run_doctor(
    *,
    source_root: Path,
    dest_root: Path = Path("/"),
    host: HostOps | None = None,
    check_live_gpuq: bool | None = None,
    check_live_host: bool | None = None,
    release_id: str | None = None,
    expected_smtp_uid: int | None = 0,
    mounts_path: Path = Path("/proc/mounts"),
) -> list[DoctorCheck]:
    """Run read-only deployment, permission, mount, quota, unit, sysctl, and daemon checks."""
    is_live_root = dest_root.resolve() == Path("/")
    live = is_live_root if check_live_host is None else check_live_host
    live_gpuq = is_live_root if check_live_gpuq is None else check_live_gpuq
    active_host: HostOps = host or RealHostOps()
    plan = plan_deploy(source_root=source_root, dest_root=dest_root, release_id=release_id)
    drifted = sum(1 for item in plan.items if item.status not in {"same", "absent"})
    retired = find_retired_paths(dest_root)
    retired_msg = (
        "none present"
        if not retired
        else f"{len(retired)} retired: {', '.join(str(p) for p in retired[:5])}"
    )
    checks: list[DoctorCheck] = [
        DoctorCheck(
            "deploy_drift", not plan.has_changes, "clean" if not drifted else f"{drifted} drifted"
        ),
        *(_check_dir_mode(dest_root, p, m) for p, m in _MODE_CHECKS),
        _check_smtp_config(dest_root, expected_uid=expected_smtp_uid),
        _check_legacy_enforcement(dest_root),
        DoctorCheck("retired_host_files", not retired, retired_msg),
        *(_check_sysctl(dest_root, n, p) for n, p in _SYSCTL_CHECKS),
    ]
    if live:
        checks.extend([
            _check_scratch_mount(mounts_path),
            _check_home_quota(active_host),
            _check_nvidia_uvm(dest_root),
            _check_nvidia_persistence_mode(active_host),
            *_check_systemd_units(active_host),
        ])
    if live_gpuq:
        checks.append(_check_live_gpuq(dest_root))
    return checks


def _check_dir_mode(dest_root: Path, canonical: Path, expected: int) -> DoctorCheck:
    dest, name = dest_path(dest_root, canonical), f"mode:{canonical}"
    if dest.is_symlink() or not dest.is_dir():
        return DoctorCheck(name, False, "missing or not a directory")
    actual = stat.S_IMODE(dest.stat().st_mode)
    ok = actual == expected
    detail = f"mode {actual:04o}" if ok else f"mode {actual:04o} (expected {expected:04o})"
    return DoctorCheck(name, ok, detail)


def _check_smtp_config(dest_root: Path, *, expected_uid: int | None = 0) -> DoctorCheck:
    try:
        st = os.lstat(dest_path(dest_root, PATHS.smtp_config))
    except FileNotFoundError:
        return DoctorCheck("smtp_config", True, "not configured (mail disabled)")
    except OSError as exc:
        return DoctorCheck("smtp_config", False, f"unreadable: {exc}")
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return DoctorCheck("smtp_config", False, "not a regular file")
    if expected_uid is not None and st.st_uid != expected_uid:
        return DoctorCheck("smtp_config", False, f"owner uid {st.st_uid} (expected {expected_uid})")
    actual = stat.S_IMODE(st.st_mode)
    ok = actual == 0o600
    detail = "mode 0600, root-owned" if ok else f"mode {actual:04o} (expected 0600)"
    return DoctorCheck("smtp_config", ok, detail)


def _check_legacy_enforcement(dest_root: Path) -> DoctorCheck:
    if os.path.lexists(dest_path(dest_root, _LEGACY_ENFORCE_FILE)) and not os.path.lexists(
        dest_path(dest_root, PATHS.enforce_users)
    ):
        return DoctorCheck(
            "legacy_enforcement",
            False,
            f"legacy {_LEGACY_ENFORCE_FILE} exists without {PATHS.enforce_users}",
        )
    return DoctorCheck("legacy_enforcement", True, "ok")


def _check_scratch_mount(mounts_path: Path) -> DoctorCheck:
    try:
        text = mounts_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return DoctorCheck("scratch_mount", False, f"unreadable mounts: {exc}")
    target = str(PATHS.scratch_mount)
    match = next(
        (
            (p[2], set(p[3].split(",")))
            for line in reversed(text.splitlines())
            if len(p := line.split()) >= 4 and p[1] == target
        ),
        None,
    )
    if match is None:
        return DoctorCheck("scratch_mount", False, f"{target} is not mounted")
    if "noatime" in match[1]:
        return DoctorCheck(
            "scratch_mount", False, f"{target} mounted with noatime (breaks retention)"
        )
    if "ro" in match[1]:
        return DoctorCheck("scratch_mount", False, f"{target} is mounted read-only")
    return DoctorCheck("scratch_mount", True, f"mounted ({match[0]}, rw, atime active)")


def _check_home_quota(host: HostOps) -> DoctorCheck:
    try:
        res = host.run(["quotaon", "-p", QUOTA.mount_point])
    except SysOpsError as exc:
        return DoctorCheck("home_quota", False, f"quotaon failed: {exc}")
    lines = [line.strip().lower() for line in res.stdout.splitlines() if line.strip()]
    target = [x for x in lines if x.startswith("user quota")] or [
        x for x in lines if not x.startswith(("group quota", "project quota"))
    ]
    if any("is on" in line for line in target):
        return DoctorCheck("home_quota", True, f"user quota active on {QUOTA.mount_point}")
    detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
    return DoctorCheck("home_quota", False, f"user quota inactive: {detail}")


def _check_nvidia_uvm(dest_root: Path) -> DoctorCheck:
    target = dest_path(dest_root, _NVIDIA_UVM_DEV)
    try:
        st = os.stat(target)
    except OSError as exc:
        return DoctorCheck("nvidia_uvm", False, f"{_NVIDIA_UVM_DEV} missing: {exc}")
    if dest_root.resolve() == Path("/"):
        if not stat.S_ISCHR(st.st_mode):
            return DoctorCheck("nvidia_uvm", False, f"{_NVIDIA_UVM_DEV} is not a char device")
        return DoctorCheck("nvidia_uvm", True, f"{_NVIDIA_UVM_DEV} present (char device)")
    if stat.S_ISCHR(st.st_mode) or stat.S_ISREG(st.st_mode):
        return DoctorCheck("nvidia_uvm", True, f"{_NVIDIA_UVM_DEV} present")
    return DoctorCheck("nvidia_uvm", False, f"{_NVIDIA_UVM_DEV} is not a char or regular file")


def _check_nvidia_persistence_mode(host: HostOps) -> DoctorCheck:
    try:
        res = host.run(
            ["nvidia-smi", "--query-gpu=persistence_mode", "--format=csv,noheader"],
            timeout=15.0,
        )
    except SysOpsError as exc:
        return DoctorCheck("nvidia_persistence", False, f"nvidia-smi failed: {exc}")
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
        return DoctorCheck("nvidia_persistence", False, f"nvidia-smi error: {detail}")
    modes = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not modes:
        return DoctorCheck("nvidia_persistence", False, "no GPUs reported by nvidia-smi")
    disabled = [f"gpu{i}={mode}" for i, mode in enumerate(modes) if mode.lower() != "enabled"]
    if disabled:
        return DoctorCheck(
            "nvidia_persistence", False, f"persistence mode off: {', '.join(disabled)}"
        )
    return DoctorCheck("nvidia_persistence", True, f"enabled on {len(modes)} GPU(s)")


def _check_systemd_units(host: HostOps) -> list[DoctorCheck]:
    out: list[DoctorCheck] = []
    for unit in ENABLED_SYSTEMD_UNITS:
        try:
            en = host.run(["systemctl", "is-enabled", unit])
            ac = host.run(["systemctl", "is-active", unit])
        except SysOpsError as exc:
            out.append(DoctorCheck(f"unit:{unit}", False, f"systemctl failed: {exc}"))
            continue
        en_s = (en.stdout or en.stderr).strip() or f"exit {en.returncode}"
        ac_s = (ac.stdout or ac.stderr).strip() or f"exit {ac.returncode}"
        ok = en.returncode == 0 and ac.returncode == 0
        out.append(DoctorCheck(f"unit:{unit}", ok, f"enabled={en_s}, active={ac_s}"))
    return out


def _check_sysctl(dest_root: Path, name: str, canonical: Path) -> DoctorCheck:
    target = dest_path(dest_root, canonical)
    if dest_root.resolve() == Path("/") or not target.exists():
        target = canonical
    try:
        val = target.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return DoctorCheck(name, False, f"unreadable: {exc}")
    return DoctorCheck(name, val == "1", f"value={val!r} (expected '1')")


def _check_live_gpuq(dest_root: Path) -> DoctorCheck:
    sock = (
        str(dest_path(dest_root, PATHS.gpuq_socket))
        if dest_root.resolve() != Path("/")
        else None
    )
    try:
        reply = protocol.call({"op": "status"}, path=sock, timeout=5.0)
    except (OSError, ValueError, protocol.Closed) as exc:
        return DoctorCheck("gpuqd_socket", False, f"unreachable: {exc}")
    if reply.get("ok") is not True:
        return DoctorCheck("gpuqd_socket", False, str(reply.get("error", "invalid response")))
    if reply.get("driver") is not True or bool(reply.get("error")):
        detail = str(reply.get("error") or "driver unavailable")
        return DoctorCheck("gpuqd_socket", False, detail)
    host = reply.get("host", "unknown")
    enf = bool(reply.get("enforcing", False))
    return DoctorCheck("gpuqd_socket", True, f"host={host} enforcing={enf}")
