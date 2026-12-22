"""Read process identity, cgroup, limits, and umask losslessly from /proc."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProcInfo:
    """Kernel process identity snapshot resilient against PID reuse."""

    pid: int
    uid: int
    ppid: int
    pgid: int
    start: int
    cgroup: str


LIMITS: dict[str, str] = {
    "Max open files": "LimitNOFILE",
    "Max locked memory": "LimitMEMLOCK",
    "Max stack size": "LimitSTACK",
    "Max core file size": "LimitCORE",
    "Max processes": "LimitNPROC",
    "Max address space": "LimitAS",
    "Max data size": "LimitDATA",
    "Max file size": "LimitFSIZE",
    "Max cpu time": "LimitCPU",
}


def _read_text_lossy(path: str) -> str:
    with open(path, "rb") as f:
        return f.read().decode("utf-8", errors="replace")


def read_proc(pid: int, proc: str = "/proc") -> ProcInfo | None:
    """Return ProcInfo for pid, or None if gone or malformed."""
    base = f"{proc}/{int(pid)}"
    try:
        stat = _read_text_lossy(f"{base}/stat")
        status = _read_text_lossy(f"{base}/status")
        cgroup = _read_text_lossy(f"{base}/cgroup")
    except OSError:
        return None
    try:
        # Command names may contain spaces, parens, or arbitrary bytes; index from last ')'.
        after = stat[stat.rindex(")") + 1 :].split()
        ppid, pgid, start = int(after[1]), int(after[2]), int(after[19])
        uids = next(line.split()[1:] for line in status.splitlines() if line.startswith("Uid:"))
        if len(uids) != 4 or len(set(uids)) != 1:
            return None
        uid = int(uids[0])
    except (ValueError, IndexError, StopIteration):
        return None
    path = next((line[3:] for line in cgroup.splitlines() if line.startswith("0::")), "")
    return ProcInfo(int(pid), uid, ppid, pgid, start, path.strip())


def read_limits(pid: int, proc: str = "/proc") -> dict[str, str]:
    """Return systemd property -> 'soft:hard' limits for pid, or {} if unreadable."""
    try:
        lines = _read_text_lossy(f"{proc}/{int(pid)}/limits").splitlines()
    except OSError:
        return {}
    out: dict[str, str] = {}
    for line in lines:
        for row, prop in LIMITS.items():
            if line.startswith(row):
                try:
                    soft, hard = line[len(row) :].split()[:2]
                    out[prop] = ":".join(
                        "infinity" if v == "unlimited" else str(int(v)) for v in (soft, hard)
                    )
                except ValueError:
                    pass
    return out


def read_umask(pid: int, proc: str = "/proc") -> int:
    """Return the process umask, or 0o022 if unavailable."""
    try:
        for line in _read_text_lossy(f"{proc}/{int(pid)}/status").splitlines():
            if line.startswith("Umask:"):
                return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    return 0o022
