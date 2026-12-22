"""Query NVIDIA cards and compute processes fail-closed with non-blocking timeout cleanup."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

TIMEOUT_S = 15.0
IDLE_MB = 64


@dataclass(frozen=True)
class Card:
    """Observed GPU memory state for one physical card."""

    index: int
    uuid: str
    total_mb: int
    used_mb: int

    @property
    def total_gb(self) -> float:
        return self.total_mb / 1024.0

    @property
    def free_gb(self) -> float:
        return (self.total_mb - self.used_mb) / 1024.0


@dataclass(frozen=True)
class GpuProc:
    """One active GPU compute context reported by nvidia-smi."""

    pid: int
    card: int
    used_mb: int


def _rows(binary: str | None, query: str, timeout: float) -> Iterator[list[str]]:
    exe = binary or os.environ.get("GPUQ_NVSMI", "nvidia-smi")
    proc = subprocess.Popen(
        [exe, f"--query-{query}", "--format=csv,noheader,nounits"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=out, stderr=err)
    if err.strip():
        raise ValueError("driver warning")
    for line in out.decode("ascii").splitlines():
        yield [s.strip() for s in line.split(",")]


def read_cards(binary: str | None = None, timeout: float = TIMEOUT_S) -> dict[int, Card] | None:
    """Return index -> Card from nvidia-smi, or None if unavailable or inconsistent."""
    cards: dict[int, Card] = {}
    try:
        for row in _rows(binary, "gpu=index,uuid,memory.used,memory.total", timeout):
            if len(row) != 4:
                return None
            index_s, uuid, used_s, total_s = row
            i, mb, size = int(index_s), int(used_s), int(total_s)
            if (
                i < 0
                or i in cards
                or size <= 0
                or not 0 <= mb <= size
                or not re.fullmatch("GPU-[0-9A-Fa-f-]+", uuid)
                or any(c.uuid == uuid for c in cards.values())
            ):
                return None
            cards[i] = Card(i, uuid, size, mb)
    except (ValueError, OSError, subprocess.SubprocessError):
        return None
    return cards or None


def read_procs(
    cards: Mapping[int, Card],
    binary: str | None = None,
    timeout: float = TIMEOUT_S,
) -> list[GpuProc] | None:
    """Return active GPU compute processes mapped to card indices, or None on error."""
    by_uuid = {c.uuid: c.index for c in cards.values()}
    procs: list[GpuProc] = []
    try:
        # Never parse process-controlled names as part of a CSV record.
        for row in _rows(binary, "compute-apps=pid,gpu_uuid,used_memory", timeout):
            if len(row) != 3:
                return None
            pid_s, uuid, used_s = row
            p = GpuProc(int(pid_s), by_uuid[uuid], int(used_s))
            if p.pid <= 0 or not 0 <= p.used_mb <= cards[p.card].total_mb:
                return None
            procs.append(p)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError):
        return None
    return procs
