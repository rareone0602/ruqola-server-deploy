"""Map GPU UUIDs to /dev/nvidiaN device files and build systemd confinement properties."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

DRIVER_GPUS = "/proc/driver/nvidia/gpus"

SHARED_DEVICES = (
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
    "/dev/tty",
    "char-pts",
)


def device_minors(root: str | Path = DRIVER_GPUS) -> dict[str, int] | None:
    """Return GPU UUID -> /dev/nvidiaN minor number from driver procfs, or None if unreadable."""
    minors: dict[str, int] = {}
    try:
        infos = sorted(Path(root).glob("*/information"))
        for info in infos:
            fields: dict[str, str] = {}
            for line in info.read_text(encoding="utf-8", errors="replace").splitlines():
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
            uuid, minor = fields["GPU UUID"], int(fields["Device Minor"])
            if uuid in minors or minor < 0 or minor in minors.values():
                return None
            minors[uuid] = minor
    except (OSError, KeyError, ValueError):
        return None
    return minors or None


def device_properties(minors: Iterable[int]) -> list[str]:
    """Return systemd properties permitting access only to the specified /dev/nvidiaN minors."""
    return (
        ["DevicePolicy=closed"]
        + [f"DeviceAllow={d} rw" for d in SHARED_DEVICES]
        + [f"DeviceAllow=/dev/nvidia{int(m)} rw" for m in sorted(minors)]
    )
