"""Admin wrappers for gpuqd confinement, smoke checks, config query, and UID draining."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from ruqola.gpuq.daemon import confine, protocol, smoke


class GpuqOpsError(RuntimeError):
    """Raised when an administrative gpuqd operation cannot complete."""


def run_confine(argv: Sequence[str] = ()) -> int:
    """Delegate GPU DevicePolicy confinement verification to ruqola.gpuq.daemon.confine."""
    return confine.main(list(argv))


def run_smoke(argv: Sequence[str] = ()) -> int:
    """Delegate root-only two-GPU smoke checks to ruqola.gpuq.daemon.smoke."""
    return smoke.main(list(argv))


def query_daemon_config(socket_path: str | None = None) -> dict[str, Any]:
    """Query live gpuqd configuration via its Unix control socket."""
    try:
        return protocol.call({"op": "config"}, path=socket_path)
    except (OSError, ValueError, protocol.Closed) as exc:
        raise GpuqOpsError(f"Cannot query gpuqd config: {exc}") from exc


def drain_uid(
    uid: int,
    *,
    socket_path: str | None = None,
    resume: bool = False,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Request gpuqd to drain a non-root UID, retrying until jobs terminate or timeout_s elapses."""
    if isinstance(uid, bool) or not 0 < uid < 2**32:
        raise GpuqOpsError(f"Refused invalid UID {uid!r}: must be a non-root UID")

    deadline = time.monotonic() + max(0.0, timeout_s)
    request: dict[str, Any] = {"op": "drain", "uid": uid, "resume": resume}
    while True:
        remaining = max(1.0, deadline - time.monotonic())
        try:
            reply = protocol.call(request, path=socket_path, timeout=remaining)
        except (OSError, ValueError, protocol.Closed) as exc:
            raise GpuqOpsError(f"Cannot reach gpuqd for drain: {exc}") from exc

        if reply.get("ok") is True:
            return reply
        error_text = str(reply.get("error", "")).lower()
        if "retry" not in error_text or time.monotonic() >= deadline:
            return reply
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
