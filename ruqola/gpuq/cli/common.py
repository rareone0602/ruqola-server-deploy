"""Shared gpuqd RPC client helpers, terminal sanitization, and error types."""

from __future__ import annotations

import errno
import os
import socket
import time
from collections.abc import Mapping
from typing import Any, NoReturn

from ruqola.gpuq.daemon import protocol
from ruqola.policy import PATHS

# gpuqd restarts in a few seconds; retry briefly rather than failing scripts immediately.
CONNECT_FOR_S = float(os.environ.get("GPUQ_CONNECT_FOR_S", 15))

PUBLIC_DIR = (
    os.environ.get("GPUQD_PUBLIC_DIR")
    or os.environ.get("GPUQD_STATE_DIR")
    or str(PATHS.gpuq_public_dir)
)


class ClientError(RuntimeError):
    """Error raised by CLI handlers and formatted into stderr and an exit code by main."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def printable(text: object) -> str:
    """Return text with control characters defused for safe terminal output.

    Job names and commands come from other users; escape sequences, carriage
    returns, or bidirectional overrides could obscure terminal output. Whitespace
    control characters become spaces and all other non-printable characters
    become '?'.
    """
    return "".join(c if c.isprintable() else " " if c.isspace() else "?" for c in str(text))


def die(msg: str, code: int = 1) -> NoReturn:
    """Raise ClientError with the given message and exit code."""
    raise ClientError(msg, code)


def unreachable(err: OSError) -> NoReturn:
    """Abort with a diagnostic message when gpuqd cannot be reached."""
    die(
        f"cannot reach gpuqd at {protocol.SOCKET_PATH} ({err.strerror or err}). "
        "Is it running? `systemctl status gpuqd`"
    )


def reply_error_code(reply: Mapping[str, Any]) -> int:
    """Return an integer exit code provided by gpuqd, defaulting to 1."""
    raw = reply.get("code")
    if type(raw) is int:
        return raw
    return 1


def connect(timeout: float | None = None) -> socket.socket:
    """Connect to gpuqd, retrying briefly while the daemon restarts."""
    end = time.time() + CONNECT_FOR_S
    while True:
        try:
            return protocol.connect(timeout=timeout)
        except OSError as err:
            down = err.errno in (errno.ENOENT, errno.ECONNREFUSED)
            if not down or time.time() >= end:
                unreachable(err)
            time.sleep(0.5)


def ask(request: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    """Send one request to gpuqd and return its reply, aborting on errors."""
    sock = connect(timeout)
    try:
        with sock:
            protocol.send(sock, request)
            reply = protocol.reply(sock)
    except (ValueError, protocol.Closed):
        die("gpuqd closed the connection before answering")
    except OSError as err:
        unreachable(err)
    if not reply.get("ok"):
        die(str(reply.get("error") or "gpuqd refused the request"), reply_error_code(reply))
    return reply
