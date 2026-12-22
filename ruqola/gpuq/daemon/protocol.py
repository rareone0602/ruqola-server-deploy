"""Bounded JSON + SCM_RIGHTS framing over AF_UNIX SOCK_SEQPACKET."""

from __future__ import annotations

import json
import math
import os
import socket
import struct
from collections.abc import Sequence
from typing import Any, cast

from ruqola.policy import PATHS

SOCKET_PATH = os.environ.get("GPUQ_SOCKET", str(PATHS.gpuq_socket))
MAX_MSG = 1 << 20
MAX_FDS = 3


class Closed(Exception):
    """Raised when the remote peer closed the socket cleanly."""


def send(sock: socket.socket, obj: dict[str, Any], fds: Sequence[int] = ()) -> None:
    """Serialize obj as UTF-8 JSON and send one packet with optional file descriptors."""
    data = json.dumps(obj, separators=(",", ":")).encode()
    if len(data) > MAX_MSG:
        raise ValueError(f"message of {len(data)} bytes is over the {MAX_MSG}-byte limit")
    if fds:
        socket.send_fds(sock, [data], list(fds))
    else:
        sock.send(data)


def recv(sock: socket.socket) -> tuple[dict[str, Any], list[int]]:
    """Receive one bounded JSON object and up to MAX_FDS file descriptors."""
    try:
        data, control, flags, _ = sock.recvmsg(
            MAX_MSG,
            socket.CMSG_SPACE(4 * MAX_FDS),
            socket.MSG_CMSG_CLOEXEC,
        )
        fds = [
            fd
            for level, typ, buf in control
            if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS
            for (fd,) in struct.iter_unpack("i", buf)
        ]
    except ConnectionResetError:
        raise Closed() from None
    if not data and not fds:
        raise Closed()
    try:
        if len(fds) > MAX_FDS or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
            raise ValueError("message cut short")
        parsed: Any = json.loads(data)
        if not isinstance(parsed, dict):
            raise ValueError("message is not an object")
        msg = cast(dict[str, Any], parsed)
        stack: list[tuple[Any, int]] = [(msg, 0)]
        while stack:
            obj, depth = stack.pop()
            if depth > 8:
                raise ValueError("message nested too deeply")
            if isinstance(obj, dict):
                obj_dict = cast(dict[Any, Any], obj)
                if len(obj_dict) > 4096:
                    raise ValueError("too many items")
                stack.extend((x, depth + 1) for x in obj_dict.values())
            elif isinstance(obj, list):
                obj_list = cast(list[Any], obj)
                if len(obj_list) > 4096:
                    raise ValueError("too many items")
                stack.extend((x, depth + 1) for x in obj_list)
            elif isinstance(obj, float) and not math.isfinite(obj):
                raise ValueError("nonfinite number")
    except (ValueError, RecursionError) as e:
        for fd in fds:
            os.close(fd)
        raise ValueError("invalid packet") from e
    return msg, fds


def reply(sock: socket.socket) -> dict[str, Any]:
    """Receive one JSON packet and close any unexpected file descriptors."""
    msg, fds = recv(sock)
    for fd in fds:
        os.close(fd)
    return msg


def peer(sock: socket.socket) -> tuple[int, int, int]:
    """Return kernel-verified (pid, uid, gid) via SO_PEERCRED."""
    raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
    pid, uid, gid = struct.unpack("iII", raw)
    return int(pid), int(uid), int(gid)


def connect(path: str | None = None, timeout: float | None = None) -> socket.socket:
    """Open a SOCK_SEQPACKET connection to gpuqd."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    s.settimeout(timeout)
    try:
        s.connect(path or SOCKET_PATH)
    except OSError:
        s.close()
        raise
    return s


def call(
    request: dict[str, Any],
    path: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Send one request and return the single reply."""
    with connect(path, timeout) as s:
        send(s, request)
        return reply(s)
