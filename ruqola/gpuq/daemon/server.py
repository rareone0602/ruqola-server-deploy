"""Bounded SOCK_SEQPACKET event loop serving gpuqd RPCs."""

from __future__ import annotations

import errno
import os
import resource
import selectors
import signal
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from ruqola.gpuq.daemon import protocol

MAX_CLIENTS = 128
MAX_PER_UID = 40
ONE_SHOT = ("status", "why", "share", "kill", "config", "drain")


class DaemonEndpoint(Protocol):
    """Subset of Daemon methods driven by the socket server loop."""

    clients: dict[int, Any]
    fds: dict[int, list[int]]

    def recover(self, now: float) -> None: ...
    def submit(self, conn: Conn, msg: dict[str, Any], fds: list[int], now: float) -> dict[str, Any]: ...
    def attach(self, conn: Conn, msg: dict[str, Any], fds: list[int], now: float) -> dict[str, Any]: ...
    def signal(self, conn: Conn, sig: int, now: float) -> None: ...
    def winch(self, conn: Conn) -> None: ...
    def disconnected(self, conn: Conn, now: float) -> None: ...
    def tick(self, now: float) -> None: ...


class Conn:
    """Per-client Unix socket wrapper tracking kernel peer credentials and bound job."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock: socket.socket = sock
        self.peer: tuple[int, int, int] = protocol.peer(sock)
        self.job: int | None = None
        self.alive: bool = True
        self.expires: float = time.monotonic() + 10.0

    def send(self, msg: dict[str, Any]) -> None:
        """Send one JSON reply; mark connection closed on fatal write errors."""
        try:
            protocol.send(self.sock, msg)
        except (ValueError, OSError) as e:
            if isinstance(e, ValueError) or e.errno == errno.EMSGSIZE:
                try:
                    protocol.send(self.sock, {"ok": False, "error": "response too large"})
                    return
                except OSError:
                    pass
            self.alive = False


def handle(
    daemon: DaemonEndpoint,
    conn: Conn,
    msg: dict[str, Any],
    fds: list[int],
    now: float,
) -> dict[str, Any] | None:
    """Dispatch one decoded client packet to daemon, always closing unused FDs."""
    op = msg.get("op")
    if op == "submit":
        return daemon.submit(conn, msg, fds, now)
    if op == "attach":
        return daemon.attach(conn, msg, fds, now)
    for fd in fds:
        os.close(fd)
    if op == "signal":
        sig = msg.get("sig")
        if type(sig) is int and sig in (
            signal.SIGINT,
            signal.SIGTERM,
            signal.SIGHUP,
            signal.SIGQUIT,
            signal.SIGUSR1,
            signal.SIGUSR2,
        ):
            daemon.signal(conn, sig, now)
        return None
    if op == "winch":
        daemon.winch(conn)
        return None
    if isinstance(op, str) and op in ONE_SHOT:
        handler: Callable[[Conn, dict[str, Any], float], dict[str, Any]] = getattr(daemon, op)
        return handler(conn, msg, now)
    return {"ok": False, "error": "unknown request; is this gpuq older than gpuqd?"}


def _serve_one(daemon: DaemonEndpoint, conn: Conn, now: float) -> None:
    try:
        msg, fds = protocol.recv(conn.sock)
    except (protocol.Closed, OSError):
        conn.alive = False
        return
    except ValueError as e:
        conn.send({"ok": False, "error": f"bad request: {e}"})
        conn.alive = False
        return
    reply = handle(daemon, conn, msg, fds, now)
    if reply is not None:
        conn.send(reply)
        if conn.job is None:
            conn.alive = False


def _accept_client(
    listener: socket.socket,
    sel: selectors.BaseSelector,
    conns: set[Conn],
    limit: int,
) -> None:
    try:
        sock, _ = listener.accept()
    except OSError as e:
        if e.errno in (errno.EMFILE, errno.ENFILE):
            time.sleep(0.25)
        return
    try:
        sock.setblocking(False)
        conn = Conn(sock)
        count = sum(c.peer[1] == conn.peer[1] for c in conns)
        if len(conns) >= limit or count >= MAX_PER_UID:
            conn.send({"ok": False, "error": "too many gpuq connections"})
            sock.close()
            return
        sel.register(sock, selectors.EVENT_READ, conn)
        conns.add(conn)
    except OSError:
        sock.close()


def serve(
    daemon: DaemonEndpoint,
    path: str | Path | None = None,
    clock: Callable[[], float] = time.time,
    stop: threading.Event | None = None,
) -> int:
    """Bind the SEQPACKET socket and run the single-threaded daemon event loop."""
    if stop is None:
        stop_event = threading.Event()

        def _handle_stop(_signum: int, _frame: Any) -> None:
            stop_event.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, _handle_stop)
        stop = stop_event
    daemon.recover(clock())
    sock_path = Path(path or protocol.SOCKET_PATH)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    sock_path.unlink(missing_ok=True)
    conns: set[Conn] = set()
    # At most one socket and three queued terminal descriptors per client.
    soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    limit = min(MAX_CLIENTS, (soft - 32) // 4)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener, selectors.DefaultSelector() as sel:
        listener.bind(str(sock_path))
        sock_path.chmod(0o666)
        listener.listen(64)
        listener.setblocking(False)
        sel.register(listener, selectors.EVENT_READ)
        try:
            while not stop.is_set():
                for key, _ in sel.select(1):
                    if key.data is not None:
                        _serve_one(daemon, key.data, clock())
                    else:
                        _accept_client(listener, sel, conns, limit)
                for conn in list(conns):
                    if conn.alive and (conn.job in daemon.clients or time.monotonic() < conn.expires):
                        continue
                    conns.remove(conn)
                    sel.unregister(conn.sock)
                    conn.sock.close()
                    daemon.disconnected(conn, clock())
                daemon.tick(clock())
        finally:
            for conn in conns:
                conn.sock.close()
            for fds in daemon.fds.values():
                for fd in fds:
                    os.close(fd)
            sock_path.unlink(missing_ok=True)
    return 0
