"""CLI handlers for gpuq submit and gpuq shell.

An attached submit passes stdin, stdout, and stderr to gpuqd with the request
so the job writes directly to the caller's terminal. The client waits for
lifecycle events, forwards terminal signals, reconnects across daemon restarts,
and exits with the job's exit code (or 128 + signal).
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import pwd
import shlex
import signal
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from types import FrameType
from typing import Any, cast

from ruqola.gpuq.cli.common import connect, die, reply_error_code
from ruqola.gpuq.daemon import protocol

# gpuqd allows a returning attached client 120 s after a daemon restart.
RECONNECT_FOR_S = 100


class Waiter:
    """Client session loop for an attached job or interactive GPU shell."""

    def __init__(self, sock: socket.socket, job: int, mode: str) -> None:
        self.sock: socket.socket = sock
        self.job: int = job
        self.mode: str = mode
        self.started: float | None = None

    def wait(self) -> int:
        """Install signal handlers and process job events until completion."""
        self._set_forward_signals(True)
        if self.mode == "shell":
            signal.signal(signal.SIGWINCH, self._winch)
        while True:
            try:
                ev: dict[str, Any] | None = protocol.reply(self.sock)
            except (ValueError, protocol.Closed, OSError):
                ev = self._come_back()
                if ev is None:
                    continue
            done = self.show(ev)
            if done is not None:
                return done

    def show(self, ev: Mapping[str, Any]) -> int | None:
        """Format one daemon event; return an exit code once the job finishes."""
        kind = ev.get("event")
        if kind == "queued" and ev.get("kind") == "room":
            say(f"job {self.job} {_room(ev)}. Ctrl-C cancels (or `gpuq kill {self.job}`).")
            return None
        if kind == "queued":
            free = ev.get("free")
            need = ev.get("need")
            say(
                f"job {self.job} queued: needs {need} card(s), {free} free"
                f"{_placement(ev)}. Ctrl-C cancels (or `gpuq kill {self.job}`)."
            )
            return None
        if kind == "started":
            self.started = time.time()
            cards = cast(Sequence[int] | None, ev.get("cards"))
            say(f"job {self.job} starting on GPU(s) {_cards(cards)}{_joined(ev)}.")
            return None
        if kind == "error":
            say(str(ev.get("message", "error")))
            return None
        if kind == "cancelled":
            say(str(ev.get("message") or "cancelled while queued."))
            raw_exit = ev.get("exit")
            return 1 if raw_exit is None else int(raw_exit)
        if kind == "ended":
            return self._show_ended(ev)
        return None

    def _show_ended(self, ev: Mapping[str, Any]) -> int:
        raw_rc = ev.get("exit")
        rc = None if raw_rc is None else int(raw_rc)
        reason = ev.get("reason")
        started = ev.get("started")
        ended = ev.get("ended")
        if started and ended:
            dur_s = float(ended) - float(started)
            ran = timedelta(seconds=int(dur_s))
            cards = cast(Sequence[int] | None, ev.get("cards"))
            hours = dur_s / 3600 * len(cards or ())
            say(
                f"job {self.job} {reason}: ran {ran} on GPU(s) {_cards(cards)}, "
                f"{hours:.2f} GPU-hours recorded (exit {rc})."
            )
        else:
            say(f"job {self.job} {reason} (exit {rc}).")
        return 1 if rc is None else rc

    def _forward(self, sig: int, _frame: FrameType | None) -> None:
        try:
            protocol.send(self.sock, {"op": "signal", "sig": int(sig)})
        except OSError:
            # Socket disconnect is handled by the main wait loop via reconnect.
            return

    def _winch(self, _sig: int, _frame: FrameType | None) -> None:
        try:
            protocol.send(self.sock, {"op": "winch"})
        except OSError:
            # Socket disconnect is handled by the main wait loop via reconnect.
            return

    def _try_attach(self) -> tuple[dict[str, Any] | None, socket.socket | None]:
        sock: socket.socket | None = None
        try:
            sock = protocol.connect()
            protocol.send(sock, {"op": "attach", "job": self.job}, [0, 1, 2])
            reply = protocol.reply(sock)
        except (OSError, ValueError, protocol.Closed):
            if sock is not None:
                sock.close()
            return None, None
        return reply, sock

    def _set_forward_signals(self, forward: bool) -> None:
        if forward:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, self._forward)
            return
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)

    def _come_back(self) -> dict[str, Any] | None:
        """Reconnect to gpuqd after a restart and reattach to the running job."""
        self._set_forward_signals(False)
        say("lost contact with gpuqd; reconnecting ...")
        with contextlib.suppress(OSError):
            self.sock.close()
        give_up = time.time() + RECONNECT_FOR_S
        while time.time() < give_up:
            time.sleep(1)
            reply, sock = self._try_attach()
            if reply is None or sock is None:
                continue
            if not reply.get("ok"):
                sock.close()
                die(f"gpuqd no longer knows job {self.job}: {reply.get('error')}")
            self.sock = sock
            self._set_forward_signals(True)
            state = str(reply["state"])
            say(f"reconnected; job {self.job} is {state}.")
            if state == "ended":
                return {
                    "event": "ended",
                    "exit": reply.get("exit"),
                    "reason": reply.get("reason"),
                }
            return None
        die(
            f"could not reach gpuqd for {RECONNECT_FOR_S} s; job {self.job} is stopped "
            "once gpuqd is back, since its terminal is gone."
        )


def say(msg: str) -> None:
    """Print a gpuq lifecycle message to stderr."""
    print(f"[gpuq] {msg}", file=sys.stderr, flush=True)


def command_of(args: argparse.Namespace) -> list[str]:
    """Extract the target command argv from positional args or --command."""
    raw_cmd = cast(list[str], args.cmd_args) if args.cmd_args else []
    cmd: list[str] = [str(part) for part in raw_cmd]
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    command_str: str | None = args.command
    if command_str:
        if cmd:
            die("give the command either after `--` or via --command, not both.")
        cmd = shlex.split(command_str)
    if not cmd:
        die("no command given. Use:  gpuq submit [opts] -- COMMAND ARGS...")
    return cmd


def gpus_of(args: argparse.Namespace) -> tuple[int, list[int] | None]:
    """Parse requested GPU count and optional --devices list."""
    raw_devices: str | None = getattr(args, "devices", None)
    gpus_arg: int | None = args.gpus
    if raw_devices:
        try:
            devices = sorted({int(x) for x in raw_devices.split(",") if x.strip()})
        except ValueError:
            die(f"--devices must be comma-separated GPU indices, got {raw_devices!r}")
        if not devices:
            die("--devices was given but empty")
        if gpus_arg is not None and gpus_arg != len(devices):
            die(
                f"--devices {raw_devices} implies -g {len(devices)}; "
                "drop -g or make them match."
            )
        return len(devices), devices
    return (1 if gpus_arg is None else gpus_arg), None


def cmd_submit(args: argparse.Namespace) -> int:
    """Submit a command to gpuqd in attached or detached mode."""
    cmd = command_of(args)
    gpus, devices = gpus_of(args)
    max_share: float | None = args.max_share
    if max_share is not None and (not math.isfinite(max_share) or max_share <= 0):
        die("--max-share must be more than 0 card-hours.")
    req: dict[str, Any] = {
        "op": "submit",
        "argv": cmd,
        "gpus": gpus,
        "mem_gb": args.memory,
        "name": args.name,
        "notify": bool(args.notify),
        "devices": devices,
        "max_share": max_share,
        "mode": "detached" if args.detach else "attached",
    }
    return run(req)


def cmd_shell(args: argparse.Namespace) -> int:
    """Start an interactive shell job allocated through gpuqd."""
    shell = os.environ.get("SHELL")
    if not shell:
        try:
            shell = pwd.getpwuid(os.getuid()).pw_shell
        except KeyError:
            shell = "/bin/bash"
    if not os.isatty(0) or not os.isatty(1):
        die("gpuq shell needs a terminal; use `gpuq submit` for scripts.")
    gpus, devices = gpus_of(args)
    req: dict[str, Any] = {
        "op": "submit",
        "argv": [shell],
        "gpus": gpus,
        "mem_gb": args.memory,
        "devices": devices,
        "name": args.name or "shell",
        "mode": "shell",
    }
    return run(req)


def run(req: dict[str, Any]) -> int:
    """Populate caller environment and working directory, then submit to gpuqd."""
    req.update(env=dict(os.environ), cwd=os.getcwd())
    detached = req["mode"] == "detached"
    with connect() as sock:
        return _submit(sock, req, detached)


def _submit(sock: socket.socket, req: dict[str, Any], detached: bool) -> int:
    fds = [] if detached else [0, 1, 2]
    try:
        protocol.send(sock, req, fds)
        reply = protocol.reply(sock)
    except (OSError, ValueError, protocol.Closed) as err:
        die(f"gpuqd did not take the job: {err}")
    if not reply.get("ok"):
        die(str(reply.get("error") or "gpuqd refused the job"), reply_error_code(reply))
    job = int(reply["job"])
    if detached:
        log_path = reply.get("log")
        return _detached(sock, job, None if log_path is None else str(log_path))
    waiter = Waiter(sock, job, str(req["mode"]))
    try:
        return waiter.wait()
    finally:
        waiter.sock.close()


def _detached(sock: socket.socket, job: int, log: str | None) -> int:
    try:
        ev: dict[str, Any] = protocol.reply(sock)
    except (OSError, ValueError, protocol.Closed):
        ev = {}
    if ev.get("event") == "started":
        cards = cast(Sequence[int] | None, ev.get("cards"))
        say(f"job {job} started on GPU(s) {_cards(cards)}{_joined(ev)}; output: {log}")
    elif ev.get("event") == "queued":
        say(f"job {job} queued{_placement(ev)}; output will go to {log}")
    else:
        say(f"job {job} submitted; output: {log}")
    print(job)
    return 0


def _when(t: float | None) -> str:
    return datetime.fromtimestamp(t).strftime("%a %H:%M") if t else "?"


def _cards(cards: Sequence[int] | None) -> str:
    return ",".join(str(c) for c in cards or ())


def _joined(ev: Mapping[str, Any]) -> str:
    if not ev.get("joined"):
        return ""
    deadline = ev.get("deadline")
    ts = float(deadline) if isinstance(deadline, (int, float)) else None
    return (
        f", beside your job(s) there. It must end by {_when(ts)}, when they "
        "reach their 48 h"
    )


def _room(ev: Mapping[str, Any]) -> str:
    cards = cast(Sequence[int] | None, ev.get("cards"))
    return (
        f"joins your GPU {_cards(cards)} once {float(ev['need_gb']):g} GB is free there "
        f"({float(ev['free_gb']):.0f} GB is now). It does not wait in line"
    )


def _placement(ev: Mapping[str, Any]) -> str:
    kind = ev.get("kind")
    if kind == "room":
        return f": {_room(ev)}"
    if kind == "promise":
        ts = float(ev["t"]) if isinstance(ev.get("t"), (int, float)) else None
        cards = cast(Sequence[int] | None, ev.get("cards"))
        return (
            f". Promised: starts by {_when(ts)} on GPUs {_cards(cards)}. "
            "It can only get earlier"
        )
    if kind == "estimate" and ev.get("t"):
        return f". Estimate: ~{_when(float(ev['t']))}"
    if kind == "impossible":
        return ". This host cannot run it as asked"
    return ""
