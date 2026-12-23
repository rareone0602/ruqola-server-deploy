"""Root-only acceptance checks for two idle cards on an isolated host."""

from __future__ import annotations

import argparse
import os
import pty
import pwd
import secrets
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from ruqola.gpuq.daemon import protocol
from ruqola.gpuq.daemon.confine import PROBE, parse_probe
from ruqola.gpuq.daemon.devices import device_minors
from ruqola.gpuq.daemon.jobs import exit_of
from ruqola.gpuq.daemon.launch import identity
from ruqola.gpuq.daemon.nvsmi import IDLE_MB, read_cards, read_procs
from ruqola.gpuq.daemon.runner import SystemdRunner, matches
from ruqola.gpuq.daemon.store import Store

NCCL = """
import torch
import torch.distributed as dist
assert torch.cuda.device_count() == 2
dist.init_process_group("nccl")
torch.cuda.set_device(dist.get_rank())
x = torch.ones(1024, device="cuda")
dist.all_reduce(x)
assert (x == 2).all()
dist.destroy_process_group()
"""
CHECKS = ("identity", "cuda", "smi", "nccl", "stop", "deadline", "detached", "shell")


def _build_smoke_args(script: Path, python: str) -> dict[str, list[str]]:
    return {
        "identity": ["sh", "-c", 'id -un; pwd; echo "$SMOKE"; umask; ulimit -n; exit 3'],
        "cuda": [sys.executable, "-I", "-c", PROBE],
        "smi": ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        "nccl": [
            python,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(script),
        ],
        "stop": ["sleep", "60"],
        "deadline": ["sleep", "60"],
        "detached": ["id", "-un"],
        "shell": ["sh", "-c", 'test -t 0 && read x && test "$x" = hello'],
    }


def _evaluate_smoke_result(
    name: str,
    result: tuple[int | None, str],
    text: str,
    user: str,
    home: str,
    uid: int,
    uuids: Sequence[str],
    log: Path,
) -> bool:
    if name == "identity":
        return result == (3, "failed") and text.splitlines() == [user, home, "a b", "0027", "4096"]
    if name in ("stop", "deadline"):
        return result == (143, "killed" if name == "stop" else "timed_out")
    if result != (0, "completed"):
        return False
    if name == "cuda":
        answer = parse_probe({"rc": 0, "out": text})
        return bool(answer and sorted(answer["uuids"]) == sorted(uuids))
    if name == "smi":
        return sorted(text.splitlines()) == sorted(uuids)
    if name == "detached":
        return log.stat().st_uid == uid and log.read_text(encoding="utf-8").strip() == user
    return True


def check(
    name: str,
    store: Store,
    runner: SystemdRunner,
    owner: list[int | str],
    cards: list[int],
    uuids: Sequence[str],
    minors: Sequence[int],
    python: str,
) -> bool:
    """Execute one smoke acceptance check against real systemd units."""
    uid = int(owner[0])
    user = str(owner[1])
    gid = int(owner[2])
    home = str(owner[3])
    jid = 10**9 + secrets.randbelow(10**9)
    mode = name if name in ("shell", "detached") else "attached"
    log = store.root / "logs" / "job.log"
    script = store.root / "nccl.py"
    script.write_text(NCCL, encoding="utf-8")
    script.chmod(0o644)
    args = _build_smoke_args(script, python)
    now = time.time()
    job: dict[str, Any] = {
        "owner": owner,
        "uid": uid,
        "user": user,
        "gid": gid,
        "id": jid,
        "cards": cards,
        "mode": mode,
        "description": f"gpuq smoke {jid}",
        "argv": args[name],
        "cwd": home,
        "umask": 0o027,
        "env": {"PATH": "/usr/bin:/bin", "HOME": home, "SMOKE": "a b"},
        "limits": {"LimitNOFILE": "4096:8192"},
        "deadline": now + (3 if name == "deadline" else 120),
        "log": str(log) if mode == "detached" else None,
    }
    store.save(job)
    with tempfile.TemporaryFile() as out, open(os.devnull, "rb") as null:
        fds = [null.fileno(), out.fileno(), 2]
        master = slave = -1
        if mode == "shell":
            master, slave = pty.openpty()
            fds = [slave, slave, slave]
        try:
            helper = runner.start(job, minors, fds, now)
            if name == "stop":
                time.sleep(2)
                if not matches(job, (runner.units() or {}).get(jid, {})) or not runner.stop(jid):
                    return False
            if mode == "shell":
                time.sleep(1)
                os.write(master, b"hello\r")
            if helper is not None:
                helper.wait(timeout=140)
            rep: dict[str, Any] | None = None
            for _ in range(100):
                rep = store.read_exit(jid)
                if rep is not None:
                    break
                time.sleep(0.1)
            if rep is None:
                return False
            result = exit_of(rep)
            out.seek(0)
            text = out.read().decode("utf-8", errors="replace").strip()
            return _evaluate_smoke_result(name, result, text, user, home, uid, uuids, log)
        finally:
            if mode == "shell":
                os.close(master)
                os.close(slave)


def _warn_if_gpuqd_active() -> None:
    try:
        protocol.call({"op": "config"}, timeout=2.0)
    except (OSError, ValueError, protocol.Closed):
        return
    print(
        "warning: gpuqd is active; smoke units in gpuq.slice will briefly pause "
        "gpuqd dispatch while running",
        file=sys.stderr,
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for root-only two-GPU smoke verification."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="0,1")
    ap.add_argument("--user", default=os.getenv("SUDO_USER"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--only", default=",".join(CHECKS))
    args = ap.parse_args(argv)
    if os.geteuid() or not args.user:
        print("needs root and --user NAME", file=sys.stderr)
        return 2
    chosen = args.only.split(",")
    if not set(chosen) <= set(CHECKS):
        print("unknown smoke check", file=sys.stderr)
        return 2
    try:
        cards = [int(c) for c in args.cards.split(",")]
    except ValueError:
        cards = []
    info = read_cards()
    if not info or len(cards) != 2 or len(set(cards)) != 2 or not set(cards) <= info.keys():
        print("give two different cards that nvidia-smi lists", file=sys.stderr)
        return 2
    procs = read_procs(info)
    if procs is None:
        print("GPU process list unavailable", file=sys.stderr)
        return 2
    busy = sorted(
        {p.card for p in procs if p.card in cards}
        | {c for c in cards if info[c].used_mb > IDLE_MB}
    )
    if busy:
        print(f"GPU {busy} has processes on it or memory in use", file=sys.stderr)
        return 2
    table = device_minors()
    if not table or set(table) != {c.uuid for c in info.values()}:
        return 2
    _warn_if_gpuqd_active()
    uuids = [info[c].uuid for c in cards]
    owner = identity(pwd.getpwnam(args.user).pw_uid)
    with tempfile.TemporaryDirectory() as tmp, closing(Store(tmp)) as store:
        store.prepare()
        store.root.chmod(0o755)
        folder = store.root / "logs"
        folder.mkdir()
        os.chown(folder, int(owner[0]), int(owner[2]))
        runner = SystemdRunner(store, lib=str(Path(__file__).resolve().parents[3]))
        passed = True
        for name in chosen:
            ok = check(name, store, runner, owner, cards, uuids, [table[u] for u in uuids], args.python)
            print("PASS" if ok else "FAIL", name, flush=True)
            passed &= ok
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
