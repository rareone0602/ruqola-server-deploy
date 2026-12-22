"""Verify systemd DevicePolicy GPU confinement on a host without allocating VRAM."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from ruqola.gpuq.daemon.devices import device_minors, device_properties
from ruqola.gpuq.daemon.nvsmi import Card, read_cards


def format_uuid(raw: Iterable[int]) -> str:
    """Format CUDA's 16 UUID bytes in nvidia-smi's canonical spelling."""
    h = bytes(raw).hex()
    return f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


PROBE = (
    "from __future__ import annotations\n"
    "from collections.abc import Iterable\n\n"
    + inspect.getsource(format_uuid)
    + """
import ctypes, json
out = {"init": None, "uuids": []}
cu = ctypes.CDLL("libcuda.so.1")
out["init"] = cu.cuInit(0)
if out["init"] == 0:
    n = ctypes.c_int()
    cu.cuDeviceGetCount(ctypes.byref(n))
    for i in range(n.value):
        d = ctypes.c_int()
        cu.cuDeviceGet(ctypes.byref(d), i)
        u = (ctypes.c_ubyte * 16)()
        cu.cuDeviceGetUuid(u, d)
        out["uuids"].append(format_uuid(u))
print(json.dumps(out))
"""
)

CUDA_SUCCESS, CUDA_ERROR_NO_DEVICE = 0, 100


def unit_argv(
    user: str,
    minors: Iterable[int] | None = None,
    env: Mapping[str, str] | None = None,
    program: Sequence[str] | None = None,
) -> list[str]:
    """Build systemd-run command line for one confinement probe run."""
    argv = ["systemd-run", "--quiet", "--wait", "--pipe", "--collect", f"--uid={user}"]
    if minors is not None:
        argv += [f"--property={p}" for p in device_properties(minors)]
    argv += [f"--setenv={k}={v}" for k, v in (env or {}).items()]
    return argv + ["--"] + list(program or [sys.executable, "-c", PROBE])


def _run(argv: Sequence[str]) -> dict[str, Any]:
    try:
        r = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=120,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"rc": None, "out": "", "err": str(e)}
    return {"rc": r.returncode, "out": r.stdout, "err": r.stderr[-2000:]}


def parse_probe(res: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract JSON answer from a CUDA confinement probe run."""
    if res.get("rc") != 0:
        return None
    for line in reversed(str(res.get("out", "")).splitlines()):
        if line.startswith("{"):
            try:
                ans: Any = json.loads(line)
            except json.JSONDecodeError:
                return None
            if not isinstance(ans, dict):
                return None
            ans_dict = cast(dict[str, Any], ans)
            if ans_dict.get("init") in (CUDA_SUCCESS, CUDA_ERROR_NO_DEVICE) and isinstance(
                ans_dict.get("uuids"), list
            ):
                return ans_dict
            return None
    return None


def _smi(res: Mapping[str, Any]) -> list[tuple[str, str]] | None:
    if res.get("rc") != 0:
        return None
    rows = [line.split(",") for line in str(res.get("out", "")).splitlines() if "GPU-" in line]
    return [(r[0].strip(), r[1].strip()) for r in rows if len(r) == 2]


def verdicts(
    results: Mapping[str, Mapping[str, Any]],
    cards: Mapping[int, Card],
    card: int,
    other: int,
) -> list[tuple[str, bool, Any]]:
    """Evaluate the four confinement checks and return [(description, passed, observed)]."""
    everyone = [c.uuid for _, c in sorted(cards.items())]
    mine, theirs = cards[card].uuid, cards[other].uuid
    seen = {k: parse_probe(results[k]) for k in ("open", "confined", "rebind")}
    uuids = {k: (v["uuids"] if v else None) for k, v in seen.items()}
    smi = _smi(results["smi"])
    return [
        (
            "CUDA sees every card with no device list (the probe works)",
            uuids["open"] == everyone,
            uuids["open"],
        ),
        (
            f"CUDA sees only GPU {card} when the job is given GPU {card}",
            uuids["confined"] == [mine],
            uuids["confined"],
        ),
        (
            f"Inside that job, GPU {other} asked for by UUID is out of reach",
            uuids["rebind"] is not None and theirs not in uuids["rebind"],
            seen["rebind"],
        ),
        (
            f"Inside that job, nvidia-smi works and lists only GPU {card}",
            smi is not None and [u for _, u in smi] == [mine],
            smi,
        ),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for root-only GPU confinement verification."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument(
        "--user",
        default=os.environ.get("SUDO_USER"),
        help="the account the test jobs run as (default: whoever ran sudo)",
    )
    ap.add_argument("--card", type=int, default=0, help="the card the test job is given")
    ap.add_argument("--other", type=int, default=1, help="a card it must not reach")
    args = ap.parse_args(argv)
    if os.geteuid() != 0:
        print("needs root: run it with sudo", file=sys.stderr)
        return 2
    if not args.user:
        print("say which account to test as: --user NAME", file=sys.stderr)
        return 2
    cards = read_cards()
    if cards is None or args.card not in cards or args.other not in cards:
        print("nvidia-smi did not list both cards", file=sys.stderr)
        return 2
    minors = device_minors()
    if minors is None or cards[args.card].uuid not in minors:
        print("the driver's table in /proc/driver/nvidia/gpus is unreadable", file=sys.stderr)
        return 2
    mine = [minors[cards[args.card].uuid]]
    print(f"GPU {args.card} is /dev/nvidia{mine[0]}")
    smi = shutil.which("nvidia-smi") or "/usr/bin/nvidia-smi"
    runs = {
        "open": unit_argv(args.user),
        "confined": unit_argv(args.user, mine),
        "rebind": unit_argv(
            args.user,
            mine,
            env={"CUDA_VISIBLE_DEVICES": cards[args.other].uuid},
        ),
        "smi": unit_argv(
            args.user,
            mine,
            program=[smi, "--query-gpu=index,uuid", "--format=csv,noheader"],
        ),
    }
    results = {k: _run(v) for k, v in runs.items()}
    checks = verdicts(results, cards, args.card, args.other)
    for name, ok, seen in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}\n      saw: {seen}")
    for k, r in results.items():
        if r["rc"] not in (0,) and str(r["err"]).strip():
            print(f"      [{k}] exit {r['rc']}: {str(r['err']).strip().splitlines()[-1]}")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
