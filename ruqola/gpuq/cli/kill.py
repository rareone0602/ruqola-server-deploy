"""CLI handler for gpuq kill."""

from __future__ import annotations

import argparse
import sys
from typing import Any, cast

from ruqola.gpuq.cli.common import ask, die


def cmd_kill(args: argparse.Namespace) -> int:
    """Cancel queued jobs or stop running jobs owned by the caller."""
    raw_ids = cast(list[int], args.job_id) if args.job_id else []
    ids: list[int] = [int(jid) for jid in raw_ids]
    mine = bool(args.mine)
    if not ids and not mine:
        die("kill: provide a job ID (see `gpuq status`), e.g. `gpuq kill 12345`, or use --mine.")
    reply = ask({"op": "kill", "jobs": ids, "mine": mine})
    results = cast(list[dict[str, Any]], reply["results"])
    if mine and not results:
        print("you have no running or queued jobs.")
    failed = 0
    for res in results:
        ok = bool(res["ok"])
        print(str(res["message"]), file=sys.stdout if ok else sys.stderr)
        if not ok:
            failed += 1
    return 1 if failed else 0
