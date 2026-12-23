"""Entry point and argument parser for the user gpuq CLI."""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Callable

from ruqola.gpuq.cli import history, kill, status, submit
from ruqola.gpuq.cli.common import ClientError

DESCRIPTION = """\
gpuq: the GPU queue on this host.

`gpuq submit` waits for card(s), then runs your command on them as you, in your
folder, with your environment, attached to your terminal. When more people want
cards than there are cards, whoever has used the fewest GPU-hours lately goes
first. If you hold no cards, your oldest job gets priority after 8 h of
waiting. A job needing 2+ cards keeps its reservation. Every job may run
up to 48 h.

A card your job is running on is yours: nobody else's job joins it. To run
more of your own jobs on it (a quick test beside your training, say), use
`--devices N`. That job skips the line, the card is charged once however many
of your jobs share it, and the job must end when your job(s) on card N reach
their 48 h."""

EPILOG = """\
examples:
  gpuq submit -- python train.py             one card to yourself
  gpuq submit -g 2 -- python x.py            two cards
  gpuq submit -m 30 -- python small.py       on one of your own cards if 30 GB is free there,
                                             else on a free card
  gpuq submit --devices 2 -m 10 -- python test.py
                                             add this job to card 2, which a job of yours
                                             is running on, once 10 GB is free there
  gpuq shell --devices 2                     a shell on your card 2, beside your job there
  gpuq submit --detach -- python train.py    return at once; output to ~/gpuq-logs/
  gpuq submit --max-share 40 -- python x.py  exit 75 if your recent GPU usage is >= 40 card-h
  gpuq shell                                 an interactive shell with a card
  gpuq status                                cards, running jobs, and the queue in order
  gpuq status --json                         machine-readable daemon status payload
  gpuq why 12345                             why that job is waiting
  gpuq share                                 your recent use and your place in line
  gpuq share --json                          machine-readable fair-share payload
  gpuq history                               your recent jobs from the ledger
  gpuq kill 12345                            stop or cancel your job

Run `gpuq <command> -h` for a command's options, e.g. `gpuq submit -h`.
"""

Handler = Callable[[argparse.Namespace], int]

HANDLERS: dict[str, Handler] = {
    "submit": submit.cmd_submit,
    "shell": submit.cmd_shell,
    "status": status.cmd_status,
    "why": status.cmd_why,
    "share": status.cmd_share,
    "history": history.cmd_history,
    "kill": kill.cmd_kill,
}


def parser() -> argparse.ArgumentParser:
    """Build the top-level ArgumentParser for the gpuq user CLI."""
    ap = argparse.ArgumentParser(
        prog="gpuq",
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(
        dest="action",
        metavar="{submit,shell,status,why,share,history,kill}",
        help="run `gpuq <command> -h` for that command's options",
    )

    p_submit = sub.add_parser("submit", help="Wait for card(s), then run a command on them.")
    _job_flags(p_submit)
    p_submit.add_argument(
        "--detach",
        action="store_true",
        help=(
            "Return at once. The job survives closing the terminal; its output "
            "goes to ~/gpuq-logs/JOB.log."
        ),
    )
    p_submit.add_argument(
        "--notify",
        action="store_true",
        help="Email your account's address when the job ends.",
    )
    p_submit.add_argument(
        "--max-share",
        type=float,
        default=None,
        metavar="CARD_HOURS",
        help=(
            "Refuse submission with exit code 75 when your recent discounted GPU usage "
            "is at or above CARD_HOURS."
        ),
    )
    p_submit.add_argument(
        "--command",
        default=None,
        help="The command as one string, split like a shell would (not run by one).",
    )
    p_submit.add_argument(
        "cmd_args",
        nargs=argparse.REMAINDER,
        help="The command and its arguments, after `--`.",
    )

    p_shell = sub.add_parser("shell", help="An interactive shell with card(s), through the queue.")
    _job_flags(p_shell)

    p_status = sub.add_parser("status", help="Cards, running jobs, and the queue in order.")
    p_status.add_argument(
        "--json",
        action="store_true",
        help="Print the daemon status payload as formatted JSON.",
    )

    p_why = sub.add_parser("why", help="Why a job is waiting, and when it should start.")
    p_why.add_argument("job_id", type=int)

    p_share = sub.add_parser("share", help="Your recent GPU use and your place in line.")
    p_share.add_argument("--user", default=None, help="Someone else's use instead of yours.")
    p_share.add_argument("--all", action="store_true", help="Everyone's recent use.")
    p_share.add_argument(
        "--json",
        action="store_true",
        help="Print the daemon share payload as formatted JSON.",
    )

    p_history = sub.add_parser("history", help="Your recent jobs from the ledger.")
    p_history.add_argument(
        "-n",
        "--limit",
        type=int,
        default=20,
        help="Show at most N records (default: 20; 0 = all).",
    )
    p_history.add_argument("--all", action="store_true", help="All users' jobs, not just yours.")
    p_history.add_argument("--user", default=None, help="Another user's jobs.")
    p_history.add_argument(
        "--events",
        action="store_true",
        help="Also show jobs that left the queue without running.",
    )
    p_history.add_argument(
        "--json",
        action="store_true",
        help="Print raw ledger records as JSON lines.",
    )

    p_kill = sub.add_parser("kill", help="Stop your running jobs or cancel your queued ones.")
    p_kill.add_argument("job_id", type=int, nargs="*", help="ID(s) of your job(s).")
    p_kill.add_argument(
        "--mine",
        action="store_true",
        help="Stop all your running jobs and cancel all your queued ones.",
    )
    return ap


def _job_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-g",
        "--gpus",
        type=int,
        default=None,
        help="Number of whole cards (default: 1).",
    )
    p.add_argument(
        "-m",
        "--memory",
        type=float,
        default=None,
        help=(
            "The GB of VRAM you need. With it, gpuq first tries the cards your "
            "own jobs are running on, and starts the job beside them where that "
            "much is measured free; if none has room, it gets a free card like "
            "any job, waiting in line if needed. Without it, the job gets a card "
            "to itself."
        ),
    )
    p.add_argument(
        "--devices",
        default=None,
        metavar="N[,N...]",
        help=(
            "Add this job to your card N: a GPU one of your jobs is running on "
            "(see `gpuq status`). It skips the line and starts once N has "
            "the -m GB free (at least 2 GB). The card is charged once, not per job. It "
            "must end when your job(s) on N reach their 48 h, and is cancelled "
            "if they end before there is room. A card you have no job on is "
            "refused: use -g for new cards. Inside the job, N is cuda:0."
        ),
    )
    p.add_argument("--name", default=None, help="A label shown in `gpuq status`.")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and execute the selected gpuq subcommand."""
    ap = parser()
    args = ap.parse_args(argv)
    action: str | None = args.action
    if not action:
        ap.print_help(sys.stderr)
        return 2
    try:
        rc = HANDLERS[action](args)
        sys.stdout.flush()
        return rc
    except ClientError as err:
        print(f"gpuq: {err}", file=sys.stderr)
        return err.code
    except BrokenPipeError:
        with contextlib.suppress(OSError):
            sys.stdout.close()
        return 141
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
