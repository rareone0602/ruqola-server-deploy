"""Read the private systemd credential as the job user, then exec the user command."""

from __future__ import annotations

import json
import os
import pwd
import signal
import sys
from collections.abc import Sequence
from typing import Any


def identity(uid: int) -> list[int | str]:
    """Return an account/home fingerprint tuple that detects UID reuse or home swaps."""
    pw = pwd.getpwuid(uid)
    home = os.stat(pw.pw_dir)
    if pw.pw_uid != uid or pwd.getpwnam(pw.pw_name).pw_uid != uid or home.st_uid != uid:
        raise ValueError("account or home owner changed")
    return [uid, pw.pw_name, pw.pw_gid, pw.pw_dir, home.st_dev, home.st_ino]


def _to_log(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    for x in (fd, null):
        if x > 2:
            os.close(x)


def main(argv: Sequence[str]) -> int:
    """Launch the job described by the systemd credential file."""
    path = argv[1] if len(argv) > 1 else os.path.join(os.environ["CREDENTIALS_DIRECTORY"], "job")
    with open(path, encoding="utf-8") as f:
        spec: dict[str, Any] = json.load(f)
    if "owner" in spec and identity(os.getuid()) != spec["owner"]:
        return 126
    log_path = spec.get("log")
    if isinstance(log_path, str) and log_path:
        try:
            _to_log(log_path)
        except OSError as e:
            print(f"gpuq: cannot write the log {log_path}: {e.strerror}", file=sys.stderr)
            return 1
    try:
        os.chdir(str(spec["cwd"]))
    except OSError as e:
        print(f"gpuq: cannot enter {spec['cwd']}: {e.strerror}", file=sys.stderr)
        return 1
    for s in (signal.SIGPIPE, signal.SIGXFSZ):
        signal.signal(s, signal.SIG_DFL)
    args: list[str] = list(spec["argv"])
    env: dict[str, str] = {str(k): str(v) for k, v in spec["env"].items()}
    try:
        os.execvpe(args[0], args, env)
    except FileNotFoundError:
        print(f"gpuq: {args[0]}: command not found", file=sys.stderr)
        return 127
    except OSError as e:
        print(f"gpuq: {args[0]}: {e.strerror}", file=sys.stderr)
        return 126


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
