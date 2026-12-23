#!/usr/bin/env python3
"""Send rebuilt-server account credentials and SSH-key setup instructions.

Reads usernames and provisional passwords from a root-only file (default:
/root/initial-passwords.txt), resolves authoritative recipient emails from
/etc/passwd GECOS subfield 5, and delivers via Ruqola's root-only 0600
/etc/ruqola/smtp.toml mailer.

Defaults to DRY RUN (prints matched users and a redacted sample email without
sending or printing any passwords). Pass --send to actually deliver mail, and
delete the provisional password file immediately afterward.

Examples (run as root on the server):
  # 1. Dry-run preview (sends nothing)
  sudo python3 scripts/04-send-credentials.py --host <server-host> --skip admin1,admin2

  # 2. Deliver emails to all selected users
  sudo python3 scripts/04-send-credentials.py --host <server-host> --skip admin1,admin2 --send
"""

from __future__ import annotations

import argparse
import os
import pwd
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/ruqola/current")

from ruqola.mail import Mailer, MailError, email_for_user, full_name_for_user  # noqa: E402
from ruqola.policy import USERS  # noqa: E402

_LINE_RE = re.compile(r"^([a-z_][a-z0-9_-]{0,31})(?:[:\t,]\s*|\s*=\s*|\s+)(\S.*)$")
_HEADER_WORDS = frozenset({"user", "username", "account", "login"})


def parse_password_file(path: Path) -> tuple[list[tuple[str, str]], list[int]]:
    """Parse (username, password) pairs without echoing secrets on error."""
    entries: list[tuple[str, str]] = []
    bad_lines: list[int] = []
    seen: set[str] = set()
    text = path.read_text(encoding="utf-8")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if not match:
            bad_lines.append(lineno)
            continue
        user, pw = match.group(1), match.group(2).strip()
        if lineno == 1 and user.lower() in _HEADER_WORDS:
            continue
        if not pw or user in seen:
            bad_lines.append(lineno)
            continue
        seen.add(user)
        entries.append((user, pw))
    return entries, bad_lines


def build_email_body(fullname: str, username: str, password: str, host: str) -> str:
    """Render the welcome + provisional password + ssh-copy-id setup email."""
    return (
        f"Hello {fullname},\n\n"
        "The lab GPU server (Ruqola / mjolnir) has been rebuilt and your account is ready.\n\n"
        f"  Host:                 {host}\n"
        f"  Username:             {username}\n"
        f"  Provisional password: {password}\n\n"
        "1. First login & change your password\n"
        "   If SSH warns about a changed host key (expected after a rebuild), clear the old entry first:\n"
        f"     ssh-keygen -R {host}\n"
        "   Then log in and change your password immediately (run `passwd` if not prompted):\n"
        f"     ssh {username}@{host}\n\n"
        "2. Set up SSH key login (recommended — avoids password logins & future password resets)\n"
        "   From your laptop/workstation:\n"
        "   - Generate an SSH key if you do not already have one:\n"
        "       ssh-keygen -t ed25519\n"
        "   - Copy your public key to the server (macOS / Linux / WSL):\n"
        f"       ssh-copy-id -i ~/.ssh/id_ed25519.pub {username}@{host}\n"
        "   - Or from Windows PowerShell:\n"
        f'       type $env:USERPROFILE\\.ssh\\id_ed25519.pub | ssh {username}@{host} '
        '"mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"\n'
        "   Once your SSH key works, you will not need to enter a password again (and key-only\n"
        "   SSH may be enforced later for security).\n\n"
        "3. Key reminders on the rebuilt server\n"
        "   - Use `gpuq` for all GPU jobs (`gpuq submit`, `gpuq shell`, `gpuq status`).\n"
        "   - /home has a 90 GiB soft / 100 GiB hard quota; keep datasets, checkpoints, and\n"
        f"     caches under /scratch/users/{username}/ (180-day inactivity policy, 14-day email notice).\n"
        f"   - Documentation: {USERS.docs_url}\n\n"
        "Best,\n"
        "Ruqola System Administrators\n"
    )


def _csv_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {x.strip() for x in raw.split(",") if x.strip()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", required=True, help="Server IP or hostname to include in the email.")
    ap.add_argument(
        "--file",
        type=Path,
        default=Path("/root/initial-passwords.txt"),
        help="Path to provisional password file (default: /root/initial-passwords.txt).",
    )
    ap.add_argument(
        "--subject",
        default="[Ruqola] Your Rebuilt Server Account & SSH Setup",
        help="Email subject line.",
    )
    ap.add_argument("--only", help="Comma-separated usernames to include.")
    ap.add_argument("--skip", help="Comma-separated usernames to exclude.")
    ap.add_argument(
        "--send",
        action="store_true",
        help="Actually send emails (omit for safe dry-run preview).",
    )
    args = ap.parse_args(argv)

    if os.geteuid() != 0:
        print("Run as root (needs /root/initial-passwords.txt and /etc/ruqola/smtp.toml).", file=sys.stderr)
        return 1
    if not args.file.is_file():
        print(f"Password file not found: {args.file}", file=sys.stderr)
        return 1

    entries, bad_lines = parse_password_file(args.file)
    if bad_lines:
        print(
            f"Refused: could not parse line(s) {bad_lines} in {args.file} "
            "(expected 'username:password' or whitespace/comma/tab separated; no secrets printed).",
            file=sys.stderr,
        )
        return 2

    only_set = _csv_set(args.only)
    skip_set = _csv_set(args.skip)
    selected = [
        (u, pw) for u, pw in entries
        if (not only_set or u in only_set) and (u not in skip_set)
    ]
    if not selected:
        print("No matching users selected.", file=sys.stderr)
        return 2

    plan: list[tuple[str, str, str, str]] = []
    errors: list[str] = []
    for user, pw in selected:
        try:
            pwd.getpwnam(user)
        except KeyError:
            errors.append(f"{user}: Unix account does not exist")
            continue
        email = email_for_user(user)
        if not email:
            errors.append(f"{user}: missing GECOS subfield-5 email")
            continue
        plan.append((user, full_name_for_user(user), email, pw))

    if errors:
        print("Refused due to unresolved recipient(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    mailer = Mailer.from_path(dry_run=not args.send)
    if not mailer.enabled:
        print("SMTP mail is not configured (/etc/ruqola/smtp.toml).", file=sys.stderr)
        return 1

    mode = "LIVE SEND" if args.send else "DRY RUN (pass --send to deliver)"
    print(f"=== {mode} ({len(plan)} recipient(s), host={args.host}) ===")
    for user, fullname, email, pw in plan:
        print(f"  {user:<14s}  {fullname:<22s}  <{email}>  (pw_len={len(pw)})")

    if not args.send:
        u0, fn0, em0, _ = plan[0]
        print("\n--- Sample email (password redacted) ---")
        print(f"To: {em0}")
        print(f"Subject: {args.subject}\n")
        print(build_email_body(fn0, u0, "<PROVISIONAL_PASSWORD>", args.host))
        print("Dry run complete. Re-run with --send to deliver.")
        return 0

    sent = 0
    failed = 0
    for idx, (user, fullname, email, pw) in enumerate(plan):
        body = build_email_body(fullname, user, pw, args.host)
        try:
            mailer.send_address(email, args.subject, body)
            print(f"SENT  {user:<14s} -> {email}")
            sent += 1
        except MailError as exc:
            print(f"FAIL  {user:<14s} -> {email}: {exc}", file=sys.stderr)
            failed += 1
        if idx + 1 < len(plan):
            time.sleep(0.5)

    print(f"\nDone: {sent} sent, {failed} failed.")
    if failed == 0:
        print(f"Remember to remove the provisional password file: sudo rm -f {args.file}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
