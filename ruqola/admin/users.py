"""Human account onboarding, batch CSV import, listing, and fail-closed deletion."""

from __future__ import annotations

import csv
import errno
import grp
import io
import logging
import os
import pwd
import re
import secrets
import shutil
import signal
import sqlite3
import stat
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ruqola.admin.state import AdminState
from ruqola.gpuq.daemon import protocol
from ruqola.mail import Mailer, MailError, MailSender, parse_gecos_email, parse_gecos_full_name
from ruqola.policy import PATHS, QUOTA, SCRATCH, USERS
from ruqola.sysops import (
    CommandResult,
    HostOps,
    RealHostOps,
    SysOpsError,
    atomic_write_text,
    file_lock,
    safe_rmtree_nofollow,
)

LOGGER = logging.getLogger(__name__)
_USERNAME_RE = re.compile(r"\A[a-z][a-z0-9_-]{0,31}\Z")
_EMAIL_RE = re.compile(r"\A[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\Z")
_CSV_REQUIRED = frozenset({"username", "fullname", "email"})
_CSV_ALLOWED = frozenset({"username", "fullname", "email", "password", "ssh_key"})
_FORBIDDEN_HOMES = frozenset(
    {"/", "/root", "/home", "/scratch", "/scratch/users", "/scratch/datasets"}
)
_PROC_ROOT = Path("/proc")
_RETRYABLE_DRAIN = ("draining", "retry", "cannot confirm unit termination")
_MISSING_LINGER = ("no such file", "not found", "does not exist", "no linger")
_NO_SESSION = ("not logged in", "no user", "not found", "no such user", "no sessions")


class UserAdminError(RuntimeError):
    """Raised when user validation, provisioning, draining, backup, or deletion fails."""


@dataclass(frozen=True)
class UserAddSpec:
    """Validated specification for creating a human research account."""

    username: str
    fullname: str
    email: str
    password: str | None = None
    ssh_key: str | None = None


def add_user(
    spec: UserAddSpec,
    *,
    host: HostOps | None = None,
    state: AdminState | None = None,
    mailer: MailSender | None = None,
    mail_password: bool = False,
    dry_run: bool = False,
    root: Path | None = None,
    mail_failures: list[str] | None = None,
) -> tuple[int, str | None]:
    """Create a human user account, directories, and disk quota, returning (uid, password)."""
    _, uid, pw = _provision_specs(
        [spec], host, state, mailer, mail_password, dry_run, root, None, mail_failures, None
    )[0]
    return (uid, pw)


def add_users_from_csv(
    csv_path: Path,
    *,
    host: HostOps | None = None,
    state: AdminState | None = None,
    mailer: MailSender | None = None,
    mail_password: bool = False,
    dry_run: bool = False,
    root: Path | None = None,
    check_csv_permissions: bool = True,
    expected_csv_uid: int | None = 0,
    generated_users: set[str] | None = None,
    mail_failures: list[str] | None = None,
    on_created: Callable[[str, int, str | None], None] | None = None,
) -> list[tuple[str, int, str | None]]:
    """Create multiple user accounts from a validated CSV batch file."""
    specs = _parse_add_csv(csv_path, check_csv_permissions, expected_csv_uid)
    return _provision_specs(
        specs, host, state, mailer, mail_password, dry_run, root, generated_users, mail_failures,
        on_created,
    )


def delete_users(
    usernames: Sequence[str],
    *,
    skip_backup: bool = False,
    host: HostOps | None = None,
    state: AdminState | None = None,
    drain_fn: Callable[[int], None] | None = None,
    lock_path: Path | None = None,
    root: Path | None = None,
    backup_timeout_s: float | None = 3600.0,
) -> list[str]:
    """Delete human accounts fail-closed under an exclusive lock; refuses invalid batches."""
    _validate_delete_targets(usernames)
    active_host, active_drain = host or RealHostOps(), drain_fn or _default_drain_uid
    eff_lock = lock_path or _under_root(PATHS.run_ruqola / "user-admin.lock", root)
    deleted: list[str] = []
    try:
        with file_lock(eff_lock), ExitStack() as stack:
            targets = _validate_delete_targets(usernames)
            st_db = state or stack.enter_context(
                AdminState(_under_root(PATHS.ruqola_state_dir, root))
            )
            for username, entry, groups in targets:
                _delete_one(
                    username, entry, groups, skip_backup, active_host, st_db,
                    active_drain, root, backup_timeout_s,
                )
                deleted.append(username)
    except SysOpsError as exc:
        raise UserAdminError(str(exc)) from exc
    return deleted


def read_delete_csv(csv_path: Path) -> list[str]:
    """Extract target usernames from a deletion CSV file."""
    text, _ = _read_csv(csv_path)
    rows = [r for r in csv.reader(io.StringIO(text, newline="")) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise UserAdminError(f"No usernames found in {str(csv_path)!r}")
    header = [c.strip().lower() for c in rows[0]]
    col = next((header.index(k) for k in ("username", "user") if k in header), 0)
    names = [r[col].strip() for r in rows[1:] if col < len(r) and r[col].strip()]
    if not names:
        raise UserAdminError(f"No usernames found in {str(csv_path)!r}")
    return names


def list_users(*, state: AdminState | None = None) -> list[dict[str, object]]:
    """Return structured metadata for all human accounts in the configured UID range."""
    retired: set[int] = state.retired_uids() if state is not None else set()
    entries = sorted(
        (e for e in pwd.getpwall() if USERS.uid_min <= e.pw_uid <= USERS.uid_max),
        key=lambda e: (e.pw_uid, e.pw_name),
    )
    records: list[dict[str, object]] = []
    for e in entries:
        groups = _groups_for_user(e.pw_name, e.pw_gid)
        notice = state.last_quota_notice(e.pw_name) if state is not None else None
        records.append({
            "username": e.pw_name,
            "uid": e.pw_uid,
            "gid": e.pw_gid,
            "fullname": parse_gecos_full_name(e.pw_name, e.pw_gecos),
            "email": parse_gecos_email(e.pw_gecos),
            "home": e.pw_dir,
            "shell": e.pw_shell,
            "groups": groups,
            "admin": any(g in USERS.admin_groups for g in groups),
            "retired_uid": e.pw_uid in retired,
            "last_quota_notice": notice[0] if notice is not None else None,
        })
    return records


def _under_root(path: Path, root: Path | None) -> Path:
    return path if root is None else root / path.relative_to("/")


def _run(
    host: HostOps, argv: Sequence[str], action: str, *, stdin_text: str | None = None,
    timeout: float | None = 60.0, ignore: Sequence[str] = (), redact: bool = False,
) -> CommandResult:
    try:
        res = host.run(argv, stdin_text=stdin_text, timeout=timeout)
    except SysOpsError as exc:
        if redact:
            raise UserAdminError(f"Failed to {action}: command execution error") from None
        raise UserAdminError(f"Failed to {action}: {exc}") from exc
    if res.returncode == 0 or (ignore and any(m in res.stderr.lower() for m in ignore)):
        return res
    if redact:
        raise UserAdminError(f"Failed to {action}: exit {res.returncode}")
    detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
    raise UserAdminError(f"Failed to {action}: {detail}")


def _lookup(username: str) -> pwd.struct_passwd | None:
    try:
        return pwd.getpwnam(username)
    except KeyError:
        return None


def _groups_for_user(username: str, gid: int) -> list[str]:
    names: set[str] = set()
    try:
        names.add(grp.getgrgid(gid).gr_name)
    except KeyError:
        pass
    names.update(g.gr_name for g in grp.getgrall() if username in g.gr_mem)
    return sorted(names)


def _read_csv(csv_path: Path) -> tuple[str, os.stat_result]:
    try:
        st = os.lstat(csv_path)
    except OSError as exc:
        raise UserAdminError(f"Cannot read CSV {str(csv_path)!r}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise UserAdminError(f"Refused non-regular CSV file: {str(csv_path)!r}")
    try:
        return (csv_path.read_text(encoding="utf-8-sig"), st)
    except (OSError, UnicodeError) as exc:
        raise UserAdminError(f"Cannot read CSV {str(csv_path)!r}: {exc}") from exc


def _parse_add_csv(
    csv_path: Path, check_perms: bool, expected_uid: int | None
) -> list[UserAddSpec]:
    raw_text, st = _read_csv(csv_path)
    reader = csv.DictReader(io.StringIO(raw_text, newline=""))
    if reader.fieldnames is None:
        raise UserAdminError(f"Empty CSV file: {str(csv_path)!r}")
    fields = [n.strip().lower() for n in reader.fieldnames]
    if missing := _CSV_REQUIRED.difference(fields):
        raise UserAdminError(f"Missing CSV column(s) {sorted(missing)!r}")
    if unknown := set(fields).difference(_CSV_ALLOWED):
        raise UserAdminError(f"Unknown CSV column(s) {sorted(unknown)!r}")
    reader.fieldnames = fields
    specs: list[UserAddSpec] = []
    for lineno, row in enumerate(reader, start=2):
        if None in row:
            raise UserAdminError(f"Malformed CSV row {lineno}: extra fields")
        v = {k: (val or "").strip() for k, val in row.items() if k is not None}
        if not any(v.values()):
            continue
        raw_pw = row.get("password")
        pw = raw_pw.strip(" \t") if raw_pw is not None and raw_pw.strip() else None
        specs.append(
            UserAddSpec(v["username"], v["fullname"], v["email"], pw, v.get("ssh_key") or None)
        )
    if not specs:
        raise UserAdminError(f"No user rows found in {str(csv_path)!r}")
    if check_perms and any(s.password is not None for s in specs):
        if expected_uid is not None and st.st_uid != expected_uid:
            raise UserAdminError(
                f"Refused insecure password CSV: owner uid {st.st_uid} != {expected_uid}"
            )
        if stat.S_IMODE(st.st_mode) != 0o600:
            raise UserAdminError(
                f"Refused insecure password CSV: mode {stat.S_IMODE(st.st_mode):04o} != 0600"
            )
    return specs


def _validate_spec(spec: UserAddSpec) -> tuple[str, str, str, str | None, str | None]:
    if not _USERNAME_RE.fullmatch(spec.username):
        raise UserAdminError(f"Invalid username {spec.username!r}")
    if any(c in spec.fullname for c in (",", ":", "\r", "\n")) or not spec.fullname.strip():
        raise UserAdminError(f"Invalid fullname {spec.fullname!r}")
    email = spec.email.strip()
    if any(c in spec.email for c in ("\r", "\n", ",", ":")) or not _EMAIL_RE.fullmatch(email):
        raise UserAdminError(f"Invalid email {spec.email!r}")
    for label, val in (("password", spec.password), ("ssh_key", spec.ssh_key)):
        if val is not None and ("\r" in val or "\n" in val or not val.strip()):
            raise UserAdminError(f"Invalid {label} for {spec.username!r}: must be a single line")
    return (
        spec.username, spec.fullname.strip(), email,
        spec.password, spec.ssh_key.strip() if spec.ssh_key else None,
    )


def _provision_specs(
    specs: Sequence[UserAddSpec], host: HostOps | None, state: AdminState | None,
    mailer: MailSender | None, mail_password: bool, dry_run: bool, root: Path | None,
    generated_users: set[str] | None, mail_failures: list[str] | None,
    on_created: Callable[[str, int, str | None], None] | None,
) -> list[tuple[str, int, str | None]]:
    seen: set[str] = set()
    validated: list[tuple[str, str, str, str | None, str | None]] = []
    for spec in specs:
        parts = _validate_spec(spec)
        if parts[0] in seen:
            raise UserAdminError(f"Duplicate username {parts[0]!r} in CSV batch")
        seen.add(parts[0])
        if _lookup(parts[0]) is not None:
            raise UserAdminError(f"Refused to create {parts[0]!r}: account already exists")
        validated.append(parts)

    active_host = host or RealHostOps()
    results: list[tuple[str, int, str | None]] = []
    reserved: set[int] = set()
    try:
        with ExitStack() as stack:
            if not dry_run:
                lock_p = _under_root(PATHS.run_ruqola / "user-admin.lock", root)
                stack.enter_context(file_lock(lock_p))
            st_db = state or stack.enter_context(
                AdminState(_under_root(PATHS.ruqola_state_dir, root), read_only=dry_run)
            )
            active_mailer: MailSender | None = mailer
            if not dry_run or mail_password:
                active_mailer = mailer or Mailer.from_path(_under_root(PATHS.smtp_config, root))
                if mail_password and not active_mailer.enabled:
                    raise UserAdminError("Refused --mail-password: SMTP mail is not configured")
            for username, fullname, email, password, ssh_key in validated:
                if generated_users is not None and password is None and ssh_key is None:
                    generated_users.add(username)
                uid, pw = _add_one(
                    username, fullname, email, password, ssh_key, active_host, st_db,
                    None if dry_run else active_mailer, mail_password, dry_run, root,
                    reserved, mail_failures,
                )
                reserved.add(uid)
                results.append((username, uid, pw))
                if on_created is not None:
                    on_created(username, uid, pw)
    except UserAdminError:
        raise
    except (SysOpsError, MailError, sqlite3.Error, OSError) as exc:
        raise UserAdminError(str(exc)) from exc
    return results


def _scan_dir_uids(username: str, root: Path | None) -> tuple[set[int], int | None]:
    other_uids: set[int] = set()
    own_uids: set[int] = set()
    for base in (PATHS.scratch_users_base, PATHS.home_base):
        parent = _under_root(base, root)
        if parent.is_symlink() or not parent.is_dir():
            continue
        with os.scandir(parent) as it:
            for entry in it:
                try:
                    st = os.lstat(entry.path)
                except FileNotFoundError:
                    continue
                in_range = USERS.uid_min <= st.st_uid <= USERS.uid_max
                if not stat.S_ISDIR(st.st_mode) or not in_range:
                    continue
                (own_uids if entry.name == username else other_uids).add(st.st_uid)
    if len(own_uids) > 1:
        raise UserAdminError(
            f"Conflicting existing directory UIDs for {username!r}: {sorted(own_uids)}"
        )
    return (other_uids, next(iter(own_uids), None))


def _allocate_uid(
    username: str, state: AdminState, root: Path | None, reserved: set[int]
) -> int:
    other_uids, own_uid = _scan_dir_uids(username, root)
    used = {e.pw_uid for e in pwd.getpwall()} | state.retired_uids() | reserved | other_uids
    if own_uid is not None and own_uid not in used:
        return own_uid
    uid = next((c for c in range(USERS.uid_min, USERS.uid_max + 1) if c not in used), None)
    if uid is None:
        raise UserAdminError("No free UID available in configured user range")
    return uid


def _add_one(
    username: str, fullname: str, email: str, password: str | None, ssh_key: str | None,
    host: HostOps, state: AdminState, mailer: MailSender | None, mail_password: bool,
    dry_run: bool, root: Path | None, reserved: set[int], mail_failures: list[str] | None,
) -> tuple[int, str | None]:
    uid = _allocate_uid(username, state, root, reserved)
    pw_used = secrets.token_urlsafe(18) if password is None and ssh_key is None else password
    if dry_run:
        return (uid, pw_used)

    _run(
        host,
        [
            "useradd", "-m", "-u", str(uid), "-s", USERS.default_shell,
            "-G", ",".join(USERS.user_groups), "-c", f"{fullname},,,,{email}", username,
        ],
        f"create account {username!r}",
    )
    state.clear_scratch_warn_ok()

    home_dir = _under_root(PATHS.home_base / username, root)
    scratch_dir = _under_root(PATHS.scratch_users_base / username, root)
    home_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(home_dir, 0o750)
    owned = [home_dir]
    for sub in USERS.home_subdirs:
        (home_dir / sub).mkdir(exist_ok=True)
        owned.append(home_dir / sub)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(scratch_dir, 0o750)
    owned.append(scratch_dir)
    entry = _lookup(username)
    gid = entry.pw_gid if entry is not None else uid
    _run(host, ["chown", "-h", f"{uid}:{gid}", *(str(p) for p in owned)], f"chown {username!r}")
    quota_cmd = [
        "setquota", "-u", username, QUOTA.soft_limit, QUOTA.hard_limit, "0", "0", QUOTA.mount_point
    ]
    _run(host, quota_cmd, f"set disk quota {username!r}")

    if ssh_key is not None:
        ssh_dir = home_dir / ".ssh"
        ssh_dir.mkdir(mode=0o700, exist_ok=True)
        os.chmod(ssh_dir, 0o700)
        atomic_write_text(ssh_dir / "authorized_keys", f"{ssh_key}\n", mode=0o600)
        _run(
            host,
            ["chown", "-h", f"{uid}:{gid}", str(ssh_dir), str(ssh_dir / "authorized_keys")],
            f"chown ssh keys {username!r}",
        )
    if pw_used is not None:
        _run(
            host, ["chpasswd"], f"set password {username!r}",
            stdin_text=f"{username}:{pw_used}\n", redact=True,
        )
        try:
            _run(host, ["chage", "-d", "0", username], f"expire password {username!r}")
        except UserAdminError:
            host.run(["passwd", "-l", username])
            raise
    else:
        _run(host, ["passwd", "-l", username], f"lock password {username!r}")
    if (
        not _send_welcome(mailer, username, fullname, email, pw_used, mail_password)
        and mail_failures is not None
    ):
        mail_failures.append(username)
    return (uid, pw_used)


def _send_welcome(
    mailer: MailSender | None, username: str, fullname: str, email: str,
    pw_used: str | None, mail_password: bool,
) -> bool:
    if mailer is None or not mailer.enabled:
        return False
    if pw_used is not None and mail_password:
        auth = f"Provisional password: {pw_used}\nChange it on first login."
    elif pw_used is not None:
        auth = "A provisional password has been set and will be shared separately."
    else:
        auth = "Your account uses SSH key authentication (password login disabled)."
    body = (
        f"Hello {fullname},\n\nAn account has been created for you on Ruqola.\n"
        f"Username: {username}\n\n{auth}\n\nDocs: {USERS.docs_url}\n\nSystem Administrator"
    )
    try:
        mailer.send_address(email, "User Account Created on Ruqola", body)
    except MailError as exc:
        LOGGER.warning("Account %s created but welcome email failed: %s", username, exc)
        return False
    return True


def _validate_delete_targets(
    usernames: Sequence[str],
) -> list[tuple[str, pwd.struct_passwd, list[str]]]:
    if not usernames:
        raise UserAdminError("Refused user deletion: no target usernames provided")
    errors: list[str] = []
    seen: set[str] = set()
    resolved: list[tuple[str, pwd.struct_passwd, list[str]]] = []
    for name in usernames:
        if not _USERNAME_RE.fullmatch(name):
            errors.append(f"invalid username {name!r}")
        elif name in seen:
            errors.append(f"duplicate username {name!r}")
        else:
            seen.add(name)
            entry = _lookup(name)
            if entry is None:
                errors.append(f"user {name!r} does not exist")
            elif not (USERS.uid_min <= entry.pw_uid <= USERS.uid_max):
                errors.append(f"user {name!r} has protected uid {entry.pw_uid}")
            else:
                groups = _groups_for_user(name, entry.pw_gid)
                if admin := [g for g in groups if g in USERS.admin_groups]:
                    errors.append(f"user {name!r} is in admin group {admin[0]!r}")
                else:
                    resolved.append((name, entry, groups))
    if errors:
        raise UserAdminError("Refused user deletion batch: " + "; ".join(errors))
    return resolved


def _default_drain_uid(uid: int) -> None:
    last_error = "no response from gpuqd"
    for attempt in range(30):
        try:
            reply = protocol.call({"op": "drain", "uid": uid})
        except (OSError, ValueError, protocol.Closed) as exc:
            raise UserAdminError(f"Failed to drain gpuqd jobs for uid {uid}: {exc}") from exc
        if reply.get("ok") is True:
            if reply.get("draining") is not True:
                raise UserAdminError(f"gpuqd did not confirm drain state for uid {uid}")
            return
        last_error = str(reply.get("error", "unknown gpuqd drain error"))
        if not any(m in last_error.lower() for m in _RETRYABLE_DRAIN):
            raise UserAdminError(f"gpuqd refused drain for uid {uid}: {last_error}")
        if attempt + 1 < 30:
            time.sleep(1.0)
    raise UserAdminError(f"Timed out draining gpuqd jobs for uid {uid}: {last_error}")


def _pids_for_uid(uid: int, proc_root: Path = _PROC_ROOT) -> list[int]:
    pids: list[int] = []
    try:
        entries = list(os.scandir(proc_root))
    except OSError as exc:
        raise UserAdminError(f"Cannot inspect process table {str(proc_root)!r}: {exc}") from exc
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            text = (proc_root / entry.name / "status").read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                continue
            raise UserAdminError(f"Cannot inspect /proc/{entry.name}/status: {exc}") from exc
        for line in text.splitlines():
            if line.startswith("Uid:") and uid in {int(tok) for tok in line.split()[1:]}:
                pids.append(int(entry.name))
                break
    return sorted(pids)


def _terminate_procs(username: str, uid: int) -> None:
    for sig, wait_s in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        pids = _pids_for_uid(uid)
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                continue
            except OSError as exc:
                raise UserAdminError(f"Signal {sig.name} failed for pid {pid}: {exc}") from exc
        time.sleep(wait_s)
    if rem := _pids_for_uid(uid):
        raise UserAdminError(
            f"Refused to delete {username!r}: {len(rem)} process(es) remain: {rem}"
        )


def _dir_size_bytes(target: Path) -> int:
    root_st = os.lstat(target)
    total = max(4096, root_st.st_blocks * 512, root_st.st_size)
    seen = {(root_st.st_dev, root_st.st_ino)}
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        base = Path(dirpath)
        kept: list[str] = []
        for d in dirnames:
            st = os.lstat(base / d)
            if st.st_dev == root_st.st_dev and not stat.S_ISLNK(st.st_mode):
                kept.append(d)
                total += max(4096, st.st_blocks * 512, st.st_size)
        dirnames[:] = kept
        for f in filenames:
            st = os.lstat(base / f)
            if st.st_dev == root_st.st_dev and (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += max(st.st_size, st.st_blocks * 512)
    return total


def _backup_user(
    host: HostOps, username: str, entry: pwd.struct_passwd, groups: Sequence[str],
    root: Path | None, backup_timeout_s: float | None,
) -> Path:
    if not entry.pw_dir.startswith("/") or any(c in entry.pw_dir for c in ("\0", "\r", "\n")):
        raise UserAdminError(f"Refused offboarding for {username!r}: invalid home {entry.pw_dir!r}")
    norm_home = Path(os.path.normpath(entry.pw_dir))
    if str(norm_home) in _FORBIDDEN_HOMES:
        raise UserAdminError(f"Refused offboarding: protected home {str(norm_home)!r}")
    broot = _under_root(PATHS.backup_deleted_users_dir, root)
    broot.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(broot, 0o700)
    sources: list[tuple[str, Path]] = []
    for label, src in (
        ("home", _under_root(norm_home, root)),
        ("scratch", _under_root(PATHS.scratch_users_base / username, root)),
    ):
        if src.is_symlink() or (src.exists() and not src.is_dir()):
            raise UserAdminError(f"Refused to back up non-directory or symlink {str(src)!r}")
        if src.is_dir():
            sources.append((label, src))
    need = sum(_dir_size_bytes(src) for _, src in sources)
    if host.disk_usage(broot)[2] < need + USERS.backup_reserve_bytes:
        raise UserAdminError(
            f"Insufficient free space in {broot} to back up {username!r}: need {need} bytes "
            "(clear caches, archive manually, or re-run with --no-backup)"
        )
    now = datetime.now(UTC)
    dst = broot / f"{username}_{now.strftime('%Y%m%d_%H%M%S')}"
    if dst.exists():
        dst = broot / f"{username}_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    dst.mkdir(mode=0o700, exist_ok=False)
    for label, src in sources:
        _run(
            host, ["cp", "-a", "--no-preserve=ownership", "--", str(src), str(dst / label)],
            f"back up {label} for {username!r}", timeout=backup_timeout_s,
        )
    info = (
        f"User: {username}\nDeletion Date: {now.isoformat()}\nUID: {entry.pw_uid}\n"
        f"GID: {entry.pw_gid}\nGroups: {','.join(groups)}\nGECOS: {entry.pw_gecos}\n"
        f"Shell: {entry.pw_shell}\nHome: {entry.pw_dir}\n"
    )
    atomic_write_text(dst / "user_info.txt", info, mode=0o600)
    return dst


def _delete_one(
    username: str, entry: pwd.struct_passwd, groups: Sequence[str], skip_backup: bool,
    host: HostOps, state: AdminState, drain_fn: Callable[[int], None],
    root: Path | None, backup_timeout_s: float | None,
) -> None:
    _run(host, ["usermod", "-L", "-e", "1", username], f"lock account {username!r}")
    drain_fn(entry.pw_uid)
    if not isinstance(host, RealHostOps) or shutil.which("crontab") is not None:
        _run(
            host, ["crontab", "-r", "-u", username],
            f"clear crontab {username!r}", ignore=("no crontab",),
        )
    _run(
        host, ["loginctl", "disable-linger", username],
        f"disable linger {username!r}", ignore=_MISSING_LINGER,
    )
    _run(
        host, ["loginctl", "terminate-user", username],
        f"terminate sessions {username!r}", ignore=_NO_SESSION,
    )
    _terminate_procs(username, entry.pw_uid)
    if not skip_backup:
        _backup_user(host, username, entry, groups, root, backup_timeout_s)
    state.retire_uid(entry.pw_uid, username)
    _run(
        host,
        ["setquota", "-u", str(entry.pw_uid), "0", "0", "0", "0", QUOTA.mount_point],
        f"clear quota {entry.pw_uid}",
    )
    scratch_dir = _under_root(PATHS.scratch_users_base / username, root)
    if scratch_dir.parent.exists():
        exempt = frozenset(_under_root(Path(p), root) for p in SCRATCH.exempt_dirs)
        try:
            safe_rmtree_nofollow(scratch_dir, forbidden_paths=exempt)
        except OSError as exc:
            raise UserAdminError(f"Failed to remove {str(scratch_dir)!r}: {exc}") from exc
    _run(host, ["userdel", "-r", username], f"delete account {username!r}")
