"""Nightly scratch retention cleanup, bounded warning digests, and README management."""

from __future__ import annotations

import errno
import heapq
import logging
import os
import pwd
import stat
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from ruqola.admin.state import AdminState
from ruqola.mail import MailError, MailSender, email_for_user, full_name_for_user
from ruqola.policy import PATHS, SCRATCH
from ruqola.render import render_scratch_readme
from ruqola.sysops import (
    HostOps,
    RealHostOps,
    SysOpsError,
    atomic_write_text,
    file_lock,
    open_dir_nofollow,
)

LOGGER = logging.getLogger(__name__)
_DAY_S = 86400
_KEEP_S = SCRATCH.days_to_keep * _DAY_S
_NOTIFY_S = SCRATCH.days_to_notify * _DAY_S
_GAP_S = SCRATCH.warn_gap_days * _DAY_S
_MIN_LEAD_S = max(1, SCRATCH.min_warning_lead_hours - 4) * 3600
_HEADER = "timestamp\tkind\towner\tsize_bytes\tatime\tctime\tpath\n"
_WarnHeap = list[tuple[float, str]]


class ScratchCleanupError(RuntimeError):
    """Raised when scratch cleanup preconditions or safety limits fail."""


@dataclass(frozen=True)
class CleanupSummary:
    """Summary counters and status flags from one scratch cleanup run."""

    warned_files: int
    warned_users: int
    deleted_files: int
    deleted_bytes: int
    deleted_dirs: int
    skipped_toctou: int
    degraded_warn_only: bool
    errors: int
    would_delete_files: int = 0
    would_delete_bytes: int = 0


def write_scratch_readme(target: Path = PATHS.scratch_readme, *, dry_run: bool = False) -> str:
    """Render and atomically write the managed scratch README file."""
    content = render_scratch_readme()
    if not dry_run:
        atomic_write_text(target, content, mode=0o644)
    return content


def _uid_to_user(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def _esc(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .encode("utf-8", "backslashreplace")
        .decode("utf-8")
    )


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _map_policy(paths: Sequence[str], mount: Path) -> frozenset[Path]:
    out = {Path(raw).resolve(strict=False) for raw in paths}
    for raw in paths:
        if (p := Path(raw)).is_relative_to(PATHS.scratch_mount):
            out.add((mount / p.relative_to(PATHS.scratch_mount)).resolve(strict=False))
    return frozenset(out)


def _notify_admin(mailer: MailSender | None, subject: str, body: str) -> None:
    if mailer is None or not mailer.enabled or not mailer.admin_email:
        return
    try:
        mailer.send_address(mailer.admin_email, subject, body)
    except (MailError, OSError) as exc:
        LOGGER.warning("Scratch admin alert failed: %s", exc)


def _open_manifest(manifest_dir: Path, now: float) -> TextIO:
    path = manifest_dir / f"deleted-{datetime.fromtimestamp(now, tz=UTC).strftime('%Y-%m')}.tsv"
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        manifest_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, flags, 0o640)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            raise OSError(errno.EINVAL, "manifest is not a regular file")
        fh = os.fdopen(fd, "a+", encoding="utf-8")
        if st.st_size == 0:
            fh.write(_HEADER)
            fh.flush()
        return fh
    except OSError as exc:
        raise ScratchCleanupError(f"Cannot open deletion manifest {str(path)!r}: {exc}") from exc


def _warning_body(owner: str, name: str, count: int, min_rem: float, top: _WarnHeap) -> str:
    lead_h = SCRATCH.min_warning_lead_hours
    lines = [
        f"  {p} ({int(-r // _DAY_S)} day(s) remaining)"
        if int(-r // _DAY_S) > 0
        else f"  {p} (at least {lead_h} hour(s) remaining)"
        for r, p in sorted(top, key=lambda x: (-x[0], x[1]))
    ]
    if count > len(lines):
        lines.append(f"  ... and {count - len(lines)} more")
    rem_d = int(min_rem // _DAY_S)
    deadline = f"{rem_d} day(s)" if rem_d > 0 else f"{lead_h} hour(s)"
    return (
        f"Hello {name},\n\n{count} file(s) under /scratch have gone > {SCRATCH.days_to_notify} "
        f"days without read or change (deleted after {SCRATCH.days_to_keep} days; "
        f"/scratch/datasets/ is exempt).\n\n" + "\n".join(lines)
        + f"\n\nList affected files:\n  find /scratch/users/{owner} -type f "
        f"-atime +{SCRATCH.days_to_notify} -ctime +{SCRATCH.days_to_notify}\n\n"
        f"Read, modify, or copy them elsewhere within {deadline}.\n\nSystem Administrator\n"
    )


def _deletion_body(name: str, count: int, total_b: int, sample: list[tuple[str, int]]) -> str:
    lines = [f"  {p} ({sz} bytes)" for p, sz in sorted(sample)]
    if count > len(sample):
        lines.append(f"  ... and {count - len(sample)} more")
    return (
        f"Hello {name},\n\n{count} file(s) under /scratch were removed after "
        f"{SCRATCH.days_to_keep} days unused (total {total_b} bytes):\n\n" + "\n".join(lines)
        + "\n\nStore permanent files under /scratch/datasets/ or home.\n\nSystem Administrator\n"
    )


class _Cleaner:
    def __init__(
        self, dirs: tuple[Path, ...], mount: Path, exempt: frozenset[Path], manifest_dir: Path,
        state: AdminState, mailer: MailSender | None, dry_run: bool, degraded: bool,
        allow_large: bool, now: float, max_files: int, max_bytes: int,
        uid_fn: Callable[[int], str], email_fn: Callable[[str], str | None],
        name_fn: Callable[[str], str],
    ) -> None:
        self.dirs, self.exempt = dirs, exempt
        self.preserve = _map_policy(SCRATCH.preserve_dirs, mount)
        self.users_roots = _map_policy((str(PATHS.scratch_users_base),), mount)
        self.manifest_dir, self.state, self.mailer = manifest_dir, state, mailer
        self.dry_run, self.degraded, self.allow_large = dry_run, degraded, allow_large
        self.now, self.max_files, self.max_bytes = now, max_files, max_bytes
        self._uid_fn, self._email_fn, self._name_fn = uid_fn, email_fn, name_fn
        self._uids: dict[int, str] = {}
        self._emails: dict[str, str | None] = {}
        last_ok = state.last_scratch_warn_ok()
        self.warn_only = (
            degraded
            or last_ok is None
            or now < last_ok
            or (now - last_ok) < _MIN_LEAD_S
            or (now - last_ok) > _GAP_S
        )
        self.warns: dict[str, tuple[int, float, _WarnHeap]] = {}
        self.deleted_by: dict[str, tuple[int, int, list[tuple[str, int]]]] = {}
        self.blocked: set[str] = set()
        self.fh: TextIO | None = None
        self.would_f = self.would_b = self.del_f = self.del_b = 0
        self.del_d = self.toctou = self.errors = 0

    def _owner(self, uid: int) -> str:
        if (name := self._uids.get(uid)) is None:
            name = self._uids[uid] = self._uid_fn(uid)
        return name

    def _email(self, owner: str) -> str | None:
        if owner not in self._emails:
            self._emails[owner] = self._email_fn(owner)
        return self._emails[owner]

    def _log(self, kind: str, owner: str, sz: int, st: os.stat_result, p: Path) -> None:
        assert self.fh is not None
        row = "\t".join((
            _utc(self.now), kind, _esc(owner), str(sz),
            _utc(st.st_atime), _utc(st.st_ctime), _esc(os.fsdecode(p)),
        ))
        try:
            self.fh.write(row + "\n")
            self.fh.flush()
        except OSError as exc:
            raise ScratchCleanupError(f"Cannot write deletion manifest: {exc}") from exc

    def _walk(self) -> None:
        for root in self.dirs:
            try:
                rfd = open_dir_nofollow(root)
            except FileNotFoundError:
                continue
            except OSError as exc:
                LOGGER.warning("Cannot open %s: %s", root, exc)
                self.errors += 1
                continue
            try:
                self._walk_fd(root, os.fstat(rfd).st_dev, rfd, ())
            finally:
                os.close(rfd)

    def _walk_fd(self, root: Path, dev: int, dfd: int, rel: tuple[str, ...]) -> None:
        with os.scandir(dfd) as it:
            names = [e.name for e in it]
        for name in names:
            try:
                st = os.lstat(name, dir_fd=dfd)
            except FileNotFoundError:
                continue
            if st.st_dev != dev or stat.S_ISLNK(st.st_mode):
                continue
            child = root.joinpath(*rel, name)
            if stat.S_ISDIR(st.st_mode):
                self._visit_dir(root, dev, dfd, rel, name, child, st)
            elif stat.S_ISREG(st.st_mode):
                if self.fh is None:
                    self._scan_file(child, st)
                else:
                    self._purge_file(dfd, name, child, st)

    def _visit_dir(
        self, root: Path, dev: int, dfd: int, rel: tuple[str, ...],
        name: str, child: Path, st: os.stat_result,
    ) -> None:
        res = child.resolve(strict=False)
        if any(res == ex or res.is_relative_to(ex) for ex in self.exempt):
            return
        try:
            sub = open_dir_nofollow(Path(name), dir_fd=dfd)
        except OSError as exc:
            self.toctou += 1 if exc.errno in (errno.ELOOP, errno.ENOTDIR) else 0
            self.errors += 1 if exc.errno not in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR) else 0
            return
        try:
            if os.fstat(sub).st_dev == dev:
                self._walk_fd(root, dev, sub, (*rel, name))
        finally:
            os.close(sub)
        if self.fh is None or (self.now - st.st_ctime) <= _KEEP_S:
            return
        owner = self._owner(st.st_uid)
        preserved = (
            (root.name == "users" and not rel)
            or res in self.preserve
            or res.parent in self.users_roots
        )
        if preserved or owner in self.blocked or self._email(owner) is None:
            return
        try:
            os.rmdir(name, dir_fd=dfd)
            self._log("dir", owner, 0, st, child)
            self.del_d += 1
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT):
                self.errors += 1

    def _scan_file(self, child: Path, st: os.stat_result) -> None:
        a_age, c_age = self.now - st.st_atime, self.now - st.st_ctime
        if a_age <= _NOTIFY_S or c_age <= _NOTIFY_S:
            return
        owner = self._owner(st.st_uid)
        rem = max(0.0, _KEEP_S - (self.now - max(st.st_atime, st.st_ctime)))
        expired = a_age > _KEEP_S and c_age > _KEEP_S
        if expired and (self.warn_only or self._email(owner) is not None):
            self.would_f, self.would_b = self.would_f + 1, self.would_b + st.st_size
        if not expired or self.warn_only:
            cnt, min_r, top = self.warns.get(owner, (0, float("inf"), []))
            entry = (-rem, _esc(os.fsdecode(child)))
            if len(top) < SCRATCH.digest_max_files:
                heapq.heappush(top, entry)
            elif entry[0] > top[0][0]:
                heapq.heapreplace(top, entry)
            self.warns[owner] = (cnt + 1, min(min_r, rem), top)

    def _purge_file(self, dfd: int, name: str, child: Path, st: os.stat_result) -> None:
        if (self.now - st.st_atime) <= _KEEP_S or (self.now - st.st_ctime) <= _KEEP_S:
            return
        owner = self._owner(st.st_uid)
        if owner in self.blocked or self._email(owner) is None:
            return
        if not self.allow_large and (
            self.del_f + 1 > self.max_files or self.del_b + st.st_size > self.max_bytes
        ):
            return
        try:
            os.unlink(name, dir_fd=dfd)
        except FileNotFoundError:
            return
        except OSError as exc:
            LOGGER.warning("Failed to unlink %s: %s", child, exc)
            self.errors += 1
            return
        self._log("file", owner, st.st_size, st, child)
        self.del_f, self.del_b = self.del_f + 1, self.del_b + st.st_size
        cnt, tot, sample = self.deleted_by.get(owner, (0, 0, []))
        if len(sample) < SCRATCH.digest_max_files:
            sample.append((_esc(os.fsdecode(child)), st.st_size))
        self.deleted_by[owner] = (cnt + 1, tot + st.st_size, sample)

    def _send_warnings(self) -> tuple[int, int]:
        w_f = w_u = w_err = 0
        for owner, (cnt, min_r, top) in sorted(self.warns.items()):
            if self.dry_run or self.degraded:
                w_u, w_f = w_u + 1, w_f + cnt
                continue
            if (rec := self._email(owner)) is None:
                self.blocked.add(owner)
                continue
            assert self.mailer is not None
            try:
                self.mailer.send_address(
                    rec, f"Imminent scratch removal: {cnt} file(s)",
                    _warning_body(owner, self._name_fn(owner), cnt, min_r, top),
                )
            except (MailError, OSError) as exc:
                LOGGER.warning("Warning digest failed for %r: %s", owner, exc)
                self.blocked.add(owner)
                w_err += 1
                continue
            w_u, w_f = w_u + 1, w_f + cnt
        self.errors += w_err
        if not self.dry_run and not self.degraded and w_err == 0:
            self.state.record_scratch_warn_ok(self.now)
        return (w_f, w_u)

    def _send_deletions(self) -> None:
        assert self.mailer is not None
        for owner, (cnt, tot, sample) in sorted(self.deleted_by.items()):
            if (rec := self._email(owner)) is None:
                continue
            try:
                self.mailer.send_address(
                    rec, f"Scratch cleanup: {cnt} file(s) removed",
                    _deletion_body(self._name_fn(owner), cnt, tot, sample),
                )
            except (MailError, OSError) as exc:
                LOGGER.warning("Deletion digest failed for %r: %s", owner, exc)
                self.errors += 1

    def run(self) -> CleanupSummary:
        self._walk()
        w_f, w_u = self._send_warnings()
        if self.warn_only or self.dry_run:
            if self.errors > 0 and not self.dry_run:
                _notify_admin(
                    self.mailer, "[ruqola] scratch cleanup finished with errors",
                    f"Warn-only scratch pass finished with {self.errors} error(s).\n",
                )
            return CleanupSummary(
                w_f, w_u, 0, 0, 0, self.toctou, self.warn_only, self.errors,
                self.would_f, self.would_b,
            )
        if not self.allow_large and (
            self.would_f > self.max_files or self.would_b > self.max_bytes
        ):
            msg = (
                f"Circuit breaker tripped: {self.would_f} file(s) ({self.would_b} bytes) "
                f"exceed limits ({self.max_files} files, {self.max_bytes} bytes)"
            )
            _notify_admin(
                self.mailer, "[ruqola] scratch cleanup circuit breaker tripped", f"{msg}\n"
            )
            raise ScratchCleanupError(msg)
        with _open_manifest(self.manifest_dir, self.now) as fh:
            self.fh = fh
            try:
                self._walk()
            finally:
                self.fh = None
        self._send_deletions()
        if self.errors > 0:
            _notify_admin(
                self.mailer, "[ruqola] scratch cleanup finished with errors",
                f"Scratch cleanup deleted {self.del_f} file(s), {self.del_d} dir(s) "
                f"with {self.errors} error(s).\n",
            )
        return CleanupSummary(
            w_f, w_u, self.del_f, self.del_b, self.del_d, self.toctou, False, self.errors,
            self.would_f, self.would_b,
        )


def run_cleanup(
    *, clean_dirs: Sequence[Path] | None = None, scratch_mount: Path | None = None,
    manifest_dir: Path | None = None, state_dir: Path | None = None,
    state: AdminState | None = None, lock_path: Path | None = None,
    host: HostOps | None = None, mailer: MailSender | None = None,
    dry_run: bool = False, allow_large_delete: bool = False, now: float | None = None,
    require_mount: bool = True, max_delete_files: int = SCRATCH.max_delete_files,
    max_delete_bytes: int = SCRATCH.max_delete_bytes,
    uid_to_user: Callable[[int], str] | None = None,
    user_email_fn: Callable[[str], str | None] | None = None,
    user_name_fn: Callable[[str], str] | None = None,
) -> CleanupSummary:
    """Run one nightly scratch retention, warning, and empty-directory pruning cycle."""
    mount = scratch_mount or PATHS.scratch_mount
    raw = tuple(Path(p) for p in SCRATCH.clean_dirs) if clean_dirs is None else tuple(clean_dirs)
    exempt = _map_policy(SCRATCH.exempt_dirs, mount)
    dirs: list[Path] = []
    for d in raw:
        r = d.resolve(strict=False)
        if any(r == ex or r.is_relative_to(ex) for ex in exempt):
            raise ScratchCleanupError(f"Refused to clean exempt directory {str(d)!r}")
        if r not in {x.resolve(strict=False) for x in dirs}:
            dirs.append(d)
    if require_mount and not (host or RealHostOps()).is_mount(mount):
        raise ScratchCleanupError(f"Refused cleanup: scratch mount {str(mount)!r} is not mounted")
    degraded = mailer is None or not mailer.enabled
    if degraded:
        LOGGER.warning("SMTP mail is not configured; degrading scratch cleanup to warn-only mode")
    eff_manifest = manifest_dir or PATHS.scratch_manifest_dir
    eff_state = state_dir or (
        manifest_dir.parent / ".ruqola-scratch-state" if manifest_dir else PATHS.ruqola_state_dir
    )
    eff_lock = lock_path or (PATHS.run_ruqola / "scratch-cleanup.lock")
    try:
        with file_lock(eff_lock), ExitStack() as stack:
            st_db = state or stack.enter_context(
                AdminState(eff_state, read_only=dry_run or degraded)
            )
            return _Cleaner(
                tuple(dirs), mount, exempt, eff_manifest, st_db, mailer, dry_run, degraded,
                allow_large_delete, time.time() if now is None else now, max_delete_files,
                max_delete_bytes, uid_to_user or _uid_to_user, user_email_fn or email_for_user,
                user_name_fn or full_name_for_user,
            ).run()
    except SysOpsError as exc:
        raise ScratchCleanupError(f"Cannot acquire cleanup lock: {exc}") from exc
