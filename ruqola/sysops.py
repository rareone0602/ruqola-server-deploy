"""Low-level locking, atomic filesystem writes, dir_fd removal, and host seams."""

from __future__ import annotations

import errno
import fcntl
import os
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class SysOpsError(OSError):
    """Raised when a low-level host or filesystem operation fails."""


@dataclass(frozen=True)
class CommandResult:
    """Captured result from executing a host subprocess."""

    returncode: int
    stdout: str
    stderr: str


class HostOps(Protocol):
    """Narrow host-operation seam replaced by fakes in unit tests."""

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float | None = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        """Execute a subprocess and capture its output."""
        ...

    def is_mount(self, path: Path) -> bool:
        """Return whether a path is an active mountpoint."""
        ...

    def disk_usage(self, path: Path) -> tuple[int, int, int]:
        """Return (total, used, free) bytes for the filesystem containing path."""
        ...

    def effective_uid(self) -> int:
        """Return the effective UID of the running process."""
        ...


class RealHostOps:
    """Production host operations backed by OS syscalls and subprocess."""

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float | None = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        """Execute a subprocess with no shell expansion."""
        try:
            proc = subprocess.run(
                list(argv),
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=dict(env) if env is not None else None,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SysOpsError(f"Command {argv[0]!r} failed: {exc}") from exc
        return CommandResult(proc.returncode, proc.stdout, proc.stderr)

    def is_mount(self, path: Path) -> bool:
        """Return True when path is an active mountpoint."""
        return os.path.ismount(path)

    def disk_usage(self, path: Path) -> tuple[int, int, int]:
        """Return (total, used, free) bytes on the filesystem containing path."""
        usage = shutil.disk_usage(path)
        return (usage.total, usage.used, usage.free)

    def effective_uid(self) -> int:
        """Return os.geteuid()."""
        return os.geteuid()


@contextmanager
def file_lock(path: Path, *, nonblocking: bool = True) -> Generator[None, None, None]:
    """Acquire an exclusive flock on path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        except BlockingIOError as exc:
            raise SysOpsError(f"Lock busy at {str(path)!r}") from exc
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def atomic_write_text(path: Path, content: str, *, mode: int = 0o644) -> None:
    """Write UTF-8 text atomically via a sibling temp file, fsync, and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_symlink(target: str | Path, link_path: Path) -> None:
    """Atomically replace a symlink via temp symlink + os.replace."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = link_path.parent / f".{link_path.name}.{os.getpid()}.tmp"
    tmp_path.unlink(missing_ok=True)
    os.symlink(str(target), tmp_path)
    try:
        os.replace(tmp_path, link_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def open_dir_nofollow(path: Path, *, dir_fd: int | None = None) -> int:
    """Open a directory descriptor refusing symlinks."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    return os.open(path, flags) if dir_fd is None else os.open(str(path), flags, dir_fd=dir_fd)


def safe_rmtree_nofollow(target: Path, *, forbidden_paths: frozenset[Path] = frozenset()) -> None:
    """Recursively remove a directory tree without following symlinks or crossing devices."""
    norm = Path(os.path.normpath(os.path.abspath(target)))
    blocked = frozenset(Path(os.path.normpath(os.path.abspath(p))) for p in forbidden_paths)
    if norm in blocked or norm.resolve(strict=False) in blocked:
        raise SysOpsError(f"Refused to remove protected path {str(target)!r}")
    parent_fd = open_dir_nofollow(target.parent)
    try:
        try:
            root_st = os.lstat(target.name, dir_fd=parent_fd)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
            raise SysOpsError(f"Refused to remove non-directory {str(target)!r}")
        child_fd = open_dir_nofollow(Path(target.name), dir_fd=parent_fd)
        try:
            if os.fstat(child_fd).st_dev != root_st.st_dev:
                raise SysOpsError(f"Refused to cross filesystem boundary at {str(target)!r}")
            _purge_dir_fd(child_fd, norm, root_st.st_dev, blocked)
        finally:
            os.close(child_fd)
        os.rmdir(target.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _purge_dir_fd(dfd: int, cur: Path, dev: int, blocked: frozenset[Path]) -> None:
    with os.scandir(dfd) as entries:
        names = [e.name for e in entries]
    for name in names:
        try:
            st = os.lstat(name, dir_fd=dfd)
        except FileNotFoundError:
            continue
        child = cur / name
        if st.st_dev != dev or child in blocked:
            raise SysOpsError(f"Refused to cross filesystem or protected boundary at {name!r}")
        if stat.S_ISDIR(st.st_mode):
            try:
                sub_fd = open_dir_nofollow(Path(name), dir_fd=dfd)
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR):
                    continue
                raise
            try:
                if os.fstat(sub_fd).st_dev != dev:
                    raise SysOpsError(f"Refused to cross filesystem boundary at {name!r}")
                _purge_dir_fd(sub_fd, child, dev, blocked)
            finally:
                os.close(sub_fd)
            os.rmdir(name, dir_fd=dfd)
        else:
            os.unlink(name, dir_fd=dfd)
