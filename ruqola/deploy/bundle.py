"""Deterministic allowlisted release archive and SHA256SUMS builder."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from ruqola.deploy.plan import (
    RELEASE_EXACT_FILES,
    SKIP_NAMES,
    SKIP_SUFFIXES,
    DeployError,
    collect_release_files,
    resolve_release_id,
    validate_release_id,
)
from ruqola.sysops import atomic_write_text

_TOP_DIRS = ("ruqola", "bin", "deploy", "docs", "tests")
_TOP_FILES = ("README.md", "pyproject.toml", "pyrightconfig.json", "check.sh")
_ALLOWED_DOTFILES = frozenset({".nojekyll"})
_RELEASE_EXACT_SET = frozenset(RELEASE_EXACT_FILES)


def build_bundle(
    *, source_root: Path, output_dir: Path, release_id: str | None = None
) -> tuple[Path, Path]:
    """Build a deterministic .tar.gz release bundle and companion SHA256SUMS file."""
    rid = validate_release_id(release_id or resolve_release_id(source_root))
    collect_release_files(source_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"ruqola-{rid}.tar.gz"
    bundle_path, sha_path = output_dir / name, output_dir / "SHA256SUMS"
    members: list[tuple[str, bytes | None, Path | None]] = [
        (f"ruqola-{rid}/{rel.as_posix()}", None, full)
        for rel, full in _collect_entries(source_root.resolve(), output_dir.resolve())
    ]
    members.append((f"ruqola-{rid}/RELEASE_ID", f"{rid}\n".encode(), None))
    members.sort(key=lambda m: m[0])

    fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", dir=output_dir)
    tmp_path = Path(tmp_name)
    try:
        with (
            os.fdopen(fd, "wb") as raw_out,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as archive,
        ):
            for arcname, payload, full in members:
                if payload is not None:
                    _add_tar_bytes(archive, arcname, payload)
                else:
                    assert full is not None
                    _add_tar_file(archive, arcname, full)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, bundle_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    with bundle_path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    atomic_write_text(sha_path, f"{digest}  {name}\n", mode=0o644)
    return (bundle_path, sha_path)


def _git_tracked(source_root: Path) -> frozenset[Path] | None:
    if not (source_root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(source_root), "ls-files", "-z"],
            capture_output=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DeployError(f"git ls-files error in {str(source_root)!r}: {exc}") from exc
    if proc.returncode != 0:
        raise DeployError(f"git ls-files failed (exit {proc.returncode})")
    paths = [
        Path(b.decode("utf-8", errors="surrogateescape"))
        for b in proc.stdout.split(b"\0")
        if b
    ]
    if not paths:
        raise DeployError(f"git ls-files returned no files for {str(source_root)!r}")
    return frozenset(paths)


def _allowed(rel: Path, tracked: frozenset[Path] | None) -> bool:
    if not rel.parts or (tracked is not None and rel not in tracked):
        return False
    if rel.name in {"RELEASE_ID", "SHA256SUMS"} or rel.name.endswith(".tar.gz"):
        return False
    if any(p in SKIP_NAMES for p in rel.parts) or rel.suffix in SKIP_SUFFIXES:
        return False
    if rel.parts[0] == "ruqola":
        return rel.suffix == ".py"
    if rel.parts[0] in {"bin", "deploy"}:
        return rel in _RELEASE_EXACT_SET
    return not (rel.name.startswith(".") and rel.name not in _ALLOWED_DOTFILES)


def _collect_entries(source_root: Path, output_dir: Path) -> list[tuple[Path, Path]]:
    tracked = _git_tracked(source_root)
    entries: list[tuple[Path, Path]] = []
    for fname in _TOP_FILES:
        full, rel = source_root / fname, Path(fname)
        if full.is_file() and not full.is_symlink() and _allowed(rel, tracked):
            entries.append((rel, full))
    for dname in _TOP_DIRS:
        top = source_root / dname
        if not top.is_dir() or top.is_symlink() or top == output_dir:
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            base = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in SKIP_NAMES and (base / d) != output_dir and not (base / d).is_symlink()
            )
            for fname in sorted(filenames):
                full = base / fname
                rel = full.relative_to(source_root)
                if not full.is_symlink() and full.is_file() and _allowed(rel, tracked):
                    entries.append((rel, full))
    return sorted(entries, key=lambda item: item[0].as_posix())


def _add_tar_bytes(archive: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size, info.mtime, info.uid, info.gid, info.mode = len(payload), 0, 0, 0, 0o644
    info.uname, info.gname = "root", "root"
    archive.addfile(info, io.BytesIO(payload))


def _add_tar_file(archive: tarfile.TarFile, arcname: str, full: Path) -> None:
    st = full.stat()
    info = tarfile.TarInfo(name=arcname)
    info.size, info.mtime, info.uid, info.gid = st.st_size, 0, 0, 0
    info.uname, info.gname, info.mode = "root", "root", 0o755 if (st.st_mode & 0o111) else 0o644
    with full.open("rb") as fh:
        archive.addfile(info, fh)
