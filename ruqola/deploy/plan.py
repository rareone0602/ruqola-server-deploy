"""Declarative deployment plan, drift diff, and release resolution."""

from __future__ import annotations

import difflib
import os
import re
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ruqola import __version__
from ruqola.policy import MANAGED_SYSTEMD_UNITS, PATHS, RETIRED_HOST_PATTERNS
from ruqola.render import (
    merge_etc_environment,
    render_needrestart_conf,
    render_nvidia_persistenced_dropin,
    render_profile_d_ruqola,
    render_scratch_readme,
    render_tmpfiles_conf,
    rendered_units,
)

RELEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
RELEASE_ENTRIES = ("ruqola", "bin", "deploy", "pyproject.toml")
RELEASE_EXACT_FILES: tuple[Path, ...] = (
    Path("bin/gpuq"),
    Path("bin/gpuqd"),
    Path("bin/ruqola-admin"),
    Path("deploy/apt-packages.txt"),
    Path("deploy/smtp.toml.example"),
    Path("pyproject.toml"),
)
SKIP_NAMES = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache"})
SKIP_SUFFIXES = frozenset({".pyc", ".pyo"})
MANAGED_DIRS: tuple[tuple[Path, int], ...] = (
    (PATHS.gpuq_state_dir, 0o700),
    (PATHS.ruqola_state_dir, 0o700),
    (PATHS.scratch_manifest_dir, 0o700),
    (PATHS.run_ruqola, 0o700),
    (PATHS.backup_deploy_dir, 0o700),
    (PATHS.backup_deleted_users_dir, 0o700),
    (PATHS.opt_root, 0o755),
    (PATHS.releases_dir, 0o755),
    (PATHS.etc_dir, 0o755),
    (PATHS.gpuq_public_dir, 0o755),
    (PATHS.run_gpuq, 0o755),
)


class DeployError(RuntimeError):
    """Raised when deployment staging, verification, or host convergence fails."""


@dataclass(frozen=True)
class DeployItem:
    """Single planned or observed host state entry."""

    kind: str
    target: str
    status: str
    detail: str = ""


@dataclass(frozen=True)
class DeployPlan:
    """Computed declarative deployment plan for a target root."""

    release_id: str
    items: tuple[DeployItem, ...]
    has_changes: bool


@dataclass(frozen=True)
class DeployReport:
    """Summary returned after applying a deployment plan."""

    release_id: str
    release_path: Path
    backup_dir: Path | None
    changed_count: int
    units_changed: bool
    gpuqd_restarted: bool


@dataclass(frozen=True)
class DoctorCheck:
    """Result of one host health or security invariant check."""

    name: str
    ok: bool
    detail: str


def validate_release_id(release_id: str) -> str:
    """Validate that release_id is a safe single path component."""
    if not RELEASE_ID_RE.fullmatch(release_id) or release_id in {".", ".."}:
        raise DeployError(f"Refused invalid release_id {release_id!r}")
    return release_id


def dest_path(dest_root: Path, canonical: Path) -> Path:
    """Map an absolute canonical host path under dest_root."""
    return dest_root / canonical.relative_to("/")


def resolve_release_id(source_root: Path) -> str:
    """Resolve release ID from git HEAD SHA, bundled RELEASE_ID, or '-local'."""
    if (source_root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(source_root), "rev-parse", "--short=12", "HEAD"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if proc.returncode == 0 and _GIT_SHA_RE.fullmatch(proc.stdout.strip()):
                return f"{__version__}-{proc.stdout.strip()}"
        except (OSError, subprocess.SubprocessError):
            pass
    rid_file = source_root / "RELEASE_ID"
    if rid_file.is_file() and not rid_file.is_symlink():
        bundled = rid_file.read_text(encoding="utf-8", errors="replace").strip()
        if RELEASE_ID_RE.fullmatch(bundled):
            return bundled
    return f"{__version__}-local"


def managed_symlinks(release_id: str) -> tuple[tuple[Path, str], ...]:
    """Return canonical symlink targets for release_id."""
    return (
        (PATHS.current_link, f"releases/{release_id}"),
        (PATHS.bin_gpuq, os.path.relpath(PATHS.current_link / "bin/gpuq", PATHS.bin_gpuq.parent)),
        (
            PATHS.sbin_admin,
            os.path.relpath(PATHS.current_link / "bin/ruqola-admin", PATHS.sbin_admin.parent),
        ),
    )


def managed_texts(dest_root: Path) -> list[tuple[str, Path, str]]:
    """Render all managed host configuration files and systemd units for dest_root."""
    def _opt(canonical: Path) -> str:
        p = dest_path(dest_root, canonical)
        if p.is_file() and not p.is_symlink():
            return p.read_text(encoding="utf-8", errors="replace")
        return ""

    units = rendered_units()
    return [
        ("file", PATHS.etc_environment, merge_etc_environment(_opt(PATHS.etc_environment))),
        ("file", PATHS.profile_d_ruqola, render_profile_d_ruqola()),
        ("file", PATHS.tmpfiles_conf, render_tmpfiles_conf()),
        ("file", PATHS.needrestart_conf, render_needrestart_conf()),
        ("unit", PATHS.nvidia_persistenced_dropin, render_nvidia_persistenced_dropin()),
        ("file", PATHS.scratch_readme, render_scratch_readme()),
        *(("unit", PATHS.systemd_dir / name, units[name]) for name in MANAGED_SYSTEMD_UNITS),
    ]


def _read_regular_file(root: Path, rel: Path) -> bytes:
    for depth in range(1, len(rel.parts)):
        parent = root.joinpath(*rel.parts[:depth])
        if parent.is_symlink():
            raise DeployError(f"Refused symlink in release payload: {parent.relative_to(root)}")
    full = root / rel
    if not os.path.lexists(full):
        raise DeployError(f"Source tree missing required release entry {rel.as_posix()!r}")
    if full.is_symlink() or not full.is_file():
        raise DeployError(
            f"Refused symlink or non-regular file in release payload: {rel.as_posix()!r}"
        )
    return full.read_bytes()


def collect_release_files(root: Path) -> dict[Path, bytes]:
    """Collect strictly allowlisted release payload files from root, refusing symlinks."""
    pkg = root / "ruqola"
    if pkg.is_symlink():
        raise DeployError("Refused symlink in release payload: 'ruqola'")
    if not pkg.is_dir():
        raise DeployError("Source tree missing required release entry 'ruqola'")
    out: dict[Path, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(pkg, followlinks=False):
        base = Path(dirpath)
        kept: list[str] = []
        for dname in sorted(dirnames):
            if dname in SKIP_NAMES:
                continue
            sub = base / dname
            if sub.is_symlink():
                raise DeployError(f"Refused symlink in release payload: {sub.relative_to(root)}")
            kept.append(dname)
        dirnames[:] = kept
        for fname in sorted(filenames):
            full = base / fname
            if full.suffix != ".py":
                continue
            rel = full.relative_to(root)
            if full.is_symlink() or not full.is_file():
                raise DeployError(
                    f"Refused symlink or non-regular file in release payload: {rel.as_posix()!r}"
                )
            out[rel] = full.read_bytes()
    if not out:
        raise DeployError("Source tree contains no Python modules under 'ruqola'")
    for rel in RELEASE_EXACT_FILES:
        out[rel] = _read_regular_file(root, rel)
    return out


def plan_release_item(source_root: Path, dest_root: Path, release_id: str) -> DeployItem:
    """Compare source release payload and RELEASE_ID against dest_root."""
    canonical = PATHS.releases_dir / release_id
    dest = dest_path(dest_root, canonical)
    src = collect_release_files(source_root)
    src[Path("RELEASE_ID")] = f"{release_id}\n".encode()
    if not dest.exists() or dest.is_symlink() or not dest.is_dir():
        return DeployItem("release", str(canonical), "missing", f"{len(src)} files")
    try:
        dst = collect_release_files(dest)
    except DeployError:
        return DeployItem("release", str(canonical), "differs", "incomplete release tree")
    rid_f = dest / "RELEASE_ID"
    if not rid_f.is_file() or rid_f.is_symlink():
        return DeployItem("release", str(canonical), "differs", "missing RELEASE_ID")
    dst[Path("RELEASE_ID")] = rid_f.read_bytes()
    if src != dst:
        return DeployItem("release", str(canonical), "differs", "release contents differ")
    for rel in src:
        actual = stat.S_IMODE((dest / rel).stat().st_mode)
        if actual != (0o755 if rel.parts[0] == "bin" else 0o644):
            return DeployItem("release", str(canonical), "mode", f"{rel}: {actual:04o}")
    return DeployItem("release", str(canonical), "same")


def plan_dir_item(dest_root: Path, canonical: Path, expected: int) -> DeployItem:
    """Plan status for one managed host directory."""
    dest = dest_path(dest_root, canonical)
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        return DeployItem("dir", str(canonical), "differs", "non-directory at path")
    if not dest.exists():
        return DeployItem("dir", str(canonical), "missing", f"mode {expected:04o}")
    actual = stat.S_IMODE(dest.stat().st_mode)
    return (
        DeployItem("dir", str(canonical), "same")
        if actual == expected
        else DeployItem("dir", str(canonical), "mode", f"{actual:04o} -> {expected:04o}")
    )


def plan_symlink_item(dest_root: Path, canonical: Path, desired: str) -> DeployItem:
    """Plan status for one managed symlink."""
    dest = dest_path(dest_root, canonical)
    if not os.path.lexists(dest):
        return DeployItem("symlink", str(canonical), "missing", f"-> {desired}")
    if not dest.is_symlink():
        if dest.is_file():
            return DeployItem("symlink", str(canonical), "differs", f"regular file -> {desired}")
        return DeployItem("symlink", str(canonical), "differs", "non-symlink directory at target")
    actual = os.readlink(dest)
    return (
        DeployItem("symlink", str(canonical), "same")
        if actual == desired
        else DeployItem("symlink", str(canonical), "differs", f"{actual} -> {desired}")
    )


def plan_file_item(kind: str, dest_root: Path, canonical: Path, desired: str) -> DeployItem:
    """Plan status for one managed regular file or systemd unit."""
    dest = dest_path(dest_root, canonical)
    if not os.path.lexists(dest):
        return DeployItem(kind, str(canonical), "missing")
    if dest.is_symlink() or not dest.is_file():
        return DeployItem(kind, str(canonical), "differs", "non-file at target")
    if dest.read_text(encoding="utf-8", errors="replace") != desired:
        return DeployItem(kind, str(canonical), "differs")
    actual = stat.S_IMODE(dest.stat().st_mode)
    return (
        DeployItem(kind, str(canonical), "same")
        if actual == 0o644
        else DeployItem(kind, str(canonical), "mode", f"{actual:04o} -> 0644")
    )


def find_retired_paths(dest_root: Path) -> list[Path]:
    """Find legacy host paths matching RETIRED_HOST_PATTERNS."""
    found: set[Path] = set()
    for pattern in RETIRED_HOST_PATTERNS:
        rel = pattern.lstrip("/")
        if any(ch in rel for ch in "*?["):
            found.update(
                Path("/") / m.relative_to(dest_root)
                for m in dest_root.glob(rel)
                if os.path.lexists(m)
            )
        elif os.path.lexists(dest_root / rel):
            found.add(Path(pattern))
    return sorted(found)


def plan_deploy(
    *, source_root: Path, dest_root: Path = Path("/"), release_id: str | None = None
) -> DeployPlan:
    """Compute desired host changes without mutating dest_root."""
    rid = validate_release_id(release_id or resolve_release_id(source_root))
    items: list[DeployItem] = [
        plan_release_item(source_root, dest_root, rid),
        *(plan_dir_item(dest_root, p, m) for p, m in MANAGED_DIRS),
        *(plan_symlink_item(dest_root, p, t) for p, t in managed_symlinks(rid)),
        *(plan_file_item(k, dest_root, p, txt) for k, p, txt in managed_texts(dest_root)),
        *(
            DeployItem("retire", str(p), "present", "move to deploy backup")
            for p in find_retired_paths(dest_root)
        ),
    ]
    return DeployPlan(rid, tuple(items), any(i.status not in {"same", "absent"} for i in items))


def diff_deploy(
    *, source_root: Path, dest_root: Path = Path("/"), release_id: str | None = None
) -> tuple[bool, str]:
    """Return (has_drift, unified_diff_text) describing pending deployment changes."""
    plan = plan_deploy(source_root=source_root, dest_root=dest_root, release_id=release_id)
    if not plan.has_changes:
        return (False, "")
    desired = {str(p): txt for _, p, txt in managed_texts(dest_root)}
    chunks: list[str] = []
    for item in plan.items:
        if item.status in {"same", "absent"}:
            continue
        if item.kind in {"file", "unit"} and item.status in {"missing", "differs"}:
            dest = dest_path(dest_root, Path(item.target))
            old = (
                dest.read_text(encoding="utf-8", errors="replace")
                if (not dest.is_symlink() and dest.is_file())
                else ""
            )
            chunks.append(
                "".join(
                    difflib.unified_diff(
                        old.splitlines(keepends=True),
                        desired[item.target].splitlines(keepends=True),
                        fromfile=f"a{item.target}",
                        tofile=f"b{item.target}",
                    )
                )
            )
        else:
            suffix = f" ({item.detail})" if item.detail else ""
            chunks.append(f"# {item.kind} {item.status}: {item.target}{suffix}\n")
    return (True, "".join(chunks))
