"""Atomic release staging, unit verification, backup of overwritten files, and systemd reload."""

from __future__ import annotations

import compileall
import errno
import os
import shutil
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from ruqola.deploy.plan import (
    MANAGED_DIRS,
    DeployError,
    DeployPlan,
    DeployReport,
    collect_release_files,
    dest_path,
    find_retired_paths,
    managed_symlinks,
    managed_texts,
    plan_deploy,
    plan_file_item,
    plan_symlink_item,
    resolve_release_id,
    validate_release_id,
)
from ruqola.policy import (
    ENABLED_SYSTEMD_UNITS,
    MANAGED_SYSTEMD_UNITS,
    PATHS,
)
from ruqola.render import rendered_units
from ruqola.sysops import (
    HostOps,
    RealHostOps,
    SysOpsError,
    atomic_symlink,
    atomic_write_text,
    file_lock,
    safe_rmtree_nofollow,
)


def _ensure_backup_dir(dest_root: Path, ts: str, cur: Path | None) -> Path:
    if cur is not None:
        return cur
    parent = dest_path(dest_root, PATHS.backup_deploy_dir)
    parent.mkdir(parents=True, exist_ok=True)
    os.chmod(parent, 0o700)
    bdir = parent / ts
    bdir.mkdir(mode=0o700, parents=True, exist_ok=False)
    return bdir


def _move_exdev(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.move(str(src), str(dst))


def apply_deploy(
    *,
    source_root: Path,
    dest_root: Path = Path("/"),
    release_id: str | None = None,
    host: HostOps | None = None,
    verify_units: bool = True,
    run_systemctl: bool = True,
) -> DeployReport:
    """Stage, verify, back up overwritten files, and atomically apply a Ruqola release."""
    rid = validate_release_id(release_id or resolve_release_id(source_root))
    host_ops: HostOps = host or RealHostOps()
    if run_systemctl and dest_root.resolve() != Path("/") and isinstance(host_ops, RealHostOps):
        raise DeployError(
            "Refused live systemctl against non-root dest_root; pass run_systemctl=False"
        )
    dest_release = dest_path(dest_root, PATHS.releases_dir / rid)
    try:
        with file_lock(dest_path(dest_root, PATHS.run_ruqola / "deploy.lock")):
            plan = plan_deploy(source_root=source_root, dest_root=dest_root, release_id=rid)
            if not plan.has_changes:
                restarted = (
                    _apply_systemd(host_ops, False, False, False) if run_systemctl else False
                )
                return DeployReport(rid, dest_release, None, 0, False, restarted)
            return _execute(
                plan, source_root, dest_root, dest_release, host_ops,
                verify_units, run_systemctl,
            )
    except SysOpsError as exc:
        raise DeployError(str(exc)) from exc


def _save_backup_copy(
    dest_root: Path, ts: str, bdir: Path | None, canonical: Path, dest: Path, notes: list[str]
) -> Path | None:
    if not os.path.lexists(dest):
        return bdir
    bdir = _ensure_backup_dir(dest_root, ts, bdir)
    if dest.is_symlink():
        notes.append(f"symlink {canonical} -> {os.readlink(dest)}")
    else:
        saved = bdir / "files" / canonical.relative_to("/")
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest, saved)
        notes.append(f"file {canonical}")
    return bdir


def _apply_fs(
    plan: DeployPlan, source_root: Path, dest_root: Path, dest_release: Path, staging: Path | None
) -> Path | None:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    bdir: Path | None = None
    notes: list[str] = []
    for canonical, mode in MANAGED_DIRS:
        t = dest_path(dest_root, canonical)
        t.mkdir(parents=True, exist_ok=True)
        os.chmod(t, mode)
    if staging is not None:
        if os.path.lexists(dest_release):
            bdir = _ensure_backup_dir(dest_root, ts, bdir)
            _move_exdev(dest_release, bdir / "releases" / plan.release_id)
            notes.append(f"releases {PATHS.releases_dir / plan.release_id}")
        os.replace(staging, dest_release)
    for canonical, link_target in managed_symlinks(plan.release_id):
        dest = dest_path(dest_root, canonical)
        if plan_symlink_item(dest_root, canonical, link_target).status != "same":
            bdir = _save_backup_copy(dest_root, ts, bdir, canonical, dest, notes)
            atomic_symlink(link_target, dest)
    for kind, canonical, text in managed_texts(dest_root):
        dest = dest_path(dest_root, canonical)
        if plan_file_item(kind, dest_root, canonical, text).status != "same":
            bdir = _save_backup_copy(dest_root, ts, bdir, canonical, dest, notes)
            atomic_write_text(dest, text, mode=0o644)
    for canonical in find_retired_paths(dest_root):
        dest = dest_path(dest_root, canonical)
        if os.path.lexists(dest):
            bdir = _ensure_backup_dir(dest_root, ts, bdir)
            _move_exdev(dest, bdir / "retired" / canonical.relative_to("/"))
            notes.append(f"retired {canonical}")
    if bdir is not None:
        prov = (
            f"timestamp={ts}\nrelease_id={plan.release_id}\n"
            f"source_root={source_root}\ndest_root={dest_root}\n"
            + "".join(f"item={n}\n" for n in notes)
        )
        atomic_write_text(bdir / "PROVENANCE", prov, mode=0o600)
    return bdir


def _summarize_plan(plan: DeployPlan) -> tuple[int, bool, bool, bool]:
    for item in plan.items:
        if item.detail.startswith("non-"):
            raise DeployError(f"Refused {item.detail}: {item.target!r}")
    changed = 0
    units_changed, restart_gpuqd, restart_persistenced = False, False, False
    gpuqd_unit = str(PATHS.systemd_dir / "gpuqd.service")
    persistenced_dropin = str(PATHS.nvidia_persistenced_dropin)
    cur_link = str(PATHS.current_link)
    for item in plan.items:
        if item.status in {"same", "absent"}:
            continue
        changed += 1
        if item.kind == "unit":
            units_changed = True
            restart_gpuqd = restart_gpuqd or item.target == gpuqd_unit
            restart_persistenced = restart_persistenced or item.target == persistenced_dropin
        elif item.kind == "release" or (item.kind == "symlink" and item.target == cur_link):
            restart_gpuqd = True
        elif item.kind == "retire" and item.target.startswith(f"{PATHS.systemd_dir}/"):
            units_changed = True
    return (changed, units_changed, restart_gpuqd, restart_persistenced)


def _execute(
    plan: DeployPlan, source_root: Path, dest_root: Path, dest_release: Path,
    host: HostOps, verify_units: bool, run_systemctl: bool,
) -> DeployReport:
    changed, units_changed, restart_gpuqd, restart_persistenced = _summarize_plan(plan)
    rel_changed = any(i.kind == "release" and i.status != "same" for i in plan.items)
    if rel_changed and source_root.resolve() == dest_release.resolve():
        raise DeployError(f"Refused self-apply from installed release {str(dest_release)!r}")

    staging: Path | None = None
    try:
        if rel_changed:
            rel_dir = dest_path(dest_root, PATHS.releases_dir)
            staging = _stage_release(source_root, rel_dir, plan.release_id)
        if verify_units:
            _verify_units(rendered_units(), dest_root, host, staging or dest_release)
        backup_dir = _apply_fs(plan, source_root, dest_root, dest_release, staging)
        staging = None
    except BaseException:
        if staging is not None and staging.exists():
            safe_rmtree_nofollow(staging)
        raise

    restarted = (
        _apply_systemd(host, units_changed, restart_gpuqd, restart_persistenced)
        if run_systemctl
        else False
    )
    return DeployReport(
        plan.release_id, dest_release, backup_dir, changed, units_changed, restarted
    )


def _run_cmd(host: HostOps, argv: list[str]) -> None:
    res = host.run(argv)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise DeployError(f"Command {' '.join(argv)!r} failed (exit {res.returncode}): {detail}")


def _apply_systemd(
    host: HostOps, units_changed: bool, restart_gpuqd: bool, restart_persistenced: bool
) -> bool:
    timers = [u for u in ENABLED_SYSTEMD_UNITS if u.endswith(".timer")]
    services = [u for u in ENABLED_SYSTEMD_UNITS if not u.endswith(".timer")]
    cmds: list[list[str]] = [["systemd-tmpfiles", "--create", str(PATHS.tmpfiles_conf)]]
    if units_changed:
        cmds.append(["systemctl", "daemon-reload"])
    if services:
        cmds.append(["systemctl", "enable", *services])
    if timers:
        cmds.append(["systemctl", "enable", "--now", *timers])
    for argv in cmds:
        _run_cmd(host, argv)
    if (
        restart_persistenced
        and host.run(["systemctl", "is-active", "nvidia-persistenced.service"]).returncode == 0
    ):
        _run_cmd(host, ["systemctl", "restart", "nvidia-persistenced.service"])
    if restart_gpuqd:
        _run_cmd(host, ["systemctl", "restart", "gpuqd.service"])
        return True
    if host.run(["systemctl", "is-active", "gpuqd.service"]).returncode != 0:
        _run_cmd(host, ["systemctl", "start", "gpuqd.service"])
        return True
    return False


def _stage_release(source_root: Path, releases_dir: Path, release_id: str) -> Path:
    src = collect_release_files(source_root)
    src[Path("RELEASE_ID")] = f"{release_id}\n".encode()
    releases_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".staging-{release_id}-", dir=releases_dir))
    try:
        os.chmod(staging, 0o755)
        for rel, content in src.items():
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)
        if not compileall.compile_dir(str(staging / "ruqola"), quiet=1, force=True):
            raise DeployError(f"Bytecode compilation failed for release {release_id!r}")
        for dirpath, dirnames, filenames in os.walk(staging):
            base = Path(dirpath)
            for d in dirnames:
                os.chmod(base / d, 0o755)
            for f in filenames:
                full = base / f
                os.chmod(full, 0o755 if full.relative_to(staging).parts[0] == "bin" else 0o644)
    except BaseException:
        if staging.exists():
            safe_rmtree_nofollow(staging)
        raise
    return staging


def _verify_units(units: Mapping[str, str], dest_root: Path, host: HostOps, staged: Path) -> None:
    if shutil.which("systemd-analyze") is None:
        return
    needs_rewrite = dest_root.resolve() != Path("/") or not (
        (PATHS.current_link / "bin/gpuqd").exists() and PATHS.sbin_admin.exists()
    )
    with tempfile.TemporaryDirectory(prefix="ruqola-unit-verify-") as tmp:
        tmp_dir = Path(tmp)
        gpuqd_bin, admin_bin = staged / "bin/gpuqd", staged / "bin/ruqola-admin"
        if not (gpuqd_bin.is_file() and admin_bin.is_file()):
            gpuqd_bin = admin_bin = Path("/bin/true")
        paths: list[str] = []
        for name in MANAGED_SYSTEMD_UNITS:
            txt = units[name]
            if needs_rewrite:
                txt = txt.replace(f"{PATHS.current_link}/bin/gpuqd", str(gpuqd_bin)).replace(
                    str(PATHS.sbin_admin), str(admin_bin)
                )
            p = tmp_dir / name
            p.write_text(txt, encoding="utf-8")
            paths.append(str(p))
        res = host.run(["systemd-analyze", "verify", "--recursive-errors=no", *paths])
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            raise DeployError(f"systemd-analyze verify failed: {detail}")
