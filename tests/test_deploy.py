from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from ruqola import deploy
from ruqola.deploy import (
    DeployError,
    apply_deploy,
    build_bundle,
    diff_deploy,
    plan_deploy,
    resolve_release_id,
    run_doctor,
)
from ruqola.policy import MANAGED_SYSTEMD_UNITS, PATHS
from ruqola.render import (
    render_needrestart_conf,
    render_nvidia_persistenced_dropin,
    render_profile_d_ruqola,
)
from ruqola.sysops import CommandResult, file_lock

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeHost:
    def __init__(self, handler: Callable[[list[str]], CommandResult] | None = None) -> None:
        self.calls: list[list[str]] = []
        self._handler = handler

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float | None = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        del stdin_text, timeout, env
        cmd = list(argv)
        self.calls.append(cmd)
        if self._handler is not None:
            return self._handler(cmd)
        return CommandResult(0, "", "")

    def is_mount(self, path: Path) -> bool:
        del path
        return True

    def disk_usage(self, path: Path) -> tuple[int, int, int]:
        del path
        return (10**12, 10**11, 9 * 10**11)

    def effective_uid(self) -> int:
        return 0


def _make_mini_source(base: Path) -> Path:
    src = base / "src"
    (src / "ruqola").mkdir(parents=True)
    (src / "bin").mkdir()
    (src / "deploy").mkdir()
    (src / "docs").mkdir()
    (src / "tests").mkdir()
    (src / "ruqola" / "__init__.py").write_text('__version__ = "2.0.0"\n', encoding="utf-8")
    for script in ("gpuq", "gpuqd", "ruqola-admin"):
        p = src / "bin" / script
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    (src / "deploy" / "apt-packages.txt").write_text("python3\n", encoding="utf-8")
    (src / "deploy" / "smtp.toml.example").write_text(
        'host = "smtp.example.com"\n', encoding="utf-8"
    )
    (src / "pyproject.toml").write_text('[project]\nname = "ruqola"\n', encoding="utf-8")
    (src / "README.md").write_text("# Ruqola\n", encoding="utf-8")
    (src / "pyrightconfig.json").write_text("{}\n", encoding="utf-8")
    (src / "check.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (src / "check.sh").chmod(0o755)
    (src / "docs" / ".nojekyll").write_text("", encoding="utf-8")
    (src / "docs" / "index.html").write_text("<!doctype html><html></html>\n", encoding="utf-8")
    return src


def _seed_sysctls(root: Path) -> None:
    for rel in ("proc/sys/fs/protected_hardlinks", "proc/sys/fs/protected_symlinks"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("1\n", encoding="utf-8")


def test_resolve_release_id_git_bundle_and_local(tmp_path: Path) -> None:
    git_rid = resolve_release_id(REPO_ROOT)
    assert git_rid.startswith("2.0.0-")
    assert git_rid != "2.0.0-local"

    plain = tmp_path / "plain"
    plain.mkdir()
    assert resolve_release_id(plain) == "2.0.0-local"

    (plain / "RELEASE_ID").write_text("2.0.0-abcdef123456\n", encoding="utf-8")
    assert resolve_release_id(plain) == "2.0.0-abcdef123456"

    with pytest.raises(DeployError, match="invalid release_id"):
        plan_deploy(
            source_root=_make_mini_source(tmp_path), dest_root=tmp_path / "r", release_id="../bad"
        )


def test_plan_diff_apply_and_idempotency(tmp_path: Path) -> None:
    src = _make_mini_source(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    (root / "etc").mkdir()
    (root / "etc" / "environment").write_text('LANG="en_US.UTF-8"\n', encoding="utf-8")

    initial = plan_deploy(source_root=src, dest_root=root, release_id="2.0.0-test1")
    assert initial.has_changes is True

    has_drift, diff_text = diff_deploy(source_root=src, dest_root=root, release_id="2.0.0-test1")
    assert has_drift is True
    assert "CUDA_HOME" in diff_text

    host = _FakeHost()
    report = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-test1",
        host=host,
        verify_units=False,
        run_systemctl=False,
    )
    assert report.changed_count > 0
    assert report.units_changed is True
    assert report.gpuqd_restarted is False
    assert report.backup_dir is not None
    assert (report.backup_dir / "PROVENANCE").is_file()
    assert (report.backup_dir / "files" / "etc" / "environment").read_text(encoding="utf-8") == (
        'LANG="en_US.UTF-8"\n'
    )
    env_text = (root / "etc" / "environment").read_text(encoding="utf-8")
    assert 'CUDA_HOME="/usr/local/cuda"' in env_text
    assert 'OMP_NUM_THREADS="8"' in env_text
    assert 'CUDA_DEVICE_ORDER="PCI_BUS_ID"' in env_text
    assert 'PYTHONUNBUFFERED="1"' in env_text
    assert "HF_HOME" not in env_text
    assert not (root / "etc" / "security" / "pam_env.conf").exists()

    profile_file = root / "etc" / "profile.d" / "ruqola.sh"
    assert profile_file.is_file()
    assert stat.S_IMODE(profile_file.stat().st_mode) == 0o644
    assert profile_file.read_text(encoding="utf-8") == render_profile_d_ruqola()

    needrestart_file = root / "etc" / "needrestart" / "conf.d" / "ruqola.conf"
    assert needrestart_file.is_file()
    assert stat.S_IMODE(needrestart_file.stat().st_mode) == 0o644
    assert needrestart_file.read_text(encoding="utf-8") == render_needrestart_conf()

    persistenced_dropin = (
        root / "etc" / "systemd" / "system" / "nvidia-persistenced.service.d" / "ruqola.conf"
    )
    assert persistenced_dropin.is_file()
    assert stat.S_IMODE(persistenced_dropin.stat().st_mode) == 0o644
    assert persistenced_dropin.read_text(encoding="utf-8") == render_nvidia_persistenced_dropin()

    assert os.readlink(root / "opt/ruqola/current") == "releases/2.0.0-test1"
    assert (root / "opt/ruqola/releases/2.0.0-test1/RELEASE_ID").read_text(encoding="utf-8") == (
        "2.0.0-test1\n"
    )
    assert stat.S_IMODE((root / "var/lib/gpuq").stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "opt/ruqola/releases/2.0.0-test1/bin/gpuq").stat().st_mode) == 0o755
    for unit in MANAGED_SYSTEMD_UNITS:
        assert (root / "etc/systemd/system" / unit).is_file()

    clean_plan = plan_deploy(source_root=src, dest_root=root, release_id="2.0.0-test1")
    assert clean_plan.has_changes is False
    assert diff_deploy(source_root=src, dest_root=root, release_id="2.0.0-test1") == (False, "")

    second = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-test1",
        host=host,
        verify_units=False,
        run_systemctl=False,
    )
    assert second.changed_count == 0
    assert second.backup_dir is None


def test_apply_deploy_selective_gpuqd_restart_and_same_id_replace(tmp_path: Path) -> None:
    src = _make_mini_source(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    host = _FakeHost()

    first = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-r1",
        host=host,
        verify_units=False,
        run_systemctl=True,
    )
    assert first.gpuqd_restarted is True
    assert ["systemctl", "daemon-reload"] in host.calls
    assert ["systemctl", "restart", "nvidia-persistenced.service"] in host.calls
    assert ["systemctl", "restart", "gpuqd.service"] in host.calls
    assert host.calls.index(["systemctl", "restart", "nvidia-persistenced.service"]) < (
        host.calls.index(["systemctl", "restart", "gpuqd.service"])
    )

    # Config-only change must NOT restart gpuqd, nvidia-persistenced, or reload systemd.
    host.calls.clear()
    (root / "scratch" / "README.txt").write_text("drifted\n", encoding="utf-8")
    cfg_rep = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-r1",
        host=host,
        verify_units=False,
        run_systemctl=True,
    )
    assert cfg_rep.changed_count == 1
    assert cfg_rep.units_changed is False
    assert cfg_rep.gpuqd_restarted is False
    assert ["systemctl", "restart", "gpuqd.service"] not in host.calls
    assert ["systemctl", "restart", "nvidia-persistenced.service"] not in host.calls
    assert ["systemctl", "daemon-reload"] not in host.calls

    # Drop-in-only drift reloads systemd and restarts nvidia-persistenced without restarting gpuqd.
    host.calls.clear()
    dropin = root / "etc/systemd/system/nvidia-persistenced.service.d/ruqola.conf"
    dropin.write_text("# drifted\n", encoding="utf-8")
    dropin_rep = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-r1",
        host=host,
        verify_units=False,
        run_systemctl=True,
    )
    assert dropin_rep.changed_count == 1
    assert dropin_rep.units_changed is True
    assert dropin_rep.gpuqd_restarted is False
    assert ["systemctl", "daemon-reload"] in host.calls
    assert ["systemctl", "restart", "nvidia-persistenced.service"] in host.calls
    assert ["systemctl", "restart", "gpuqd.service"] not in host.calls

    # When nvidia-persistenced is inactive, drop-in drift reloads systemd without restarting it.
    inactive_host = _FakeHost(
        lambda cmd: CommandResult(3, "inactive\n", "")
        if cmd == ["systemctl", "is-active", "nvidia-persistenced.service"]
        else CommandResult(0, "", "")
    )
    dropin.write_text("# drifted again\n", encoding="utf-8")
    inactive_rep = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-r1",
        host=inactive_host,
        verify_units=False,
        run_systemctl=True,
    )
    assert inactive_rep.units_changed is True
    assert ["systemctl", "daemon-reload"] in inactive_host.calls
    assert ["systemctl", "restart", "nvidia-persistenced.service"] not in inactive_host.calls

    # Drifted same-ID release archives previous release tree and restarts gpuqd only.
    host.calls.clear()
    (src / "ruqola" / "extra.py").write_text("X = 1\n", encoding="utf-8")
    rel_rep = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-r1",
        host=host,
        verify_units=False,
        run_systemctl=True,
    )
    assert rel_rep.gpuqd_restarted is True
    assert ["systemctl", "restart", "nvidia-persistenced.service"] not in host.calls
    assert rel_rep.backup_dir is not None
    assert (rel_rep.backup_dir / "releases" / "2.0.0-r1" / "ruqola" / "__init__.py").is_file()
    assert (root / "opt/ruqola/releases/2.0.0-r1/ruqola/extra.py").is_file()


def test_apply_deploy_retires_legacy_host_files(tmp_path: Path) -> None:
    src = _make_mini_source(tmp_path)
    root = tmp_path / "root"
    root.mkdir()

    retired_files = [
        "usr/local/bin/scratch-cleanup.sh",
        "usr/local/bin/scratch-status",
        "usr/local/bin/gpuq.bak-20261210",
        "etc/profile.d/cuda.sh",
        "etc/systemd/system/scratch-cleanup.timer",
        "etc/systemd/system/scratch-cleanup.service",
    ]
    for rel in retired_files:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# legacy\n", encoding="utf-8")
    for rel_dir in ("usr/local/lib/ruqola-admin", "usr/local/lib/gpuq-v3"):
        d = root / rel_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "legacy.py").write_text("# legacy\n", encoding="utf-8")

    host = _FakeHost()
    report = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-retire",
        host=host,
        verify_units=False,
        run_systemctl=True,
    )
    assert report.backup_dir is not None
    assert report.units_changed is True
    assert ["systemctl", "daemon-reload"] in host.calls

    for rel in retired_files:
        assert not (root / rel).exists()
        assert (report.backup_dir / "retired" / rel).is_file()
    for rel_dir in ("usr/local/lib/ruqola-admin", "usr/local/lib/gpuq-v3"):
        assert not (root / rel_dir).exists()
        assert (report.backup_dir / "retired" / rel_dir / "legacy.py").is_file()


def test_apply_deploy_fails_closed_on_compile_verify_lock_and_bad_targets(tmp_path: Path) -> None:
    src = _make_mini_source(tmp_path)
    root = tmp_path / "root"
    root.mkdir()

    # Syntax error in source must fail staging without creating release dir.
    (src / "ruqola" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(DeployError, match="Bytecode compilation failed"):
        apply_deploy(
            source_root=src,
            dest_root=root,
            release_id="2.0.0-bad",
            host=_FakeHost(),
            verify_units=False,
            run_systemctl=False,
        )
    assert not (root / "opt/ruqola/releases/2.0.0-bad").exists()
    (src / "ruqola" / "broken.py").unlink()

    # systemd-analyze failure must abort before mutating root.
    if shutil.which("systemd-analyze") is not None:
        failing = _FakeHost(
            lambda cmd: CommandResult(1, "", "bad unit")
            if cmd[0] == "systemd-analyze"
            else CommandResult(0, "", "")
        )
        with pytest.raises(DeployError, match="systemd-analyze verify failed"):
            apply_deploy(
                source_root=src,
                dest_root=root,
                release_id="2.0.0-badunit",
                host=failing,
                verify_units=True,
                run_systemctl=False,
            )
        assert not (root / "opt/ruqola/releases/2.0.0-badunit").exists()

    # Held deploy lock raises DeployError.
    with (
        file_lock(root / "run/ruqola/deploy.lock"),
        pytest.raises(DeployError, match="Lock busy"),
    ):
        apply_deploy(
            source_root=src,
            dest_root=root,
            release_id="2.0.0-lock",
            host=_FakeHost(),
            verify_units=False,
            run_systemctl=False,
        )

    # Non-directory at managed directory path raises DeployError.
    (root / "var/lib").mkdir(parents=True, exist_ok=True)
    (root / "var/lib/gpuq").write_text("file\n", encoding="utf-8")
    with pytest.raises(DeployError, match="non-directory"):
        apply_deploy(
            source_root=src,
            dest_root=root,
            release_id="2.0.0-nondir",
            host=_FakeHost(),
            verify_units=False,
            run_systemctl=False,
        )

    # Live systemctl against non-root dest_root with RealHostOps is refused.
    with pytest.raises(DeployError, match="non-root dest_root"):
        apply_deploy(source_root=src, dest_root=root, release_id="2.0.0-live", run_systemctl=True)


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze missing")
def test_apply_deploy_runs_real_systemd_analyze_verify(tmp_path: Path) -> None:
    src = _make_mini_source(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    report = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-realverify",
        verify_units=True,
        run_systemctl=False,
    )
    assert report.changed_count > 0


def test_run_doctor_checks_all_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _make_mini_source(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    _seed_sysctls(root)
    uvm_dev = root / "dev" / "nvidia-uvm"
    uvm_dev.parent.mkdir(parents=True, exist_ok=True)
    uvm_dev.write_text("", encoding="utf-8")
    apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-doc",
        host=_FakeHost(),
        verify_units=False,
        run_systemctl=False,
    )

    mounts = tmp_path / "mounts"
    mounts.write_text("/dev/md0 /scratch ext4 rw,relatime 0 0\n", encoding="utf-8")
    seen_reqs: list[dict[str, object]] = []

    def _ok_status(
        req: dict[str, object], path: str | None = None, timeout: float = 5.0
    ) -> dict[str, object]:
        del path, timeout
        seen_reqs.append(dict(req))
        return {"ok": True, "host": "ruqola", "enforcing": False, "driver": True, "error": ""}

    monkeypatch.setattr(deploy.doctor.protocol, "call", _ok_status)

    def _healthy(cmd: list[str]) -> CommandResult:
        if cmd[0] == "quotaon":
            return CommandResult(0, "user quota on /home (/dev/lv-home) is on\n", "")
        if cmd[0] == "nvidia-smi":
            return CommandResult(0, "Enabled\nEnabled\n", "")
        if cmd[:2] in (["systemctl", "is-enabled"], ["systemctl", "is-active"]):
            return CommandResult(0, "enabled\n" if cmd[1] == "is-enabled" else "active\n", "")
        return CommandResult(0, "", "")

    checks = run_doctor(
        source_root=src,
        dest_root=root,
        host=_FakeHost(_healthy),
        check_live_host=True,
        check_live_gpuq=True,
        release_id="2.0.0-doc",
        expected_smtp_uid=os.getuid(),
        mounts_path=mounts,
    )
    by_name = {c.name: c for c in checks}
    assert all(c.ok for c in checks), [(c.name, c.detail) for c in checks if not c.ok]
    assert seen_reqs == [{"op": "status"}]
    assert by_name["retired_host_files"].ok is True
    assert by_name["scratch_mount"].ok is True
    assert by_name["nvidia_uvm"].ok is True
    assert by_name["nvidia_persistence"].ok is True
    assert "2 GPU(s)" in by_name["nvidia_persistence"].detail

    # Doctor must fail gpuqd_socket when driver is False or daemon reports an error.
    for bad_reply in (
        {"ok": True, "host": "ruqola", "enforcing": False, "driver": False, "error": ""},
        {"ok": True, "host": "ruqola", "enforcing": False, "driver": True, "error": "paused"},
    ):
        monkeypatch.setattr(
            deploy.doctor.protocol, "call", lambda req, path=None, timeout=5.0, r=bad_reply: r
        )
        res_map = {
            c.name: c
            for c in run_doctor(
                source_root=src,
                dest_root=root,
                host=_FakeHost(_healthy),
                check_live_host=True,
                check_live_gpuq=True,
                release_id="2.0.0-doc",
                expected_smtp_uid=os.getuid(),
                mounts_path=mounts,
            )
        }
        assert res_map["gpuqd_socket"].ok is False

    monkeypatch.setattr(deploy.doctor.protocol, "call", _ok_status)

    # Introduce failures: loose SMTP 0644, noatime /scratch, inactive quota, legacy retired file.
    smtp = root / PATHS.smtp_config.relative_to("/")
    smtp.write_text('host = "smtp.example.com"\n', encoding="utf-8")
    smtp.chmod(0o644)
    (root / "usr/local/bin").mkdir(parents=True, exist_ok=True)
    (root / "usr/local/bin/scratch-cleanup.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    uvm_dev.unlink()
    mounts.write_text("/dev/md0 /scratch ext4 rw,noatime 0 0\n", encoding="utf-8")

    def _unhealthy(cmd: list[str]) -> CommandResult:
        if cmd[0] == "quotaon":
            return CommandResult(0, "user quota on /home (/dev/lv-home) is off\n", "")
        if cmd[0] == "nvidia-smi":
            return CommandResult(0, "Enabled\nDisabled\n", "")
        return _healthy(cmd)

    bad = {
        c.name: c
        for c in run_doctor(
            source_root=src,
            dest_root=root,
            host=_FakeHost(_unhealthy),
            check_live_host=True,
            check_live_gpuq=True,
            release_id="2.0.0-doc",
            expected_smtp_uid=os.getuid(),
            mounts_path=mounts,
        )
    }
    assert bad["smtp_config"].ok is False
    assert bad["retired_host_files"].ok is False
    assert bad["scratch_mount"].ok is False
    assert bad["home_quota"].ok is False
    assert bad["nvidia_uvm"].ok is False
    assert bad["nvidia_persistence"].ok is False
    assert "gpu1=Disabled" in bad["nvidia_persistence"].detail

    # Read-only /scratch mount must also fail doctor.
    mounts.write_text("/dev/nvme1n1p1 /scratch ext4 ro,relatime 0 0\n", encoding="utf-8")
    ro_checks = {
        c.name: c
        for c in run_doctor(
            source_root=src,
            dest_root=root,
            host=_FakeHost(_healthy),
            check_live_host=True,
            check_live_gpuq=False,
            release_id="2.0.0-doc",
            expected_smtp_uid=os.getuid(),
            mounts_path=mounts,
        )
    }
    assert ro_checks["scratch_mount"].ok is False
    assert "read-only" in ro_checks["scratch_mount"].detail


def test_build_bundle_deterministic_and_extractable_without_git(tmp_path: Path) -> None:
    src = _make_mini_source(tmp_path)
    out1, out2 = tmp_path / "b1", tmp_path / "b2"
    b1, sha1 = build_bundle(source_root=src, output_dir=out1, release_id="2.0.0-det")
    b2, sha2 = build_bundle(source_root=src, output_dir=out2, release_id="2.0.0-det")
    assert b1.read_bytes() == b2.read_bytes()
    assert sha1.read_text(encoding="utf-8") == sha2.read_text(encoding="utf-8")
    digest = hashlib.sha256(b1.read_bytes()).hexdigest()
    assert sha1.read_text(encoding="utf-8").strip() == f"{digest}  ruqola-2.0.0-det.tar.gz"

    extract_dir = tmp_path / "extracted"
    with tarfile.open(b1, "r:gz") as tf:
        tf.extractall(extract_dir, filter="data")
    unpacked = extract_dir / "ruqola-2.0.0-det"
    assert resolve_release_id(unpacked) == "2.0.0-det"

    fake_root = tmp_path / "fake_root"
    fake_root.mkdir()
    rep = apply_deploy(
        source_root=unpacked,
        dest_root=fake_root,
        host=_FakeHost(),
        verify_units=False,
        run_systemctl=False,
    )
    assert rep.release_id == "2.0.0-det"
    assert plan_deploy(source_root=unpacked, dest_root=fake_root).has_changes is False


def test_apply_deploy_converges_systemd_when_no_fs_changes_and_replaces_regular_symlink_target(
    tmp_path: Path,
) -> None:
    src = _make_mini_source(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    # Seed legacy regular file at /usr/local/bin/gpuq; deploy must back it up and replace it.
    legacy_gpuq = root / "usr/local/bin/gpuq"
    legacy_gpuq.parent.mkdir(parents=True)
    legacy_gpuq.write_text("#!/bin/sh\necho legacy\n", encoding="utf-8")

    # Seed untracked secret in source deploy/ — must NEVER be staged or bundled.
    (src / "deploy" / "smtp.toml").write_text('password = "top-secret"\n', encoding="utf-8")

    first = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-conv",
        host=_FakeHost(),
        verify_units=False,
        run_systemctl=False,
    )
    assert first.backup_dir is not None
    assert (first.backup_dir / "files" / "usr/local/bin/gpuq").read_text(encoding="utf-8") == (
        "#!/bin/sh\necho legacy\n"
    )
    assert legacy_gpuq.is_symlink()
    assert not (root / "opt/ruqola/releases/2.0.0-conv/deploy/smtp.toml").exists()

    # Bundle must also exclude untracked deploy/smtp.toml even without .git.
    bpath, _ = build_bundle(source_root=src, output_dir=tmp_path / "dist", release_id="2.0.0-conv")
    with tarfile.open(bpath, "r:gz") as tf:
        names = tf.getnames()
    assert not any(n.endswith("deploy/smtp.toml") for n in names)
    assert any(n.endswith("deploy/smtp.toml.example") for n in names)

    # Retry with plan.has_changes=False and gpuqd inactive must converge systemd and start gpuqd.
    gpuqd_active = {"state": False}

    def _sys_handler(cmd: list[str]) -> CommandResult:
        if cmd[:2] == ["systemctl", "is-active"]:
            if cmd[2] == "gpuqd.service":
                return (
                    CommandResult(0, "active\n", "")
                    if gpuqd_active["state"]
                    else CommandResult(3, "inactive\n", "")
                )
            return CommandResult(3, "inactive\n", "")
        if cmd == ["systemctl", "start", "gpuqd.service"]:
            gpuqd_active["state"] = True
        return CommandResult(0, "", "")

    host = _FakeHost(_sys_handler)
    retry = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-conv",
        host=host,
        verify_units=False,
        run_systemctl=True,
    )
    assert retry.changed_count == 0
    assert retry.gpuqd_restarted is True
    assert ["systemd-tmpfiles", "--create", str(PATHS.tmpfiles_conf)] in host.calls
    assert ["systemctl", "start", "gpuqd.service"] in host.calls
    assert ["systemctl", "restart", "gpuqd.service"] not in host.calls

    # Third call when gpuqd is already active must NOT start or restart gpuqd.
    host.calls.clear()
    steady = apply_deploy(
        source_root=src,
        dest_root=root,
        release_id="2.0.0-conv",
        host=host,
        verify_units=False,
        run_systemctl=True,
    )
    assert steady.gpuqd_restarted is False
    assert ["systemctl", "start", "gpuqd.service"] not in host.calls
    assert ["systemctl", "restart", "gpuqd.service"] not in host.calls

    # Symlink in release payload must be refused; directory at symlink target must be refused.
    (src / "ruqola" / "link.py").symlink_to(src / "ruqola" / "__init__.py")
    with pytest.raises(DeployError, match="symlink"):
        plan_deploy(source_root=src, dest_root=root, release_id="2.0.0-conv")
    (src / "ruqola" / "link.py").unlink()

    legacy_gpuq.unlink()
    legacy_gpuq.mkdir()
    with pytest.raises(DeployError, match="non-symlink directory"):
        apply_deploy(
            source_root=src,
            dest_root=root,
            release_id="2.0.0-conv",
            host=_FakeHost(),
            verify_units=False,
            run_systemctl=False,
        )
