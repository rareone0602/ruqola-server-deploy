from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ruqola.policy import ENV, PATHS, RETIRED_HOST_PATTERNS, SCRATCH
from ruqola.render import (
    merge_etc_environment,
    render_gpuqd_service,
    render_needrestart_conf,
    render_nvidia_persistenced_dropin,
    render_profile_d_ruqola,
    render_quota_check_service,
    render_scratch_cleanup_service,
    render_scratch_cleanup_timer,
    render_scratch_readme,
    render_tmpfiles_conf,
    rendered_units,
)
from ruqola.sysops import (
    SysOpsError,
    atomic_symlink,
    atomic_write_text,
    file_lock,
    safe_rmtree_nofollow,
)


def test_scratch_readme_matches_policy_and_omits_retired_tools() -> None:
    text = render_scratch_readme()
    assert f"{SCRATCH.days_to_keep} days" in text
    assert f"{SCRATCH.days_to_notify} days" in text
    assert "/scratch/datasets/" in text
    assert "quota -ls" in text
    assert "quota -s" not in text
    assert "scratch-status" not in text
    assert "Generated:" not in text


def test_merge_etc_environment_preserves_external_keys_and_is_idempotent() -> None:
    existing = (
        'LANG="en_US.UTF-8"\n'
        'http_proxy="http://proxy.internal:8080"\n'
        'PATH="/usr/local/bin:/usr/bin:/bin"\n'
    )
    merged = merge_etc_environment(existing)
    assert 'LANG="en_US.UTF-8"' in merged
    assert 'http_proxy="http://proxy.internal:8080"' in merged
    assert f'CUDA_HOME="{ENV.cuda_home}"' in merged
    assert f'OMP_NUM_THREADS="{ENV.omp_num_threads}"' in merged
    assert f'CUDA_DEVICE_ORDER="{ENV.cuda_device_order}"' in merged
    assert f'PYTHONUNBUFFERED="{ENV.pythonunbuffered}"' in merged
    for absent in (
        "HF_HOME",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
    ):
        assert absent not in merged
    assert 'PATH="/usr/local/bin:/usr/bin:/bin:/usr/local/cuda/bin"' in merged
    assert merge_etc_environment(merged) == merged

    commented = 'PATH="/usr/bin:/bin" # system default\n'
    merged_commented = merge_etc_environment(commented)
    assert 'PATH="/usr/bin:/bin:/usr/local/cuda/bin"' in merged_commented
    assert "# system default" not in merged_commented


def test_render_profile_d_ruqola_posix_behavior(tmp_path: Path) -> None:
    script = render_profile_d_ruqola()
    assert "UV_CACHE_DIR" not in script
    assert "TRITON_CACHE_DIR" not in script
    assert "export HF_HOME" not in script

    exact_file = tmp_path / "ruqola.sh"
    exact_file.write_text(script, encoding="utf-8")
    syntax = subprocess.run(["/bin/sh", "-n", str(exact_file)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    def _run_profile(
        script_path: Path, *, user: str | None, extra_env: dict[str, str] | None = None
    ) -> dict[str, str]:
        env: dict[str, str] = {"PATH": "/usr/bin:/bin"}
        if user is not None:
            env["USER"] = user
        if extra_env:
            env.update(extra_env)
        probe = (
            f'. "{script_path}"\n'
            'for k in HF_HUB_CACHE HF_DATASETS_CACHE HF_XET_CACHE '
            'TORCH_HOME PIP_CACHE_DIR _c; do\n'
            '  eval "v=\\${$k-__UNSET__}"\n'
            '  printf "%s=%s\\n" "$k" "$v"\n'
            "done\n"
        )
        proc = subprocess.run(
            ["/bin/sh", "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return dict(line.split("=", 1) for line in proc.stdout.splitlines())

    # Verbatim script is a no-op when /scratch/users/$USER does not exist.
    absent_real = _run_profile(exact_file, user="__ruqola_absent_test_user__")
    assert all(val == "__UNSET__" for val in absent_real.values())

    # Point script at tmp_path scratch root to test writable, override, and non-writable branches.
    scratch_base = tmp_path / "scratch_users"
    alice_dir = scratch_base / "alice"
    alice_dir.mkdir(parents=True)
    test_file = tmp_path / "ruqola-test.sh"
    test_file.write_text(
        script.replace(str(PATHS.scratch_users_base), str(scratch_base)),
        encoding="utf-8",
    )

    populated = _run_profile(test_file, user="alice")
    cache_root = f"{alice_dir}/.cache"
    assert populated == {
        "HF_HUB_CACHE": f"{cache_root}/huggingface/hub",
        "HF_DATASETS_CACHE": f"{cache_root}/huggingface/datasets",
        "HF_XET_CACHE": f"{cache_root}/huggingface/xet",
        "TORCH_HOME": f"{cache_root}/torch",
        "PIP_CACHE_DIR": f"{cache_root}/pip",
        "_c": "__UNSET__",
    }

    overridden = _run_profile(
        test_file,
        user="alice",
        extra_env={"HF_HUB_CACHE": "/custom/hub", "PIP_CACHE_DIR": "/custom/pip"},
    )
    assert overridden["HF_HUB_CACHE"] == "/custom/hub"
    assert overridden["PIP_CACHE_DIR"] == "/custom/pip"
    assert overridden["HF_DATASETS_CACHE"] == f"{cache_root}/huggingface/datasets"
    assert overridden["HF_XET_CACHE"] == f"{cache_root}/huggingface/xet"
    assert overridden["TORCH_HOME"] == f"{cache_root}/torch"
    assert overridden["_c"] == "__UNSET__"

    for user_case in ("bob", "", None):
        noop = _run_profile(test_file, user=user_case)
        assert all(val == "__UNSET__" for val in noop.values())

    if os.geteuid() != 0:
        ro_dir = scratch_base / "readonly"
        ro_dir.mkdir(mode=0o500)
        try:
            ro_out = _run_profile(test_file, user="readonly")
            assert all(val == "__UNSET__" for val in ro_out.values())
        finally:
            ro_dir.chmod(0o700)


def test_systemd_units_enforce_security_invariants() -> None:
    gpuqd = render_gpuqd_service()
    pre_line = "ExecStartPre=-+/usr/bin/nvidia-modprobe -c 0 -u"
    start_line = "ExecStart=/opt/ruqola/current/bin/gpuqd"
    assert pre_line in gpuqd
    assert start_line in gpuqd
    assert gpuqd.index(pre_line) < gpuqd.index(start_line)
    assert "LimitNOFILE=65536" in gpuqd
    assert "StateDirectoryMode=0700" in gpuqd
    assert "UMask=0077" in gpuqd
    assert "RuntimeDirectoryMode=0755" in gpuqd
    assert "CAP_SYS_PTRACE" in gpuqd
    assert "Wants=nvidia-persistenced.service" in gpuqd
    assert "After=nvidia-persistenced.service" in gpuqd
    assert "RequiresMountsFor=/home /scratch" in gpuqd

    needrestart = render_needrestart_conf()
    assert needrestart == (
        "# Managed by Ruqola. Do not edit manually.\n"
        "$nrconf{override_rc}{qr(^gpuq-job-)} = 0;\n"
    )

    persistenced_dropin = render_nvidia_persistenced_dropin()
    assert persistenced_dropin == (
        "# Managed by Ruqola. Do not edit manually.\n"
        "[Service]\n"
        "ExecStart=\n"
        "ExecStart=/usr/bin/nvidia-persistenced --user nvidia-persistenced --verbose\n"
    )
    assert "--no-persistence-mode" not in persistenced_dropin

    cleanup_svc = render_scratch_cleanup_service()
    assert "RequiresMountsFor=/scratch" in cleanup_svc
    assert "/scratch/datasets" not in cleanup_svc
    assert str(PATHS.run_ruqola) in cleanup_svc

    quota_svc = render_quota_check_service()
    assert "PrivateDevices=true" not in quota_svc
    assert "ProtectSystem=strict" in quota_svc
    assert "ProtectHome=read-only" in quota_svc
    assert "RequiresMountsFor=/home" in quota_svc

    cleanup_timer = render_scratch_cleanup_timer()
    assert "Requires=" not in cleanup_timer
    assert "OnBootSec=" not in cleanup_timer
    assert "OnCalendar=*-*-* 02:00:00" in cleanup_timer

    tmpfiles = render_tmpfiles_conf()
    assert "d /run/ruqola 0700 root root -" in tmpfiles
    assert "d /var/lib/gpuq-public 0755 root root -" in tmpfiles


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze missing")
def test_rendered_systemd_units_pass_systemd_analyze_verify(tmp_path: Path) -> None:
    units = rendered_units()
    paths: list[Path] = []
    for name, content in units.items():
        # Point ExecStart at an existing executable inside tmp_path so verify checks directives.
        target = tmp_path / name
        fake_bin = tmp_path / "exec-stub"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        rewritten = content.replace("/opt/ruqola/current/bin/gpuqd", str(fake_bin)).replace(
            "/usr/local/sbin/ruqola-admin", str(fake_bin)
        )
        target.write_text(rewritten, encoding="utf-8")
        paths.append(target)

    proc = subprocess.run(
        ["systemd-analyze", "verify", "--recursive-errors=no", *(str(p) for p in paths)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_sysops_atomic_write_symlink_lock_and_safe_rmtree(tmp_path: Path) -> None:
    file_path = tmp_path / "cfg" / "data.txt"
    atomic_write_text(file_path, "hello\n", mode=0o600)
    assert file_path.read_text(encoding="utf-8") == "hello\n"
    assert (file_path.stat().st_mode & 0o777) == 0o600

    link_path = tmp_path / "current"
    atomic_symlink(tmp_path / "v1", link_path)
    assert link_path.readlink() == tmp_path / "v1"
    atomic_symlink(tmp_path / "v2", link_path)
    assert link_path.readlink() == tmp_path / "v2"

    lock_path = tmp_path / "run" / "test.lock"
    with (
        file_lock(lock_path),
        pytest.raises(SysOpsError, match="Lock busy"),
        file_lock(lock_path),
    ):
        pass

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "keep.txt"
    secret.write_text("safe", encoding="utf-8")

    victim = tmp_path / "victim"
    (victim / "sub").mkdir(parents=True)
    (victim / "sub" / "a.txt").write_text("x", encoding="utf-8")
    (victim / "escape").symlink_to(outside)

    safe_rmtree_nofollow(victim)
    assert not victim.exists()
    assert secret.read_text(encoding="utf-8") == "safe"

    protected = tmp_path / "datasets"
    protected.mkdir()
    (protected / "keep.bin").write_bytes(b"precious")
    with pytest.raises(SysOpsError, match="protected path"):
        safe_rmtree_nofollow(protected, forbidden_paths=frozenset({protected}))
    assert (protected / "keep.bin").is_file()


def test_retired_patterns_include_legacy_host_artifacts() -> None:
    expected = {
        "/usr/local/bin/scratch-cleanup.sh",
        "/usr/local/bin/scratch-status",
        "/etc/profile.d/cuda.sh",
        "/etc/systemd/system/scratch-cleanup.service",
        "/etc/systemd/system/scratch-cleanup.timer",
        "/usr/local/lib/ruqola-admin",
        "/usr/local/lib/gpuq-v3",
    }
    assert expected <= set(RETIRED_HOST_PATTERNS)
