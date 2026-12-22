"""Deterministic renderers for host config files, README, and systemd units."""

from __future__ import annotations

import re

from ruqola.policy import ENV, GPUQ, PATHS, QUOTA, SCRATCH

_ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def render_scratch_readme() -> str:
    """Render deterministic /scratch/README.txt directly from policy constants."""
    warn_lead = SCRATCH.days_to_keep - SCRATCH.days_to_notify
    return (
        "SCRATCH FOLDER USAGE GUIDELINES\n"
        "==============================\n"
        "\n"
        "This scratch space is for temporary storage of datasets and computational work.\n"
        "\n"
        "RETENTION POLICY\n"
        "----------------\n"
        f"A file is deleted once it has gone {SCRATCH.days_to_keep} days with NO READ and NO CHANGE.\n"
        "Both count: opening a file resets its clock, and so does any change to it,\n"
        "including copying, unzipping or moving it in. Moving a whole folder in does not\n"
        "reset the files inside it.\n"
        f"You are emailed a warning after {SCRATCH.days_to_notify} days, about {warn_lead} days before removal.\n"
        "\n"
        "/scratch/datasets/ is EXEMPT and is never automatically cleaned.\n"
        "\n"
        "To check your space and files at risk:\n"
        "  df -h /scratch\n"
        "  du -sh /scratch/users/$USER\n"
        f"  find /scratch/users/$USER -type f -atime +{SCRATCH.days_to_notify} -ctime +{SCRATCH.days_to_notify}\n"
        "  quota -s   # home directory quota\n"
        "\n"
        "DIRECTORY STRUCTURE\n"
        "-------------------\n"
        "/scratch/\n"
        "|-- shared/     - Shared space for all users (group writable)\n"
        "|-- temp/       - Scratch space, world writable with sticky bit\n"
        "|-- datasets/   - Shared datasets - EXEMPT from automatic cleanup\n"
        "`-- users/      - Individual user directories\n"
        "    |-- <you>/  - Your personal scratch space\n"
        "    `-- ...\n"
        "\n"
        f"Note: shared/, temp/ and users/ are ALL subject to the same {SCRATCH.days_to_keep}-day rule.\n"
        f"Empty directories in them are also removed once they are {SCRATCH.days_to_keep} days old.\n"
        "\n"
        "IMPORTANT RULES\n"
        "---------------\n"
        f"1. Files neither read nor changed for {SCRATCH.days_to_keep} days are deleted automatically\n"
        "2. This is NOT a backup location - keep anything important elsewhere\n"
        "3. Large datasets belong in /scratch/datasets/ so they are shared and exempt\n"
        "4. Use appropriate subdirectories for your work\n"
        "5. Be respectful of shared space\n"
        "\n"
        "ACCESS PERMISSIONS\n"
        "------------------\n"
        "- Your personal directory (/scratch/users/<you>/): full control\n"
        "- Shared directories: read/write for all scratch-users group members\n"
        "- Temp directory: world writable with sticky bit (your files are protected)\n"
        "\n"
        "For questions or issues, contact your system administrator.\n"
        "\n"
        "This file is managed by ruqola-admin deploy; do not edit it by hand.\n"
    )


def _unquote_env(raw: str) -> str:
    stripped = raw.strip()
    if stripped and stripped[0] in {'"', "'"}:
        quote = stripped[0]
        chars: list[str] = []
        escaped = False
        for ch in stripped[1:]:
            if escaped:
                chars.append(ch)
                escaped = False
                continue
            if ch == "\\" and quote == '"':
                escaped = True
                continue
            if ch == quote:
                return "".join(chars)
            chars.append(ch)
        return "".join(chars)
    for idx, ch in enumerate(stripped):
        if ch == "#" and (idx == 0 or stripped[idx - 1].isspace()):
            return stripped[:idx].rstrip()
    return stripped


def merge_etc_environment(existing: str) -> str:
    """Merge Ruqola environment keys into /etc/environment without dropping external keys."""
    managed_scalar = {
        "CUDA_HOME": ENV.cuda_home,
        "OMP_NUM_THREADS": ENV.omp_num_threads,
        "CUDA_DEVICE_ORDER": ENV.cuda_device_order,
        "PYTHONUNBUFFERED": ENV.pythonunbuffered,
    }
    seen_keys: set[str] = set()
    output: list[str] = []

    for line in existing.splitlines():
        match = _ENV_LINE_RE.match(line)
        if not match:
            output.append(line)
            continue
        key, raw_value = match.group(1), match.group(2)
        if key == "PATH":
            parts = [p for p in _unquote_env(raw_value).split(":") if p]
            if ENV.cuda_bin not in parts:
                parts.append(ENV.cuda_bin)
            output.append(f'PATH="{":".join(parts)}"')
            seen_keys.add("PATH")
        elif key in managed_scalar:
            output.append(f'{key}="{managed_scalar[key]}"')
            seen_keys.add(key)
        else:
            output.append(line)

    if "PATH" not in seen_keys:
        output.insert(0, f'PATH="{ENV.default_path}"')
    for key, value in managed_scalar.items():
        if key not in seen_keys:
            output.append(f'{key}="{value}"')

    return "\n".join(output).rstrip("\n") + "\n"


def render_profile_d_ruqola() -> str:
    """Render POSIX /etc/profile.d/ruqola.sh for per-user scratch ML/package caches."""
    base = PATHS.scratch_users_base
    return (
        "# Managed by ruqola-admin deploy; do not edit by hand.\n"
        "# Redirect large replaceable ML/package caches to personal scratch (0750) while\n"
        "# keeping HF_HOME (tokens/config) and uv cache private on home (~).\n"
        f'if [ -n "${{USER:-}}" ] && [ -d "{base}/$USER" ] && [ -w "{base}/$USER" ]; then\n'
        f'    _c="{base}/$USER/.cache"\n'
        '    export HF_HUB_CACHE="${HF_HUB_CACHE:-$_c/huggingface/hub}"\n'
        '    export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$_c/huggingface/datasets}"\n'
        '    export HF_XET_CACHE="${HF_XET_CACHE:-$_c/huggingface/xet}"\n'
        '    export TORCH_HOME="${TORCH_HOME:-$_c/torch}"\n'
        '    export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$_c/pip}"\n'
        "    unset _c\n"
        "fi\n"
    )


def render_tmpfiles_conf() -> str:
    """Render /etc/tmpfiles.d/ruqola.conf to provision root-only runtime and public ledger dirs."""
    return (
        f"d {PATHS.run_ruqola} 0700 root root -\n"
        f"d {PATHS.gpuq_public_dir} 0755 root root -\n"
    )


def render_needrestart_conf() -> str:
    """Render /etc/needrestart/conf.d/ruqola.conf to exempt running gpuq job units."""
    return (
        "# Managed by Ruqola. Do not edit manually.\n"
        "$nrconf{override_rc}{qr(^gpuq-job-)} = 0;\n"
    )


def render_nvidia_persistenced_dropin() -> str:
    """Render nvidia-persistenced.service drop-in without Ubuntu's --no-persistence-mode."""
    return (
        "# Managed by Ruqola. Do not edit manually.\n"
        "[Service]\n"
        "ExecStart=\n"
        "ExecStart=/usr/bin/nvidia-persistenced --user nvidia-persistenced --verbose\n"
    )


def render_gpuqd_service() -> str:
    """Render gpuqd.service with isolated launcher, private state, and nvidia-uvm preload."""
    return (
        "[Unit]\n"
        "Description=Ruqola GPU queue daemon (gpuqd)\n"
        "Wants=nvidia-persistenced.service\n"
        "After=nvidia-persistenced.service\n"
        f"RequiresMountsFor={PATHS.home_base} {PATHS.scratch_mount}\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        "ExecStartPre=-+/usr/bin/nvidia-modprobe -c 0 -u\n"
        f"ExecStart={PATHS.current_link}/bin/gpuqd\n"
        f"LimitNOFILE={GPUQ.daemon_limit_nofile}\n"
        "Restart=always\n"
        "RestartSec=2\n"
        "KillMode=process\n"
        "RuntimeDirectory=gpuq\n"
        "RuntimeDirectoryMode=0755\n"
        "RuntimeDirectoryPreserve=yes\n"
        "StateDirectory=gpuq\n"
        "StateDirectoryMode=0700\n"
        "UMask=0077\n"
        "CapabilityBoundingSet=CAP_CHOWN CAP_DAC_OVERRIDE CAP_DAC_READ_SEARCH "
        "CAP_FOWNER CAP_KILL CAP_SETGID CAP_SETUID CAP_SYS_PTRACE\n"
        "\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def render_scratch_cleanup_service() -> str:
    """Render ruqola-scratch-cleanup.service with strict write allowlist excluding datasets."""
    rw_paths = " ".join(
        [f"-{path}" for path in SCRATCH.clean_dirs]
        + [str(PATHS.ruqola_state_dir), str(PATHS.run_ruqola)]
    )
    return (
        "[Unit]\n"
        "Description=Ruqola nightly scratch cleanup\n"
        "After=multi-user.target\n"
        f"RequiresMountsFor={PATHS.scratch_mount}\n"
        "\n"
        "[Service]\n"
        "Type=oneshot\n"
        "User=root\n"
        "Group=root\n"
        f"ExecStart={PATHS.sbin_admin} scratch cleanup\n"
        "StandardOutput=journal\n"
        "StandardError=journal\n"
        "NoNewPrivileges=true\n"
        "ProtectSystem=strict\n"
        "ProtectHome=true\n"
        f"ReadWritePaths={rw_paths}\n"
        "PrivateTmp=true\n"
        "PrivateDevices=true\n"
        "ProtectKernelTunables=true\n"
        "ProtectKernelModules=true\n"
        "ProtectControlGroups=true\n"
        "RestrictRealtime=true\n"
        "RestrictSUIDSGID=true\n"
        "TimeoutStartSec=infinity\n"
        "TimeoutStopSec=300\n"
    )


def render_scratch_cleanup_timer() -> str:
    """Render ruqola-scratch-cleanup.timer without boot-time triggers or Requires= traps."""
    return (
        "[Unit]\n"
        "Description=Daily Ruqola scratch cleanup\n"
        "\n"
        "[Timer]\n"
        "OnCalendar=*-*-* 02:00:00\n"
        "Persistent=true\n"
        "RandomizedDelaySec=30m\n"
        "\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )


def render_quota_check_service() -> str:
    """Render ruqola-quota-check.service."""
    return (
        "[Unit]\n"
        "Description=Ruqola daily home quota check\n"
        "After=multi-user.target\n"
        f"RequiresMountsFor={QUOTA.mount_point}\n"
        "\n"
        "[Service]\n"
        "Type=oneshot\n"
        "User=root\n"
        "Group=root\n"
        f"ExecStart={PATHS.sbin_admin} quota check\n"
        "StandardOutput=journal\n"
        "StandardError=journal\n"
        "NoNewPrivileges=true\n"
        "ProtectSystem=strict\n"
        "ProtectHome=read-only\n"
        f"ReadWritePaths={PATHS.ruqola_state_dir} {PATHS.run_ruqola}\n"
        "PrivateTmp=true\n"
        "ProtectKernelTunables=true\n"
        "ProtectKernelModules=true\n"
        "ProtectControlGroups=true\n"
        "RestrictRealtime=true\n"
        "RestrictSUIDSGID=true\n"
    )


def render_quota_check_timer() -> str:
    """Render ruqola-quota-check.timer."""
    return (
        "[Unit]\n"
        "Description=Daily Ruqola home quota check\n"
        "\n"
        "[Timer]\n"
        "OnCalendar=*-*-* 08:00:00\n"
        "Persistent=true\n"
        "RandomizedDelaySec=15m\n"
        "\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )


def rendered_units() -> dict[str, str]:
    """Return mapping of systemd unit filename to rendered unit text."""
    return {
        "gpuqd.service": render_gpuqd_service(),
        "ruqola-scratch-cleanup.service": render_scratch_cleanup_service(),
        "ruqola-scratch-cleanup.timer": render_scratch_cleanup_timer(),
        "ruqola-quota-check.service": render_quota_check_service(),
        "ruqola-quota-check.timer": render_quota_check_timer(),
    }
