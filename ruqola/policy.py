"""Versioned host and queue policy constants for Ruqola."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HostPaths:
    """Canonical filesystem locations managed by Ruqola."""

    opt_root: Path = Path("/opt/ruqola")
    releases_dir: Path = Path("/opt/ruqola/releases")
    current_link: Path = Path("/opt/ruqola/current")
    etc_dir: Path = Path("/etc/ruqola")
    smtp_config: Path = Path("/etc/ruqola/smtp.toml")
    enforce_users: Path = Path("/etc/ruqola/enforce-users")
    report_only: Path = Path("/etc/ruqola/report-only")
    run_gpuq: Path = Path("/run/gpuq")
    gpuq_socket: Path = Path("/run/gpuq/gpuqd.sock")
    run_ruqola: Path = Path("/run/ruqola")
    gpuq_state_dir: Path = Path("/var/lib/gpuq")
    gpuq_public_dir: Path = Path("/var/lib/gpuq-public")
    ruqola_state_dir: Path = Path("/var/lib/ruqola")
    scratch_manifest_dir: Path = Path("/var/lib/ruqola/scratch")
    backup_deploy_dir: Path = Path("/var/backups/ruqola/deploy")
    backup_deleted_users_dir: Path = Path("/var/backups/ruqola/deleted_users")
    bin_gpuq: Path = Path("/usr/local/bin/gpuq")
    sbin_admin: Path = Path("/usr/local/sbin/ruqola-admin")
    systemd_dir: Path = Path("/etc/systemd/system")
    tmpfiles_conf: Path = Path("/etc/tmpfiles.d/ruqola.conf")
    needrestart_conf: Path = Path("/etc/needrestart/conf.d/ruqola.conf")
    nvidia_persistenced_dropin: Path = Path(
        "/etc/systemd/system/nvidia-persistenced.service.d/ruqola.conf"
    )
    etc_environment: Path = Path("/etc/environment")
    profile_d_ruqola: Path = Path("/etc/profile.d/ruqola.sh")
    scratch_readme: Path = Path("/scratch/README.txt")
    scratch_mount: Path = Path("/scratch")
    home_base: Path = Path("/home")
    scratch_users_base: Path = Path("/scratch/users")


@dataclass(frozen=True)
class ScratchPolicy:
    """Retention and safety limits for nightly scratch cleanup."""

    days_to_keep: int = 180
    days_to_notify: int = 166
    min_warning_lead_hours: int = 24
    warn_gap_days: int = 7
    clean_dirs: tuple[str, ...] = (
        "/scratch/shared",
        "/scratch/temp",
        "/scratch/users",
    )
    exempt_dirs: tuple[str, ...] = ("/scratch/datasets",)
    preserve_dirs: tuple[str, ...] = (
        "/scratch/shared",
        "/scratch/temp",
        "/scratch/datasets",
        "/scratch/users",
    )
    max_delete_files: int = 50_000
    max_delete_bytes: int = 500 * 1024**3
    digest_max_files: int = 100


@dataclass(frozen=True)
class QuotaPolicy:
    """Home directory disk quota limits and notice throttling."""

    mount_point: str = "/home"
    soft_limit: str = "90G"
    hard_limit: str = "100G"
    normal_cooldown_hours: int = 72
    urgent_grace_hours: int = 24
    urgent_cooldown_hours: int = 20


@dataclass(frozen=True)
class DiskAlertPolicy:
    """Filesystem utilization alert thresholds and admin email cooldowns."""

    mounts: tuple[str, ...] = ("/", "/home", "/var", "/scratch")
    warn_percent: int = 90
    urgent_percent: int = 95
    normal_cooldown_hours: int = 20
    urgent_cooldown_hours: int = 6


@dataclass(frozen=True)
class UserPolicy:
    """Human account lifecycle constraints and defaults."""

    uid_min: int = 1000
    uid_max: int = 60000
    admin_groups: tuple[str, ...] = ("sudo", "admin")
    user_groups: tuple[str, ...] = ("users", "scratch-users")
    default_shell: str = "/bin/bash"
    home_subdirs: tuple[str, ...] = ("projects", "data", "scripts", "venvs")
    backup_reserve_bytes: int = 10 * 1024**3
    docs_url: str = "https://rareone0602.github.io/ruqola-server-deploy/"


@dataclass(frozen=True)
class EnvPolicy:
    """Managed login environment keys."""

    cuda_home: str = "/usr/local/cuda"
    cuda_bin: str = "/usr/local/cuda/bin"
    omp_num_threads: str = "8"
    cuda_device_order: str = "PCI_BUS_ID"
    pythonunbuffered: str = "1"
    default_path: str = (
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:"
        "/usr/games:/usr/local/games:/snap/bin:/usr/local/cuda/bin"
    )


@dataclass(frozen=True)
class GpuqPolicy:
    """Core gpuq daemon and scheduler operational limits."""

    max_runtime_hours: float = 48.0
    half_life_hours: float = 168.0
    fifo_promotion_hours: float = 8.0
    stop_grace_s: int = 10
    outside_grace_s: int = 60
    reattach_grace_s: int = 120
    max_share_exit_code: int = 75
    daemon_limit_nofile: int = 65536


PATHS = HostPaths()
SCRATCH = ScratchPolicy()
QUOTA = QuotaPolicy()
DISK_ALERT = DiskAlertPolicy()
USERS = UserPolicy()
ENV = EnvPolicy()
GPUQ = GpuqPolicy()

# Legacy host files and globs retired during deploy apply.
RETIRED_HOST_PATTERNS: tuple[str, ...] = (
    "/usr/local/bin/scratch-backup.sh",
    "/usr/local/bin/scratch-cleanup.sh",
    "/usr/local/bin/scratch-usage.sh",
    "/usr/local/bin/scratch-status",
    "/usr/local/bin/check_quotas.sh",
    "/usr/local/bin/add_users.sh",
    "/usr/local/bin/delete_users.sh",
    "/usr/local/bin/create_users",
    "/usr/local/bin/delete_users",
    "/usr/local/bin/*.bak-*",
    "/scratch/README.txt.bak-*",
    "/etc/profile.d/cuda.sh",
    "/etc/logrotate.d/scratch-cleanup",
    "/etc/systemd/system/scratch-cleanup.service",
    "/etc/systemd/system/scratch-cleanup.timer",
    "/usr/local/lib/ruqola-admin",
    "/usr/local/lib/gpuq-v3",
)

MANAGED_SYSTEMD_UNITS: tuple[str, ...] = (
    "gpuqd.service",
    "ruqola-scratch-cleanup.service",
    "ruqola-scratch-cleanup.timer",
    "ruqola-quota-check.service",
    "ruqola-quota-check.timer",
)

ENABLED_SYSTEMD_UNITS: tuple[str, ...] = (
    "gpuqd.service",
    "ruqola-scratch-cleanup.timer",
    "ruqola-quota-check.timer",
)
