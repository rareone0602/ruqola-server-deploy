"""Home filesystem disk quota queries and cooldown-throttled user notifications."""

from __future__ import annotations

import csv
import logging
import re
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from ruqola.admin.state import AdminState
from ruqola.mail import Mailer, MailError, MailSender, email_for_user, full_name_for_user
from ruqola.policy import DISK_ALERT, PATHS, QUOTA
from ruqola.sysops import HostOps, RealHostOps, SysOpsError, file_lock

LOGGER = logging.getLogger(__name__)
_REQUIRED_COLUMNS = frozenset(
    {"User", "BlockStatus", "BlockUsed", "BlockSoftLimit", "BlockHardLimit", "BlockGrace"}
)
_EPOCH_THRESHOLD_S = 1_000_000_000.0
_NUMBER_RE = re.compile(r"\A\d+(?:\.\d+)?\Z")
_CLOCK_RE = re.compile(r"\A(\d+):(\d{1,2})(?::(\d{1,2}))?\Z")
_UNIT_RE = re.compile(r"\A(\d+)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\Z")
_UNIT_MULT = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}


class QuotaError(RuntimeError):
    """Raised when disk quotas are disabled or quota reporting fails."""


@dataclass(frozen=True)
class QuotaRow:
    """Parsed per-user block quota usage row from repquota."""

    username: str
    used_kb: int
    soft_kb: int
    hard_kb: int
    grace_remaining_s: float | None
    over_soft: bool


@dataclass(frozen=True)
class QuotaCheckSummary:
    """Aggregate counts from a quota and disk-space inspection pass."""

    checked: int
    over_soft: int
    notified: int
    throttled: int
    skipped_no_email: int
    mail_disabled: bool
    failed: int
    disk_alerts: int = 0


def query_quotas(
    *, host: HostOps | None = None, mount_point: str = QUOTA.mount_point
) -> list[QuotaRow]:
    """Verify user disk quotas are enabled and parse current repquota CSV usage."""
    return _query_quotas_at(host or RealHostOps(), mount_point=mount_point, now=time.time())


def check_quotas(
    *,
    host: HostOps | None = None,
    state: AdminState | None = None,
    mailer: MailSender | None = None,
    dry_run: bool = False,
    now: float | None = None,
    lock_path: Path | None = None,
) -> QuotaCheckSummary:
    """Inspect user disk quotas and send cooldown-throttled warnings to over-quota users."""
    active_host = host or RealHostOps()
    current_ts = time.time() if now is None else now
    effective_lock = lock_path or (
        state.state_dir / "quota-check.lock"
        if state is not None and state.state_dir != PATHS.ruqola_state_dir
        else PATHS.run_ruqola / "quota-check.lock"
    )
    try:
        with file_lock(effective_lock), ExitStack() as stack:
            active_mailer: MailSender = mailer or Mailer.from_path(dry_run=dry_run)
            disk_alerts = disk_failed = 0
            active_state: AdminState | None = None
            if active_mailer.enabled:
                active_state = state or stack.enter_context(AdminState(read_only=dry_run))
                disk_alerts, disk_failed = _check_disk_usage(
                    active_host, active_state, active_mailer, dry_run, current_ts
                )
            rows = _query_quotas_at(active_host, mount_point=QUOTA.mount_point, now=current_ts)
            over_rows = [row for row in rows if row.over_soft]
            if not active_mailer.enabled:
                LOGGER.warning(
                    "Mail delivery is disabled; skipping quota notices for %d over-soft user(s)",
                    len(over_rows),
                )
                return QuotaCheckSummary(len(rows), len(over_rows), 0, 0, 0, True, 0, 0)
            assert active_state is not None
            summary = _process_over_soft_rows(
                len(rows), over_rows, active_state, active_mailer, dry_run, current_ts
            )
            return QuotaCheckSummary(
                summary.checked,
                summary.over_soft,
                summary.notified,
                summary.throttled,
                summary.skipped_no_email,
                summary.mail_disabled,
                summary.failed + disk_failed,
                disk_alerts,
            )
    except SysOpsError as exc:
        raise QuotaError(str(exc)) from exc


def _query_quotas_at(host: HostOps, *, mount_point: str, now: float) -> list[QuotaRow]:
    try:
        qres = host.run(["quotaon", "-p", mount_point])
    except SysOpsError as exc:
        raise QuotaError(f"Failed to check quota status on {mount_point!r}: {exc}") from exc
    lines = [line.strip().lower() for line in qres.stdout.splitlines() if line.strip()]
    target = [x for x in lines if x.startswith("user quota")] or [
        x for x in lines if not x.startswith(("group quota", "project quota"))
    ]
    if not any("is on" in line for line in target):
        detail = qres.stderr.strip() or qres.stdout.strip() or f"exit {qres.returncode}"
        raise QuotaError(f"User disk quotas are not active on {mount_point!r}: {detail}")
    try:
        res = host.run(["repquota", "-u", "-O", "csv", mount_point])
    except SysOpsError as exc:
        raise QuotaError(f"Failed to execute repquota on {mount_point!r}: {exc}") from exc
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
        raise QuotaError(f"repquota failed on {mount_point!r}: {detail}")
    return _parse_repquota_csv(res.stdout, now=now)


def _parse_int(raw: str | None, field: str, username: str) -> int:
    try:
        return int((raw or "").strip())
    except ValueError as exc:
        raise QuotaError(f"Invalid {field} {raw!r} for user {username!r}") from exc


def _parse_grace(
    raw: str, *, over_soft: bool, status: str, now: float, username: str
) -> float | None:
    text = raw.strip().lower()
    if text in {"", "-", "0"}:
        return 0.0 if status == "exceeded" else None
    if text in {"none", "expired"}:
        return 0.0 if over_soft else None
    if _NUMBER_RE.fullmatch(text):
        val = float(text)
        return max(0.0, val - now) if val >= _EPOCH_THRESHOLD_S else val
    if m := _CLOCK_RE.fullmatch(text):
        return float(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3) or 0))
    if m := _UNIT_RE.fullmatch(text):
        return float(int(m.group(1))) * _UNIT_MULT[m.group(2)[0]]
    raise QuotaError(f"Unrecognized BlockGrace value {raw!r} for user {username!r}")


def _parse_repquota_csv(csv_text: str, *, now: float) -> list[QuotaRow]:
    lines = [line for line in csv_text.splitlines() if line.strip()]
    if not lines:
        raise QuotaError("repquota returned empty CSV output")
    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise QuotaError("repquota CSV output is missing header row")
    fieldnames = [name.strip() for name in reader.fieldnames]
    if missing := _REQUIRED_COLUMNS.difference(fieldnames):
        raise QuotaError(f"Malformed repquota CSV header: missing {sorted(missing)!r}")
    reader.fieldnames = fieldnames
    rows: list[QuotaRow] = []
    for row in reader:
        username = (row.get("User") or "").strip()
        if not username:
            continue
        status = (row.get("BlockStatus") or "").strip().lower()
        used = _parse_int(row.get("BlockUsed"), "BlockUsed", username)
        soft = _parse_int(row.get("BlockSoftLimit"), "BlockSoftLimit", username)
        hard = _parse_int(row.get("BlockHardLimit"), "BlockHardLimit", username)
        over = status in {"grace", "exceeded", "over"} or status.startswith("+") or (
            soft > 0 and used > soft
        )
        grace = _parse_grace(
            row.get("BlockGrace") or "", over_soft=over, status=status, now=now, username=username
        )
        rows.append(QuotaRow(username, used, soft, hard, grace, over))
    return rows


def _process_over_soft_rows(
    total_checked: int,
    over_rows: list[QuotaRow],
    state: AdminState,
    mailer: MailSender,
    dry_run: bool,
    current_ts: float,
) -> QuotaCheckSummary:
    notified = throttled = skipped_no_email = failed = 0
    for row in over_rows:
        email = email_for_user(row.username)
        if email is None:
            LOGGER.warning("No GECOS email for %r; skipping quota notice", row.username)
            skipped_no_email += 1
            continue
        urgent = (
            row.grace_remaining_s is not None
            and row.grace_remaining_s < QUOTA.urgent_grace_hours * 3600
        )
        prev = state.last_quota_notice(row.username)
        cooldown_h = QUOTA.urgent_cooldown_hours if urgent else QUOTA.normal_cooldown_hours
        if prev is not None and (current_ts - prev[0]) < cooldown_h * 3600:
            throttled += 1
            continue
        if dry_run:
            notified += 1
            continue
        subject, body = _build_quota_notice(row, urgent=urgent)
        try:
            mailer.send_address(email, subject, body)
        except MailError as exc:
            LOGGER.warning("Quota warning to %s <%s> failed: %s", row.username, email, exc)
            failed += 1
            continue
        state.record_quota_notice(row.username, current_ts, urgent)
        notified += 1
    return QuotaCheckSummary(
        total_checked, len(over_rows), notified, throttled, skipped_no_email, False, failed
    )


def _format_grace(grace_s: float | None) -> str:
    if grace_s is None:
        return "unknown"
    if grace_s <= 0:
        return "expired"
    return f"{grace_s / 86400:.1f} day(s)" if grace_s >= 86400 else f"{grace_s / 3600:.1f} hour(s)"


def _check_disk_usage(
    host: HostOps,
    state: AdminState,
    mailer: MailSender,
    dry_run: bool,
    current_ts: float,
) -> tuple[int, int]:
    sent = failed = 0
    for mount_str in DISK_ALERT.mounts:
        mount = Path(mount_str)
        if mount_str != "/" and not host.is_mount(mount):
            continue
        try:
            total, used, free = host.disk_usage(mount)
        except OSError as exc:
            LOGGER.warning("Disk usage check failed for %s: %s", mount_str, exc)
            failed += 1
            continue
        denom = used + free
        if denom <= 0:
            continue
        pct = (used / denom) * 100.0
        if pct < DISK_ALERT.warn_percent:
            continue
        urgent = pct >= DISK_ALERT.urgent_percent
        prev = state.last_disk_alert(mount_str)
        cooldown_h = (
            DISK_ALERT.urgent_cooldown_hours if urgent else DISK_ALERT.normal_cooldown_hours
        )
        if (
            prev is not None
            and not (urgent and not prev[1])
            and (current_ts - prev[0]) < cooldown_h * 3600
        ):
            continue
        if dry_run:
            sent += 1
            continue
        recipient = mailer.admin_email
        if not recipient:
            continue
        subject, body = _build_disk_alert(mount_str, total, used, free, pct, urgent=urgent)
        try:
            mailer.send_address(recipient, subject, body)
        except MailError as exc:
            LOGGER.warning("Disk alert for %s failed: %s", mount_str, exc)
            failed += 1
            continue
        state.record_disk_alert(mount_str, current_ts, urgent)
        sent += 1
    return (sent, failed)


def _build_disk_alert(
    mount: str, total: int, used: int, free: int, pct: float, *, urgent: bool
) -> tuple[str, str]:
    gib = 1024**3
    prefix = "URGENT: " if urgent else ""
    subject = f"[ruqola] {prefix}disk usage {pct:.1f}% on {mount}"
    body = (
        f"Filesystem {mount} is at {pct:.1f}% capacity.\n\n"
        f"Used:  {used / gib:.1f} GiB\n"
        f"Free:  {free / gib:.1f} GiB\n"
        f"Total: {total / gib:.1f} GiB\n"
        f"Threshold: {DISK_ALERT.urgent_percent if urgent else DISK_ALERT.warn_percent}%\n\n"
        f"Inspect with: df -h {mount}\n"
    )
    return (subject, body)


def _build_quota_notice(row: QuotaRow, *, urgent: bool) -> tuple[str, str]:
    gib = 1024 * 1024
    subject = "URGENT: Disk Quota Grace Expiring" if urgent else "Disk Quota Warning"
    body = (
        f"Hello {full_name_for_user(row.username)},\n\n"
        "Your home directory is over its allocated disk quota.\n\n"
        f"Current usage:   {row.used_kb / gib:.2f} GiB ({row.used_kb} KiB)\n"
        f"Soft limit:      {row.soft_kb / gib:.2f} GiB ({row.soft_kb} KiB)\n"
        f"Hard limit:      {row.hard_kb / gib:.2f} GiB ({row.hard_kb} KiB)\n"
        f"Grace remaining: {_format_grace(row.grace_remaining_s)}\n\n"
        "Please remove unnecessary files to return under your soft limit.\n\n"
        "System Administrator"
    )
    return (subject, body)
