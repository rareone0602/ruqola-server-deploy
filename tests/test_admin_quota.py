from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from ruqola.admin import quota
from ruqola.admin.quota import QuotaError, check_quotas, query_quotas
from ruqola.admin.state import AdminState
from ruqola.mail import MailError
from ruqola.sysops import CommandResult, SysOpsError, file_lock

_CSV_HEADER = (
    "User,BlockStatus,FileStatus,BlockUsed,BlockSoftLimit,BlockHardLimit,"
    "BlockGrace,FileUsed,FileSoftLimit,FileHardLimit,FileGrace\n"
)


class _FakeHost:
    def __init__(
        self,
        handler: Callable[[Sequence[str]], CommandResult],
        *,
        usage_by_mount: Mapping[str, tuple[int, int, int]] | None = None,
        mounted: set[str] | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self._handler = handler
        self._usage = dict(usage_by_mount or {})
        self._mounted = mounted

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        del stdin_text, timeout, env
        cmd = list(argv)
        self.calls.append(cmd)
        return self._handler(cmd)

    def is_mount(self, path: Path) -> bool:
        if self._mounted is not None:
            return str(path) in self._mounted
        return True

    def disk_usage(self, path: Path) -> tuple[int, int, int]:
        return self._usage.get(str(path), (100, 50, 50))

    def effective_uid(self) -> int:
        return 0


class _FakeMailer:
    def __init__(
        self,
        *,
        enabled: bool = True,
        fail_addresses: set[str] | None = None,
        admin_email: str | None = "admin@example.com",
    ) -> None:
        self._enabled = enabled
        self._admin_email = admin_email
        self._fail_addresses = fail_addresses or set()
        self.sent: list[tuple[str, str, str]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def admin_email(self) -> str | None:
        return self._admin_email if self._enabled else None

    def send_address(
        self,
        to: str,
        subject: str,
        body: str,
        *,
        content_type: str = "text/plain",
    ) -> None:
        del content_type
        if to in self._fail_addresses:
            raise MailError("SMTP delivery failed: simulated")
        self.sent.append((to, subject, body))

    def send(self, user: str, subject: str, body: str) -> None:
        self.send_address(f"{user}@example.com", subject, body)


def _quota_host(csv_body: str, *, quotaon_rc: int = 1, quotaon_out: str | None = None) -> _FakeHost:
    stdout = (
        "group quota on / (/dev/sda1) is off\nuser quota on / (/dev/sda1) is on\n"
        if quotaon_out is None
        else quotaon_out
    )

    def handler(cmd: Sequence[str]) -> CommandResult:
        if cmd[0] == "quotaon":
            return CommandResult(quotaon_rc, stdout, "")
        if cmd[0] == "repquota":
            return CommandResult(0, _CSV_HEADER + csv_body, "")
        raise AssertionError(f"unexpected command {cmd}")

    return _FakeHost(handler)


def test_query_quotas_fails_fast_when_quotaon_off_or_errors() -> None:
    off_host = _FakeHost(
        lambda _cmd: CommandResult(
            0,
            "group quota on / (/dev/sda1) is on\nuser quota on / (/dev/sda1) is off\n",
            "",
        )
    )
    with pytest.raises(QuotaError, match="not active"):
        query_quotas(host=off_host)
    assert off_host.calls == [["quotaon", "-p", "/home"]]

    def raise_sysops(_cmd: Sequence[str]) -> CommandResult:
        raise SysOpsError("quotaon missing")

    with pytest.raises(QuotaError, match="quotaon missing"):
        query_quotas(host=_FakeHost(raise_sysops))


def test_query_quotas_parses_csv_and_all_grace_formats() -> None:
    csv_body = (
        "root,ok,ok,1000,0,0,,10,0,0,\n"
        "alice,grace,ok,95000000,94371840,104857600,6days,500,0,0,\n"
        "bob,grace,ok,96000000,94371840,104857600,23:30,600,0,0,\n"
        "carol,exceeded,ok,104857600,94371840,104857600,none,700,0,0,\n"
        "dave,ok,ok,50000000,94371840,104857600,,200,0,0,\n"
        "erin,grace,ok,95000000,94371840,104857600,01:02:03,100,0,0,\n"
        "frank,grace,ok,95000000,94371840,104857600,43200,100,0,0,\n"
        "graceuser,grace,ok,95000000,94371840,104857600,1000000001,100,0,0,\n"
    )
    host = _quota_host(csv_body, quotaon_rc=1)
    rows = query_quotas(host=host)

    assert host.calls == [["quotaon", "-p", "/home"], ["repquota", "-u", "-O", "csv", "/home"]]
    by_user = {row.username: row for row in rows}
    assert by_user["root"].over_soft is False
    assert by_user["root"].grace_remaining_s is None
    assert by_user["alice"].over_soft is True
    assert by_user["alice"].grace_remaining_s == 6 * 86400.0
    assert by_user["bob"].over_soft is True
    assert by_user["bob"].grace_remaining_s == 23 * 3600.0 + 30 * 60.0
    assert by_user["carol"].over_soft is True
    assert by_user["carol"].grace_remaining_s == 0.0
    assert by_user["dave"].over_soft is False
    assert by_user["erin"].grace_remaining_s == 3723.0
    assert by_user["frank"].grace_remaining_s == 43200.0
    assert by_user["graceuser"].grace_remaining_s == 0.0


def test_query_quotas_rejects_repquota_failure_or_malformed_csv() -> None:
    def fail_repquota(cmd: Sequence[str]) -> CommandResult:
        if cmd[0] == "quotaon":
            return CommandResult(0, "user quota on / (/dev/sda1) is on\n", "")
        return CommandResult(1, "", "repquota: permission denied")

    with pytest.raises(QuotaError, match="repquota failed"):
        query_quotas(host=_FakeHost(fail_repquota))

    def bad_header(cmd: Sequence[str]) -> CommandResult:
        if cmd[0] == "quotaon":
            return CommandResult(0, "user quota on / (/dev/sda1) is on\n", "")
        return CommandResult(0, "User,Used\nalice,100\n", "")

    with pytest.raises(QuotaError, match="Malformed repquota CSV"):
        query_quotas(host=_FakeHost(bad_header))

    with pytest.raises(QuotaError, match="Unrecognized BlockGrace"):
        query_quotas(host=_quota_host("alice,grace,ok,95,90,100,garbage,1,0,0,\n"))


def test_check_quotas_handles_disabled_mailer_without_crashing_or_mutating_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(quota, "email_for_user", lambda u: f"{u}@example.com")
    csv_body = (
        "alice,grace,ok,95000000,94371840,104857600,5days,500,0,0,\n"
        "bob,ok,ok,1000000,94371840,104857600,,200,0,0,\n"
    )
    with AdminState(tmp_path / "state") as state:
        summary = check_quotas(
            host=_quota_host(csv_body),
            state=state,
            mailer=_FakeMailer(enabled=False),
            now=1_750_000_000.0,
            lock_path=tmp_path / "quota.lock",
        )
        assert state.last_quota_notice("alice") is None

    assert summary.checked == 2
    assert summary.over_soft == 1
    assert summary.notified == 0
    assert summary.mail_disabled is True
    assert summary.failed == 0
    assert "Mail delivery is disabled" in caplog.text


def test_check_quotas_enforces_72h_normal_and_20h_urgent_cooldowns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(quota, "email_for_user", lambda u: f"{u}@example.com")
    monkeypatch.setattr(quota, "full_name_for_user", lambda u: u.title())

    base_ts = 1_750_000_000.0
    # Epoch grace timestamp: 5 days remaining (normal) for alice, 18h remaining (urgent) for bob.
    alice_grace_ts = int(base_ts + 5 * 86400)
    bob_grace_ts = int(base_ts + 18 * 3600)
    csv_body = (
        f"alice,grace,ok,95000000,94371840,104857600,{alice_grace_ts},500,0,0,\n"
        f"bob,grace,ok,96000000,94371840,104857600,{bob_grace_ts},600,0,0,\n"
    )
    mailer = _FakeMailer()
    lock = tmp_path / "quota.lock"

    with AdminState(tmp_path / "state") as state:
        first = check_quotas(
            host=_quota_host(csv_body), state=state, mailer=mailer, now=base_ts, lock_path=lock
        )
        assert first.notified == 2
        assert first.throttled == 0
        assert "URGENT" not in mailer.sent[0][1]
        assert "URGENT" in mailer.sent[1][1]

        # 19h later: both throttled.
        second = check_quotas(
            host=_quota_host(csv_body),
            state=state,
            mailer=mailer,
            now=base_ts + 19 * 3600,
            lock_path=lock,
        )
        assert second.notified == 0
        assert second.throttled == 2

        # 20h later: bob (urgent) notifies again; alice (normal, 4 days left) stays throttled.
        third = check_quotas(
            host=_quota_host(csv_body),
            state=state,
            mailer=mailer,
            now=base_ts + 20 * 3600,
            lock_path=lock,
        )
        assert third.notified == 1
        assert third.throttled == 1
        assert mailer.sent[-1][0] == "bob@example.com"

        # 72h later: alice notifies again, bob also >= 20h since t+20h so both notify.
        fourth = check_quotas(
            host=_quota_host(csv_body),
            state=state,
            mailer=mailer,
            now=base_ts + 72 * 3600,
            lock_path=lock,
        )
        assert fourth.notified == 2
        assert fourth.throttled == 0

        # Escalation: normal notice at t0, then urgent (<24h grace) at t0 + 30h notifies immediately.
        state.record_quota_notice("carol", base_ts, False)
        carol_csv = f"carol,grace,ok,95000000,94371840,104857600,{int(base_ts + 42 * 3600)},1,0,0,\n"
        escalated = check_quotas(
            host=_quota_host(carol_csv),
            state=state,
            mailer=mailer,
            now=base_ts + 30 * 3600,
            lock_path=lock,
        )
        assert escalated.notified == 1
        assert escalated.throttled == 0
        assert state.last_quota_notice("carol") == (base_ts + 30 * 3600, True)

    # Boundary check: exactly 24h remaining is normal (not urgent); 24h - 1s is urgent.
    boundary_csv = (
        f"exact24,grace,ok,95000000,94371840,104857600,{24 * 3600},500,0,0,\n"
        f"below24,grace,ok,95000000,94371840,104857600,{24 * 3600 - 1},500,0,0,\n"
    )
    b_mailer = _FakeMailer()
    with AdminState(tmp_path / "state_boundary") as b_state:
        check_quotas(
            host=_quota_host(boundary_csv),
            state=b_state,
            mailer=b_mailer,
            now=base_ts,
            lock_path=tmp_path / "b.lock",
        )
    by_to = {to: subj for to, subj, _ in b_mailer.sent}
    assert "URGENT" not in by_to["exact24@example.com"]
    assert "URGENT" in by_to["below24@example.com"]


def test_check_quotas_tracks_missing_email_and_send_failures_without_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    emails: dict[str, str | None] = {
        "alice": "alice@example.com",
        "noemail": None,
        "broken": "broken@example.com",
    }
    monkeypatch.setattr(quota, "email_for_user", lambda u: emails.get(u))
    monkeypatch.setattr(quota, "full_name_for_user", lambda u: u.title())

    csv_body = (
        "alice,grace,ok,95000000,94371840,104857600,5days,500,0,0,\n"
        "noemail,grace,ok,95000000,94371840,104857600,5days,500,0,0,\n"
        "broken,grace,ok,95000000,94371840,104857600,5days,500,0,0,\n"
        "okuser,ok,ok,1000000,94371840,104857600,,100,0,0,\n"
    )
    mailer = _FakeMailer(fail_addresses={"broken@example.com"})
    with AdminState(tmp_path / "state") as state:
        summary = check_quotas(
            host=_quota_host(csv_body),
            state=state,
            mailer=mailer,
            now=1_750_000_000.0,
            lock_path=tmp_path / "quota.lock",
        )
        assert state.last_quota_notice("alice") == (1_750_000_000.0, False)
        assert state.last_quota_notice("broken") is None

    assert summary.checked == 4
    assert summary.over_soft == 3
    assert summary.notified == 1
    assert summary.throttled == 0
    assert summary.skipped_no_email == 1
    assert summary.mail_disabled is False
    assert summary.failed == 1


def test_check_quotas_dry_run_sends_nothing_and_busy_lock_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(quota, "email_for_user", lambda u: f"{u}@example.com")
    csv_body = "alice,grace,ok,95000000,94371840,104857600,5days,500,0,0,\n"
    mailer = _FakeMailer()
    lock = tmp_path / "quota.lock"

    with AdminState(tmp_path / "state") as state:
        summary = check_quotas(
            host=_quota_host(csv_body),
            state=state,
            mailer=mailer,
            dry_run=True,
            now=1_750_000_000.0,
            lock_path=lock,
        )
        assert summary.notified == 1
        assert mailer.sent == []
        assert state.last_quota_notice("alice") is None

    with file_lock(lock), AdminState(tmp_path / "state") as state, pytest.raises(
        QuotaError, match="Lock busy"
    ):
        check_quotas(
            host=_quota_host(csv_body),
            state=state,
            mailer=mailer,
            now=1_750_000_000.0,
            lock_path=lock,
        )


def test_check_quotas_sends_throttled_disk_space_alerts_and_skips_unmounted_scratch(
    tmp_path: Path,
) -> None:
    gib = 1024**3
    ok_csv = "alice,ok,ok,1000,94371840,104857600,,100,0,0,\n"

    def _host_with_disk(
        usage: dict[str, tuple[int, int, int]], mounted: set[str] | None = None
    ) -> _FakeHost:
        base = _quota_host(ok_csv)
        return _FakeHost(base._handler, usage_by_mount=usage, mounted=mounted)

    t0 = 1_750_000_000.0
    mailer = _FakeMailer()
    lock = tmp_path / "disk.lock"

    with AdminState(tmp_path / "state_disk") as state:
        # / at 91% (normal warn), /scratch unmounted -> only / alerts.
        h1 = _host_with_disk({"/": (100 * gib, 91 * gib, 9 * gib)}, mounted={"/"})
        s1 = check_quotas(host=h1, state=state, mailer=mailer, now=t0, lock_path=lock)
        assert s1.disk_alerts == 1
        assert s1.failed == 0
        assert len(mailer.sent) == 1
        assert mailer.sent[0][0] == "admin@example.com"
        assert "URGENT" not in mailer.sent[0][1]
        assert "on /" in mailer.sent[0][1]

        # 2h later: / still 91% (throttled 20h); /home and /scratch mounted -> both alert.
        h2 = _host_with_disk(
            {
                "/": (100 * gib, 91 * gib, 9 * gib),
                "/home": (500 * gib, 460 * gib, 40 * gib),
                "/scratch": (1000 * gib, 960 * gib, 40 * gib),
            },
            mounted={"/", "/home", "/scratch"},
        )
        s2 = check_quotas(host=h2, state=state, mailer=mailer, now=t0 + 2 * 3600, lock_path=lock)
        assert s2.disk_alerts == 2
        assert "on /home" in mailer.sent[-2][1]
        assert "URGENT" not in mailer.sent[-2][1]
        assert "URGENT" in mailer.sent[-1][1]
        assert "/scratch" in mailer.sent[-1][1]

        # 3h later: / escalates from 91% -> 96% (normal -> urgent) -> alerts immediately!
        # /home still 92% (1h < 20h) and /scratch still 96% (1h < 6h) -> both throttled.
        h3 = _host_with_disk(
            {
                "/": (100 * gib, 96 * gib, 4 * gib),
                "/home": (500 * gib, 460 * gib, 40 * gib),
                "/scratch": (1000 * gib, 960 * gib, 40 * gib),
            },
            mounted={"/", "/home", "/scratch"},
        )
        s3 = check_quotas(host=h3, state=state, mailer=mailer, now=t0 + 3 * 3600, lock_path=lock)
        assert s3.disk_alerts == 1
        assert "URGENT" in mailer.sent[-1][1]
        assert "on /" in mailer.sent[-1][1]

        # 8h after t0 (6h after /scratch urgent): /scratch re-alerts, / throttled (5h < 6h).
        s4 = check_quotas(host=h3, state=state, mailer=mailer, now=t0 + 8 * 3600, lock_path=lock)
        assert s4.disk_alerts == 1
        assert "/scratch" in mailer.sent[-1][1]

        # Dry run reports alerts without sending email or mutating state.
        sent_before = len(mailer.sent)
        s_dry = check_quotas(
            host=h3, state=state, mailer=mailer, dry_run=True, now=t0 + 40 * 3600, lock_path=lock
        )
        assert s_dry.disk_alerts == 3
        assert len(mailer.sent) == sent_before


def test_check_quotas_disk_alerts_survive_quota_error_use_usable_pct_and_20h_cooldown(
    tmp_path: Path,
) -> None:
    gib = 1024**3
    t0 = 1_750_000_000.0
    lock = tmp_path / "disk_fail.lock"

    # Ext4 5% root reserve: 88 GiB used + 7 GiB free (100 GiB total) => 92.6% usable (>= 90%).
    broken_quota_host = _FakeHost(
        lambda _cmd: CommandResult(0, "user quota on / (/dev/sda1) is off\n", ""),
        usage_by_mount={"/": (100 * gib, 88 * gib, 7 * gib)},
        mounted={"/"},
    )
    mailer = _FakeMailer()
    with AdminState(tmp_path / "state_disk_err") as state:
        with pytest.raises(QuotaError, match="not active"):
            check_quotas(
                host=broken_quota_host, state=state, mailer=mailer, now=t0, lock_path=lock
            )
        assert len(mailer.sent) == 1
        assert mailer.sent[0][0] == "admin@example.com"
        assert "92.6%" in mailer.sent[0][1]
        assert "URGENT" not in mailer.sent[0][1]

        # Normal disk alert cooldown is 20h: 19h throttled, 20h re-alerts.
        with pytest.raises(QuotaError, match="not active"):
            check_quotas(
                host=broken_quota_host,
                state=state,
                mailer=mailer,
                now=t0 + 19 * 3600,
                lock_path=lock,
            )
        assert len(mailer.sent) == 1
        with pytest.raises(QuotaError, match="not active"):
            check_quotas(
                host=broken_quota_host,
                state=state,
                mailer=mailer,
                now=t0 + 20 * 3600,
                lock_path=lock,
            )
        assert len(mailer.sent) == 2

        # 91 GiB used + 4 GiB free (5 GiB root reserve) => 95.8% usable -> URGENT escalation.
        urgent_host = _FakeHost(
            lambda _cmd: CommandResult(0, "user quota on / (/dev/sda1) is off\n", ""),
            usage_by_mount={"/": (100 * gib, 91 * gib, 4 * gib)},
            mounted={"/"},
        )
        with pytest.raises(QuotaError, match="not active"):
            check_quotas(
                host=urgent_host,
                state=state,
                mailer=mailer,
                now=t0 + 21 * 3600,
                lock_path=lock,
            )
        assert len(mailer.sent) == 3
        assert "URGENT" in mailer.sent[-1][1]
        assert "95.8%" in mailer.sent[-1][1]
