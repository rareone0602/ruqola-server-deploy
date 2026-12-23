from __future__ import annotations

import logging
import os
import smtplib
import time
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import pytest

from ruqola.mail import (
    AsyncMailer,
    MailConfig,
    Mailer,
    MailError,
    load_mail_config,
    parse_gecos_email,
    parse_gecos_full_name,
)


def test_parse_gecos_email_uses_only_subfield_five() -> None:
    assert parse_gecos_email("Alice Smith,,,,alice@example.com") == "alice@example.com"
    # User-editable subfields 1-4 must never be trusted for email routing.
    assert parse_gecos_email("spoof@evil.com,room,work,home") is None
    assert parse_gecos_email("Alice,spoof@evil.com,work,home,") is None
    assert parse_gecos_email("Alice,,,,bad\nBcc:evil@x.com") is None
    assert parse_gecos_email("Alice,,,,not-an-email") is None


def test_parse_gecos_full_name_avoids_email_greeting() -> None:
    assert parse_gecos_full_name("alice", "Alice Smith,,,,alice@example.com") == "Alice Smith"
    assert parse_gecos_full_name("alice", "alice@example.com,,,,alice@example.com") == "alice"
    assert parse_gecos_full_name("alice", "") == "alice"


def test_load_mail_config_missing_and_permission_enforcement(tmp_path: Path) -> None:
    missing = tmp_path / "smtp.toml"
    assert load_mail_config(missing) is None

    cfg_path = tmp_path / "smtp.toml"
    cfg_path.write_text(
        'host = "smtp.example.com"\n'
        'port = 587\n'
        'username = "bot@example.com"\n'
        'password = "super-secret-value"\n',
        encoding="utf-8",
    )
    cfg_path.chmod(0o644)
    with pytest.raises(MailError, match="insecure mail config"):
        load_mail_config(cfg_path, check_permissions=True, expected_uid=os.getuid())

    cfg_path.chmod(0o600)
    # Non-root ownership must be rejected under default root-only check.
    if os.getuid() != 0:
        with pytest.raises(MailError, match="owner uid"):
            load_mail_config(cfg_path, check_permissions=True)

    symlink_cfg = tmp_path / "smtp-link.toml"
    symlink_cfg.symlink_to(cfg_path)
    with pytest.raises(MailError, match="Cannot read mail config"):
        load_mail_config(symlink_cfg, check_permissions=True, expected_uid=os.getuid())

    cfg = load_mail_config(cfg_path, check_permissions=True, expected_uid=os.getuid())
    assert cfg is not None
    assert cfg.host == "smtp.example.com"
    assert cfg.port == 587
    assert cfg.from_addr == "bot@example.com"
    assert cfg.admin_email == "bot@example.com"


class _FakeSMTP:
    def __init__(
        self,
        *,
        fail_login: bool = False,
        refused: dict[str, tuple[int, bytes]] | None = None,
    ) -> None:
        self.fail_login = fail_login
        self._refused = refused or {}
        self.starttls_called = False
        self.logged_in: tuple[str, str] | None = None
        self.sent: list[EmailMessage] = []

    def __enter__(self) -> _FakeSMTP:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def starttls(self, context: Any = None) -> None:
        assert context is not None
        self.starttls_called = True

    def login(self, user: str, password: str) -> None:
        if self.fail_login:
            raise smtplib.SMTPAuthenticationError(535, b"bad password secret-token-123")
        self.logged_in = (user, password)

    def send_message(self, msg: EmailMessage) -> dict[str, tuple[int, bytes]]:
        self.sent.append(msg)
        return dict(self._refused)


def test_mailer_sends_starttls_and_never_leaks_password_on_error() -> None:
    cfg = MailConfig(
        host="smtp.example.com",
        port=587,
        username="bot@example.com",
        password="secret-token-123",
        from_addr="bot@example.com",
        admin_email="admin@example.com",
    )
    fake = _FakeSMTP()
    mailer = Mailer(cfg, smtp_factory=lambda _h, _p, _t: fake)
    mailer.send_address("alice@example.com", "Hello", "Body text")
    assert fake.starttls_called
    assert fake.logged_in == ("bot@example.com", "secret-token-123")
    assert len(fake.sent) == 1
    assert fake.sent[0]["To"] == "alice@example.com"
    assert fake.sent[0]["Date"] is not None
    assert parsedate_to_datetime(fake.sent[0]["Date"]).tzinfo is not None
    msg_id = fake.sent[0]["Message-ID"]
    assert msg_id is not None and msg_id.startswith("<") and msg_id.endswith("@example.com>")

    failing = _FakeSMTP(fail_login=True)
    bad_mailer = Mailer(cfg, smtp_factory=lambda _h, _p, _t: failing)
    with pytest.raises(MailError) as exc_info:
        bad_mailer.send_address("alice@example.com", "Hello", "Body")
    assert "SMTPAuthenticationError" in str(exc_info.value)
    assert "secret-token-123" not in str(exc_info.value)


def test_mailer_rejects_header_injection() -> None:
    cfg = MailConfig(
        host="smtp.example.com",
        port=587,
        username="bot@example.com",
        password="pw",
        from_addr="bot@example.com",
        admin_email="admin@example.com",
    )
    mailer = Mailer(cfg, smtp_factory=lambda _h, _p, _t: _FakeSMTP())
    with pytest.raises(MailError, match="newline"):
        mailer.send_address("alice@example.com", "ok\r\nBcc: evil@x.com", "body")


def test_async_mailer_activates_when_config_installed_after_startup(tmp_path: Path) -> None:
    cfg_path = tmp_path / "smtp.toml"
    fake = _FakeSMTP()
    async_mailer = AsyncMailer(
        cfg_path,
        check_permissions=True,
        expected_uid=os.getuid(),
        smtp_factory=lambda _h, _p, _t: fake,
    )
    assert async_mailer.enabled is False
    assert async_mailer.admin_email is None
    async_mailer.send_admin("No-op", "disabled")

    cfg_path.write_text(
        'host = "smtp.example.com"\n'
        "port = 587\n"
        'username = "bot@example.com"\n'
        'password = "secret"\n'
        'admin_email = "ops@example.com"\n',
        encoding="utf-8",
    )
    cfg_path.chmod(0o600)
    assert async_mailer.enabled is True
    assert async_mailer.admin_email == "ops@example.com"
    async_mailer.send_address("alice@example.com", "Day-0 Ready", "hello")
    async_mailer.send_admin("Admin Alert", "body")
    deadline = time.monotonic() + 2.0
    while len(fake.sent) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(fake.sent) == 2
    assert fake.sent[0]["To"] == "alice@example.com"
    assert fake.sent[1]["To"] == "ops@example.com"
    assert fake.sent[1]["Subject"] == "Admin Alert"

    # Mode 0700 and special-bit mode 01600 must both be rejected (exact 0600 required).
    for bad_mode in (0o700, 0o1600):
        os.chmod(cfg_path, bad_mode)
        with pytest.raises(MailError, match="0600"):
            load_mail_config(cfg_path, check_permissions=True, expected_uid=os.getuid())


def test_admin_email_supports_comma_separated_and_list_recipients(tmp_path: Path) -> None:
    cfg_path = tmp_path / "smtp.toml"
    cfg_path.write_text(
        'host = "smtp.example.com"\n'
        "port = 587\n"
        'username = "bot@example.com"\n'
        'password = "secret"\n'
        'admin_email = "admin1@example.com,admin2@example.com, admin1@example.com"\n',
        encoding="utf-8",
    )
    cfg_path.chmod(0o600)
    cfg = load_mail_config(cfg_path, check_permissions=True, expected_uid=os.getuid())
    assert cfg is not None
    assert cfg.admin_email == "admin1@example.com, admin2@example.com"

    fake = _FakeSMTP()
    mailer = Mailer(cfg, smtp_factory=lambda _h, _p, _t: fake)
    mailer.send_address(cfg.admin_email, "Alert", "Body")
    assert len(fake.sent) == 1
    assert fake.sent[0]["To"] == "admin1@example.com, admin2@example.com"

    # TOML array form is also accepted and normalized identically.
    cfg_path.write_text(
        'host = "smtp.example.com"\n'
        "port = 587\n"
        'username = "bot@example.com"\n'
        'password = "secret"\n'
        'admin_email = ["admin1@example.com", "admin2@example.com"]\n',
        encoding="utf-8",
    )
    cfg_list = load_mail_config(cfg_path, check_permissions=True, expected_uid=os.getuid())
    assert cfg_list is not None
    assert cfg_list.admin_email == "admin1@example.com, admin2@example.com"

    # Invalid entries, trailing commas, and empty lists must be rejected.
    for bad_line in (
        'admin_email = "admin1@example.com,"',
        'admin_email = "admin1@example.com, not-an-email"',
        "admin_email = []",
    ):
        cfg_path.write_text(
            'host = "smtp.example.com"\n'
            "port = 587\n"
            'username = "bot@example.com"\n'
            'password = "secret"\n'
            f"{bad_line}\n",
            encoding="utf-8",
        )
        with pytest.raises(MailError, match="invalid admin_email"):
            load_mail_config(cfg_path, check_permissions=True, expected_uid=os.getuid())

    # Partial SMTP refusal surfaces as MailError.
    refusing_fake = _FakeSMTP(refused={"admin2@example.com": (550, b"user unknown")})
    refusing_mailer = Mailer(cfg, smtp_factory=lambda _h, _p, _t: refusing_fake)
    with pytest.raises(MailError, match="refused for 1 recipient"):
        refusing_mailer.send_address(cfg.admin_email, "Alert", "Body")


def test_async_mailer_worker_survives_unexpected_exception(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg_path = tmp_path / "smtp.toml"
    cfg_path.write_text(
        'host = "smtp.example.com"\n'
        "port = 587\n"
        'username = "bot@example.com"\n'
        'password = "secret"\n',
        encoding="utf-8",
    )
    cfg_path.chmod(0o600)
    fake = _FakeSMTP()
    calls = 0

    def flaky_factory(_h: str, _p: int, _t: float) -> _FakeSMTP:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("secret-token-should-not-log")
        return fake

    async_mailer = AsyncMailer(
        cfg_path,
        check_permissions=True,
        expected_uid=os.getuid(),
        smtp_factory=flaky_factory,
    )
    with caplog.at_level(logging.WARNING, logger="ruqola.mail"):
        async_mailer.send_address("alice@example.com", "First", "boom")
        async_mailer.send_address("alice@example.com", "Second", "ok")
        deadline = time.monotonic() + 2.0
        while len(fake.sent) < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
    assert len(fake.sent) == 1
    assert fake.sent[0]["Subject"] == "Second"
    assert "RuntimeError" in caplog.text
    assert "secret-token-should-not-log" not in caplog.text
