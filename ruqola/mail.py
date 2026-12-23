"""Unified SMTP+STARTTLS mail delivery and root-only GECOS recipient resolution."""

from __future__ import annotations

import logging
import os
import pwd
import queue
import re
import smtplib
import ssl
import stat
import threading
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any, Protocol, cast

from ruqola.policy import PATHS

LOGGER = logging.getLogger(__name__)
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
SMTPFactory = Callable[[str, int, float], Any]


class MailError(RuntimeError):
    """Raised when mail configuration or SMTP delivery fails."""


@dataclass(frozen=True)
class MailConfig:
    """Parsed SMTP configuration loaded from /etc/ruqola/smtp.toml."""

    host: str
    port: int
    username: str
    password: str
    from_addr: str
    admin_email: str
    timeout_s: float = 30.0


class MailSender(Protocol):
    """Protocol shared by real SMTP delivery and test doubles."""

    @property
    def enabled(self) -> bool:
        """Whether mail delivery is configured and active."""
        ...

    @property
    def admin_email(self) -> str | None:
        """Configured administrator alert email address, if any."""
        ...

    def send_address(
        self, to: str, subject: str, body: str, *, content_type: str = "text/plain"
    ) -> None:
        """Send an email to an explicit recipient address."""
        ...

    def send(self, user: str, subject: str, body: str) -> None:
        """Send an email to a local Unix account's authoritative GECOS address."""
        ...


def parse_gecos_email(gecos: str) -> str | None:
    """Extract an email address strictly from root-owned GECOS subfield 5."""
    parts = gecos.split(",")
    if len(parts) < 5:
        return None
    cand = parts[4].strip()
    if not cand or "\r" in cand or "\n" in cand:
        return None
    return cand if _EMAIL_RE.fullmatch(cand) else None


def parse_gecos_full_name(username: str, gecos: str) -> str:
    """Return a human-readable display name from GECOS subfield 1."""
    first = gecos.split(",", 1)[0].strip()
    return username if (not first or "@" in first or "\r" in first or "\n" in first) else first


def email_for_user(username: str) -> str | None:
    """Look up a user's root-owned GECOS subfield-5 email address."""
    try:
        return parse_gecos_email(pwd.getpwnam(username).pw_gecos)
    except KeyError:
        return None


def full_name_for_user(username: str) -> str:
    """Look up a user's display name from /etc/passwd."""
    try:
        return parse_gecos_full_name(username, pwd.getpwnam(username).pw_gecos)
    except KeyError:
        return username


def _parse_recipients(raw: object, *, allow_list: bool = False) -> tuple[str, ...] | None:
    """Parse one or more comma-separated (or TOML list) recipient email addresses."""
    items: list[str] = []
    if isinstance(raw, str):
        items = raw.split(",")
    elif allow_list and isinstance(raw, list):
        for entry in cast(list[object], raw):
            if not isinstance(entry, str):
                return None
            items.append(entry)
    else:
        return None
    addrs: list[str] = []
    for item in items:
        clean = item.strip()
        if not clean or "\r" in clean or "\n" in clean or not _EMAIL_RE.fullmatch(clean):
            return None
        addrs.append(clean)
    return tuple(dict.fromkeys(addrs)) if addrs else None


def _parse_mail_toml(raw: dict[str, object], path: Path) -> MailConfig | None:
    if not raw.get("enabled", True):
        return None
    host, username, password = raw.get("host"), raw.get("username"), raw.get("password")
    if not isinstance(host, str) or not host.strip():
        raise MailError(f"Invalid mail config {str(path)!r}: missing host")
    if not isinstance(username, str) or not username.strip():
        raise MailError(f"Invalid mail config {str(path)!r}: missing username")
    if not isinstance(password, str) or not password:
        raise MailError(f"Invalid mail config {str(path)!r}: missing password")
    port = raw.get("port", 587)
    if type(port) is not int or not (1 <= port <= 65535):
        raise MailError(f"Invalid mail config {str(path)!r}: invalid port")
    from_addr = raw.get("from_addr", username)
    if not isinstance(from_addr, str) or not _EMAIL_RE.fullmatch(from_addr.strip()):
        raise MailError(f"Invalid mail config {str(path)!r}: invalid from_addr")
    admin_addrs = _parse_recipients(raw.get("admin_email", from_addr), allow_list=True)
    if not admin_addrs:
        raise MailError(f"Invalid mail config {str(path)!r}: invalid admin_email")
    timeout_s = raw.get("timeout_s", 30.0)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        raise MailError(f"Invalid mail config {str(path)!r}: invalid timeout_s")
    return MailConfig(
        host.strip(), port, username.strip(), password,
        from_addr.strip(), ", ".join(admin_addrs), float(timeout_s),
    )


def load_mail_config(
    path: Path = PATHS.smtp_config,
    *,
    check_permissions: bool = True,
    expected_uid: int | None = 0,
) -> MailConfig | None:
    """Load SMTP settings from a root-only 0600 TOML file, returning None when absent/disabled."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MailError(f"Cannot read mail config {str(path)!r}: {type(exc).__name__}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MailError(f"Refused non-regular mail config {str(path)!r}")
        if check_permissions:
            if expected_uid is not None and st.st_uid != expected_uid:
                raise MailError(
                    f"Refused insecure mail config {str(path)!r}: "
                    f"owner uid {st.st_uid} must be {expected_uid}"
                )
            if (mode := stat.S_IMODE(st.st_mode)) != 0o600:
                raise MailError(
                    f"Refused insecure mail config {str(path)!r}: mode {mode:04o} must be 0600"
                )
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            raw = tomllib.loads(fh.read())
    except MailError:
        raise
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise MailError(f"Invalid mail config {str(path)!r}: {type(exc).__name__}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
    return _parse_mail_toml(raw, path)


def _default_smtp(host: str, port: int, timeout: float) -> Any:
    return smtplib.SMTP(host, port, timeout=timeout)


def _deliver_smtp(
    cfg: MailConfig, to: str, subject: str, body: str,
    *, content_type: str = "text/plain", smtp_factory: SMTPFactory | None = None,
) -> None:
    recipients = _parse_recipients(to)
    if not recipients:
        raise MailError(f"Refused recipient {to!r}: invalid email address")
    if "\r" in subject or "\n" in subject:
        raise MailError("Refused header 'Subject': contains newline")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = cfg.from_addr, ", ".join(recipients), subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain=cfg.from_addr.partition("@")[2] or None)
    subtype = "html" if "html" in content_type.lower() else "plain"
    msg.set_content(body, subtype=subtype, charset="utf-8")
    factory: SMTPFactory = smtp_factory or _default_smtp
    try:
        with factory(cfg.host, cfg.port, cfg.timeout_s) as client:
            client.starttls(context=ssl.create_default_context())
            client.login(cfg.username, cfg.password)
            refused = client.send_message(msg)
    except (smtplib.SMTPException, ssl.SSLError, OSError) as exc:
        raise MailError(f"SMTP delivery failed: {type(exc).__name__}") from None
    if refused:
        raise MailError(f"SMTP delivery refused for {len(refused)} recipient(s)")


class Mailer:
    """Synchronous SMTP mailer used by scheduled maintenance and admin commands."""

    def __init__(
        self, config: MailConfig | None, *, dry_run: bool = False,
        smtp_factory: SMTPFactory | None = None,
    ) -> None:
        self._config = config
        self._dry_run = dry_run
        self._smtp_factory = smtp_factory

    @classmethod
    def from_path(
        cls, path: Path = PATHS.smtp_config, *, dry_run: bool = False,
        check_permissions: bool = True, expected_uid: int | None = 0,
    ) -> Mailer:
        """Build a Mailer from a TOML path; missing config yields a disabled mailer."""
        cfg = load_mail_config(
            path, check_permissions=check_permissions, expected_uid=expected_uid
        )
        return cls(cfg, dry_run=dry_run)

    @property
    def enabled(self) -> bool:
        """Return True when SMTP configuration is loaded."""
        return self._config is not None

    @property
    def admin_email(self) -> str | None:
        """Return configured admin email address when enabled."""
        return self._config.admin_email if self._config is not None else None

    def send_address(
        self, to: str, subject: str, body: str, *, content_type: str = "text/plain"
    ) -> None:
        """Deliver one email synchronously, or log intent during dry runs."""
        if self._dry_run:
            LOGGER.info("Dry run: would email %s: %s", to, subject)
            return
        if self._config is None:
            raise MailError("Mail delivery is disabled: /etc/ruqola/smtp.toml is not configured")
        _deliver_smtp(
            self._config, to, subject, body,
            content_type=content_type, smtp_factory=self._smtp_factory,
        )

    def send(self, user: str, subject: str, body: str) -> None:
        """Deliver one email to a local account's GECOS subfield-5 address."""
        if not (address := email_for_user(user)):
            raise MailError(f"No authoritative GECOS email address for user {user!r}")
        self.send_address(address, subject, body)


class AsyncMailer:
    """Bounded background SMTP sender with live config reload for non-blocking gpuqd notices."""

    def __init__(
        self, path: Path = PATHS.smtp_config, *, check_permissions: bool = True,
        expected_uid: int | None = 0, smtp_factory: SMTPFactory | None = None,
    ) -> None:
        self._path = path
        self._check_permissions = check_permissions
        self._expected_uid = expected_uid
        self._smtp_factory = smtp_factory
        self._lock = threading.Lock()
        self._stat_key: tuple[int, int, int, int, int, int] | None = None
        self._config: MailConfig | None = None
        self._worker_started = False
        self._pending: queue.Queue[tuple[MailConfig, str, str, str]] = queue.Queue(maxsize=64)
        self._refresh()

    def _refresh(self) -> MailConfig | None:
        with self._lock:
            try:
                st = os.lstat(self._path)
            except OSError:
                self._stat_key = self._config = None
                return None
            key = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, st.st_mode, st.st_uid)
            if key != self._stat_key:
                self._stat_key = key
                try:
                    self._config = load_mail_config(
                        self._path,
                        check_permissions=self._check_permissions,
                        expected_uid=self._expected_uid,
                    )
                except MailError as exc:
                    LOGGER.warning("%s; mail disabled", exc)
                    self._config = None
            if self._config is not None and not self._worker_started:
                threading.Thread(target=self._worker, daemon=True, name="ruqola-mailer").start()
                self._worker_started = True
            return self._config

    @property
    def enabled(self) -> bool:
        """Return True when valid SMTP configuration is currently installed."""
        return self._refresh() is not None

    @property
    def admin_email(self) -> str | None:
        """Return configured admin email address when enabled."""
        cfg = self._refresh()
        return cfg.admin_email if cfg is not None else None

    def send_address(
        self, to: str, subject: str, body: str, *, content_type: str = "text/plain"
    ) -> None:
        """Enqueue an email for background delivery, dropping if queue is full."""
        del content_type
        if (cfg := self._refresh()) is None:
            return
        try:
            self._pending.put_nowait((cfg, to, subject, body))
        except queue.Full:
            LOGGER.warning("Mail queue full; dropped notice to %s", to)

    def send_admin(self, subject: str, body: str) -> None:
        """Enqueue an operational alert to admin_email, or no-op when mail is disabled."""
        if (cfg := self._refresh()) is None:
            return
        self.send_address(cfg.admin_email, subject, body)

    def send(self, user: str, subject: str, body: str) -> None:
        """Enqueue an email for a local account's GECOS subfield-5 address."""
        if self._refresh() is None:
            return
        if not (address := email_for_user(user)):
            LOGGER.warning("No authoritative GECOS email for %s; skipping mail", user)
            return
        self.send_address(address, subject, body)

    def _worker(self) -> None:
        while True:
            cfg, to, subject, body = self._pending.get()
            try:
                _deliver_smtp(cfg, to, subject, body, smtp_factory=self._smtp_factory)
            except MailError as exc:
                LOGGER.warning("%s", exc)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Unexpected mail worker error: %s", type(exc).__name__)
