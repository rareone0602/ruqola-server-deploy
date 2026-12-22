from __future__ import annotations

import os
import stat
from collections.abc import Mapping, Sequence
from email.message import EmailMessage
from pathlib import Path

import pytest

from ruqola.admin import scratch
from ruqola.admin.scratch import ScratchCleanupError, run_cleanup, write_scratch_readme
from ruqola.admin.state import AdminState
from ruqola.mail import MailError
from ruqola.policy import SCRATCH
from ruqola.sysops import CommandResult, file_lock

_DAY_S = 86400
_NOW = 1_800_000_000.0


class _FakeHost:
    def __init__(self, *, mounted: bool = True) -> None:
        self.mounted = mounted

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float | None = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        del argv, stdin_text, timeout, env
        return CommandResult(0, "", "")

    def is_mount(self, path: Path) -> bool:
        del path
        return self.mounted

    def disk_usage(self, path: Path) -> tuple[int, int, int]:
        del path
        return (10**12, 10**11, 9 * 10**11)

    def effective_uid(self) -> int:
        return 0


class _FakeMailer:
    def __init__(
        self,
        *,
        enabled: bool = True,
        fail_to: set[str] | None = None,
        admin_email: str | None = "admin@example.com",
    ) -> None:
        self._enabled = enabled
        self._admin_email = admin_email
        self.fail_to = fail_to or set()
        self.sent: list[tuple[str, str, str]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def admin_email(self) -> str | None:
        return self._admin_email if self._enabled else None

    def send_address(
        self, to: str, subject: str, body: str, *, content_type: str = "text/plain"
    ) -> None:
        del content_type
        if to in self.fail_to:
            raise MailError("simulated smtp failure")
        self.sent.append((to, subject, body))

    def send(self, user: str, subject: str, body: str) -> None:
        self.send_address(f"{user}@example.com", subject, body)


def _age_file(path: Path, days_ago: float, *, atime_days: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(b"data" * 10)
    t_m = _NOW - days_ago * _DAY_S
    t_a = _NOW - (days_ago if atime_days is None else atime_days) * _DAY_S
    os.utime(path, (t_a, t_m))


def _patch_ctime(monkeypatch: pytest.MonkeyPatch, ctime_by_ino: dict[int, float]) -> None:
    real_lstat = os.lstat

    class _WrappedStat:
        def __init__(self, inner: os.stat_result, ctime: float) -> None:
            self._inner = inner
            self.st_ctime = ctime
            self.st_ctime_ns = int(ctime * 1_000_000_000)

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    def _fake_lstat(path: object, *, dir_fd: int | None = None) -> object:
        st = real_lstat(path, dir_fd=dir_fd)  # type: ignore[arg-type]
        if st.st_ino in ctime_by_ino:
            return _WrappedStat(st, ctime_by_ino[st.st_ino])
        return st

    monkeypatch.setattr(scratch.os, "lstat", _fake_lstat)


def _setup_scratch(tmp_path: Path) -> tuple[Path, list[Path], Path, Path, Path]:
    mount = tmp_path / "scratch"
    dirs = [mount / "shared", mount / "temp", mount / "users"]
    for d in (*dirs, mount / "datasets"):
        d.mkdir(parents=True)
    return (mount, dirs, tmp_path / "manifests", tmp_path / "state", tmp_path / "cleanup.lock")


def test_dual_atime_ctime_first_run_grace_gap_and_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount, dirs, mdir, sdir, lock = _setup_scratch(tmp_path)
    old_file = mount / "users" / "alice" / "expired.bin"
    old_file_2 = mount / "users" / "alice" / "expired2.bin"
    warn_file = mount / "users" / "alice" / "warn.bin"
    recent_read = mount / "users" / "alice" / "read.bin"
    recent_ctime = mount / "users" / "alice" / "changed.bin"
    for p in (old_file, old_file_2, warn_file, recent_read, recent_ctime):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 100)

    _age_file(old_file, 185)
    _age_file(old_file_2, 185)
    _age_file(warn_file, 170)
    _age_file(recent_read, 185, atime_days=5)
    _age_file(recent_ctime, 185)
    _patch_ctime(
        monkeypatch,
        {
            old_file.stat().st_ino: _NOW - 185 * _DAY_S,
            old_file_2.stat().st_ino: _NOW - 185 * _DAY_S,
            warn_file.stat().st_ino: _NOW - 170 * _DAY_S,
            recent_read.stat().st_ino: _NOW - 185 * _DAY_S,
            recent_ctime.stat().st_ino: _NOW - 10 * _DAY_S,
        },
    )

    mailer = _FakeMailer()
    # Pass 1 (first run ever -> last_warn_ok_ts is None): warn-only including >180d files.
    s1 = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=mailer,
        now=_NOW,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert s1.degraded_warn_only is True
    assert s1.warned_files == 3
    assert s1.deleted_files == 0
    assert old_file.is_file()
    with AdminState(sdir, read_only=True) as st_ro:
        assert st_ro.last_scratch_warn_ok() == _NOW

    # Pass 1b (same day, 19h < 20h minimum lead): stays warn-only and keeps expired files.
    s1b = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=mailer,
        now=_NOW + 19 * 3600,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert s1b.degraded_warn_only is True
    assert s1b.deleted_files == 0
    assert old_file.is_file()

    # Pass 2 (20h after last warning pass, within 7 days): expired files deleted.
    pass2_now = _NOW + 39 * 3600
    s2 = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=mailer,
        now=pass2_now,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert s2.degraded_warn_only is False
    assert s2.deleted_files == 2
    assert s2.deleted_bytes == 200
    assert not old_file.exists()
    assert not old_file_2.exists()
    assert warn_file.is_file()
    assert recent_read.is_file()
    assert recent_ctime.is_file()
    manifests = list(mdir.glob("deleted-*.tsv"))
    assert len(manifests) == 1
    assert "expired.bin" in manifests[0].read_text(encoding="utf-8")

    # Pass 3 (>7 days gap): degrades back to warn-only for one pass before resuming deletion.
    late_file = mount / "users" / "alice" / "late.bin"
    late_file.write_bytes(b"y" * 50)
    _age_file(late_file, 190)
    _patch_ctime(
        monkeypatch,
        {
            late_file.stat().st_ino: _NOW - 190 * _DAY_S,
            warn_file.stat().st_ino: _NOW - 170 * _DAY_S,
            recent_read.stat().st_ino: _NOW - 185 * _DAY_S,
            recent_ctime.stat().st_ino: _NOW - 10 * _DAY_S,
        },
    )
    s3 = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=mailer,
        now=pass2_now + 8 * _DAY_S,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert s3.degraded_warn_only is True
    assert s3.deleted_files == 0
    assert late_file.is_file()


def test_symlinks_live_touch_and_datasets_exemption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount, dirs, mdir, sdir, lock = _setup_scratch(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("keep", encoding="utf-8")
    _age_file(secret, 200)

    (mount / "users" / "alice").mkdir()
    (mount / "users" / "alice" / "escape_dir").symlink_to(outside)
    (mount / "users" / "alice" / "escape_file").symlink_to(secret)
    ds_file = mount / "datasets" / "model.bin"
    ds_file.write_bytes(b"precious")
    _age_file(ds_file, 200)

    touched = mount / "users" / "alice" / "touched.bin"
    touched.write_bytes(b"hello")
    _age_file(touched, 190)
    warn_trigger = mount / "users" / "alice" / "warn_trigger.bin"
    warn_trigger.write_bytes(b"w")
    _age_file(warn_trigger, 170)

    _patch_ctime(
        monkeypatch,
        {
            secret.stat().st_ino: _NOW - 200 * _DAY_S,
            ds_file.stat().st_ino: _NOW - 200 * _DAY_S,
            touched.stat().st_ino: _NOW - 190 * _DAY_S,
            warn_trigger.stat().st_ino: _NOW - 170 * _DAY_S,
        },
    )
    with AdminState(sdir) as st_db:
        st_db.record_scratch_warn_ok(_NOW - _DAY_S)

    # Touch file between Pass 1 scan and Pass 2 deletion (during warning digest send).
    class _TouchOnSendMailer(_FakeMailer):
        def send_address(
            self, to: str, subject: str, body: str, *, content_type: str = "text/plain"
        ) -> None:
            os.utime(touched, (_NOW, _NOW))
            super().send_address(to, subject, body, content_type=content_type)

    summary = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=_TouchOnSendMailer(),
        now=_NOW,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert summary.deleted_files == 0
    assert touched.is_file()
    assert secret.is_file()
    assert ds_file.is_file()

    # Passing /scratch/datasets directly must be refused.
    with pytest.raises(ScratchCleanupError, match="exempt directory"):
        run_cleanup(
            clean_dirs=[mount / "datasets"],
            scratch_mount=mount,
            manifest_dir=mdir,
            state_dir=sdir,
            lock_path=lock,
            host=_FakeHost(),
            mailer=_FakeMailer(),
            now=_NOW,
        )


def test_circuit_breaker_admin_alerts_degraded_and_owner_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount, dirs, mdir, sdir, lock = _setup_scratch(tmp_path)
    f1 = mount / "users" / "alice" / "a1.bin"
    f2 = mount / "users" / "bob" / "b1.bin"
    f3 = mount / "users" / "noemail" / "n1.bin"
    for p in (f1, f2, f3):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"z" * 64)
        _age_file(p, 190)

    ctime_val = _NOW - 190 * _DAY_S
    _patch_ctime(monkeypatch, {p.stat().st_ino: ctime_val for p in (f1, f2, f3)})
    with AdminState(sdir) as st_db:
        st_db.record_scratch_warn_ok(_NOW - _DAY_S)

    emails: dict[str, str | None] = {
        "alice": "alice@example.com",
        "bob": "bob@example.com",
        "noemail": None,
    }

    # Day-0 degraded mode (no SMTP) deletes nothing and reports would_delete_*.
    degraded = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=_FakeMailer(enabled=False),
        now=_NOW,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: emails.get(u),
    )
    assert degraded.degraded_warn_only is True
    assert degraded.deleted_files == 0
    assert degraded.would_delete_files == 3

    # Circuit breaker trips on max_delete_files and sends an alert to admin_email.
    breaker_mailer = _FakeMailer()
    with pytest.raises(ScratchCleanupError, match="Circuit breaker tripped"):
        run_cleanup(
            clean_dirs=dirs,
            scratch_mount=mount,
            manifest_dir=mdir,
            state_dir=sdir,
            lock_path=lock,
            host=_FakeHost(),
            mailer=breaker_mailer,
            now=_NOW,
            max_delete_files=1,
            uid_to_user=lambda _u: "alice",
            user_email_fn=lambda u: emails.get(u),
        )
    assert f1.is_file()
    assert f2.is_file()
    assert any(
        to == "admin@example.com" and "circuit breaker" in subj.lower()
        for to, subj, _ in breaker_mailer.sent
    )

    # Warning failure blocks deletion for that owner and sends an errors admin alert.
    warn_f = mount / "users" / "bob" / "w1.bin"
    warn_f.write_bytes(b"w")
    _age_file(warn_f, 170)
    _patch_ctime(
        monkeypatch,
        {
            **{p.stat().st_ino: ctime_val for p in (f1, f2, f3)},
            warn_f.stat().st_ino: _NOW - 170 * _DAY_S,
        },
    )
    with AdminState(sdir) as st_db:
        st_db.record_scratch_warn_ok(_NOW - _DAY_S)
    err_mailer = _FakeMailer(fail_to={"bob@example.com"})
    err_summary = run_cleanup(
        clean_dirs=[mount / "users" / "bob"],
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=err_mailer,
        now=_NOW,
        uid_to_user=lambda _u: "bob",
        user_email_fn=lambda u: emails.get(u),
    )
    assert err_summary.degraded_warn_only is False
    assert err_summary.errors == 1
    assert err_summary.deleted_files == 0
    assert f2.is_file()
    assert any(
        to == "admin@example.com" and "errors" in subj.lower()
        for to, subj, _ in err_mailer.sent
    )

    # Owner with no email is never deleted even with allow_large_delete=True.
    with AdminState(sdir) as st_db:
        st_db.record_scratch_warn_ok(_NOW - _DAY_S)
    no_mail_summary = run_cleanup(
        clean_dirs=[mount / "users" / "noemail"],
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=_FakeMailer(),
        now=_NOW,
        allow_large_delete=True,
        uid_to_user=lambda _u: "noemail",
        user_email_fn=lambda u: emails.get(u),
    )
    assert no_mail_summary.degraded_warn_only is False
    assert no_mail_summary.deleted_files == 0
    assert f3.is_file()

    # Unmounted /scratch and busy lock fail closed.
    with pytest.raises(ScratchCleanupError, match="not mounted"):
        run_cleanup(
            clean_dirs=dirs,
            scratch_mount=mount,
            manifest_dir=mdir,
            state_dir=sdir,
            lock_path=lock,
            host=_FakeHost(mounted=False),
            mailer=_FakeMailer(),
            now=_NOW,
        )
    with file_lock(lock), pytest.raises(ScratchCleanupError, match="lock"):
        run_cleanup(
            clean_dirs=dirs,
            scratch_mount=mount,
            manifest_dir=mdir,
            state_dir=sdir,
            lock_path=lock,
            host=_FakeHost(),
            mailer=_FakeMailer(),
            now=_NOW,
        )


def test_empty_dir_pruning_bounded_top100_heap_uid_cache_and_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount, dirs, mdir, sdir, lock = _setup_scratch(tmp_path)
    user_root = mount / "users" / "alice"
    nested_old = user_root / "old_parent" / "old_child"
    nested_old.mkdir(parents=True)
    fresh_empty = user_root / "fresh_empty"
    fresh_empty.mkdir()

    # Create SCRATCH.digest_max_files + 20 warning files so heap must retain soonest-expiring.
    warn_dir = mount / "temp" / "many"
    warn_dir.mkdir(parents=True)
    ctime_map: dict[int, float] = {
        nested_old.stat().st_ino: _NOW - 190 * _DAY_S,
        nested_old.parent.stat().st_ino: _NOW - 190 * _DAY_S,
        fresh_empty.stat().st_ino: _NOW - 10 * _DAY_S,
    }
    soonest = warn_dir / "soonest_179d.txt"
    soonest.write_text("s", encoding="utf-8")
    _age_file(soonest, 179)
    ctime_map[soonest.stat().st_ino] = _NOW - 179 * _DAY_S
    for i in range(SCRATCH.digest_max_files + 19):
        p = warn_dir / f"w_{i:03d}.txt"
        p.write_text("w", encoding="utf-8")
        age = 167.0 + (i % 10) * 0.5
        _age_file(p, age)
        ctime_map[p.stat().st_ino] = _NOW - age * _DAY_S
    _patch_ctime(monkeypatch, ctime_map)

    with AdminState(sdir) as st_db:
        st_db.record_scratch_warn_ok(_NOW - _DAY_S)

    uid_lookups = 0

    def _counting_uid(_u: int) -> str:
        nonlocal uid_lookups
        uid_lookups += 1
        return "alice"

    mailer = _FakeMailer()
    res = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=mailer,
        now=_NOW,
        uid_to_user=_counting_uid,
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert res.deleted_dirs == 2
    assert not nested_old.exists()
    assert not nested_old.parent.exists()
    assert user_root.is_dir()  # /scratch/users/alice preserved
    assert fresh_empty.is_dir()  # < 180d empty dir preserved
    assert uid_lookups == 1  # uid -> username lookup cached across all files/dirs
    body = mailer.sent[0][2]
    assert "soonest_179d.txt" in body
    assert "... and 20 more" in body

    readme = tmp_path / "README.txt"
    text = write_scratch_readme(readme)
    assert readme.read_text(encoding="utf-8") == text
    assert stat.S_IMODE(readme.stat().st_mode) == 0o644


def test_non_utf8_surrogate_filenames_warn_delete_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount, dirs, mdir, sdir, lock = _setup_scratch(tmp_path)
    alice_dir = mount / "users" / "alice"
    alice_dir.mkdir(parents=True)
    raw_name = os.fsdecode(b"big5_\xb4\xfa.bin")
    bad_file = alice_dir / raw_name
    bad_file.write_bytes(b"legacy-encoding")
    _age_file(bad_file, 190)
    _patch_ctime(monkeypatch, {bad_file.stat().st_ino: _NOW - 190 * _DAY_S})

    mailer = _FakeMailer()
    # Pass 1: warn-only digest with surrogate-escaped filename must produce valid UTF-8.
    s1 = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=mailer,
        now=_NOW,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert s1.degraded_warn_only is True
    assert s1.warned_files == 1
    assert s1.errors == 0
    warn_body = mailer.sent[-1][2]
    assert "\\udcb4\\udcfa" in warn_body
    msg = EmailMessage()
    msg.set_content(warn_body)
    assert msg.as_bytes()

    # Pass 2: deletion + UTF-8 manifest write + deletion digest all succeed without UnicodeError.
    s2 = run_cleanup(
        clean_dirs=dirs,
        scratch_mount=mount,
        manifest_dir=mdir,
        state_dir=sdir,
        lock_path=lock,
        host=_FakeHost(),
        mailer=mailer,
        now=_NOW + _DAY_S,
        uid_to_user=lambda _u: "alice",
        user_email_fn=lambda u: f"{u}@example.com",
        user_name_fn=lambda u: u.title(),
    )
    assert s2.degraded_warn_only is False
    assert s2.deleted_files == 1
    assert s2.errors == 0
    assert not bad_file.exists()
    del_body = mailer.sent[-1][2]
    assert "\\udcb4\\udcfa" in del_body
    del_body.encode("utf-8")
    manifests = list(mdir.glob("deleted-*.tsv"))
    assert len(manifests) == 1
    assert "\\udcb4\\udcfa" in manifests[0].read_text(encoding="utf-8")
