from __future__ import annotations

import os
import pwd
import signal
import sqlite3
import stat
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from ruqola.admin import users
from ruqola.admin.state import AdminState
from ruqola.admin.users import (
    UserAddSpec,
    UserAdminError,
    add_user,
    add_users_from_csv,
    delete_users,
    list_users,
    read_delete_csv,
)
from ruqola.mail import MailError
from ruqola.sysops import CommandResult, file_lock


class _FakeHost:
    def __init__(
        self,
        handler: Callable[[list[str], str | None], CommandResult] | None = None,
        *,
        free_bytes: int = 500 * 1024**3,
    ) -> None:
        self.calls: list[tuple[list[str], str | None]] = []
        self._handler = handler
        self._free_bytes = free_bytes

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float | None = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        del timeout, env
        cmd = list(argv)
        self.calls.append((cmd, stdin_text))
        if self._handler is not None:
            return self._handler(cmd, stdin_text)
        return CommandResult(0, "", "")

    def is_mount(self, path: Path) -> bool:
        del path
        return True

    def disk_usage(self, path: Path) -> tuple[int, int, int]:
        del path
        return (1000 * 1024**3, 100 * 1024**3, self._free_bytes)

    def effective_uid(self) -> int:
        return 0


class _FakeMailer:
    def __init__(self, *, enabled: bool = True, fail: bool = False) -> None:
        self._enabled = enabled
        self._fail = fail
        self.sent: list[tuple[str, str, str]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def admin_email(self) -> str | None:
        return "admin@example.com" if self._enabled else None

    def send_address(
        self, to: str, subject: str, body: str, *, content_type: str = "text/plain"
    ) -> None:
        del content_type
        if self._fail:
            raise MailError("simulated smtp error")
        self.sent.append((to, subject, body))

    def send(self, user: str, subject: str, body: str) -> None:
        self.send_address(f"{user}@example.com", subject, body)


def _pw(name: str, uid: int, gid: int = 1000, gecos: str = "", home: str = "") -> pwd.struct_passwd:
    return pwd.struct_passwd((name, "x", uid, gid, gecos, home or f"/home/{name}", "/bin/bash"))


def _patch_accounts(
    monkeypatch: pytest.MonkeyPatch,
    entries: list[pwd.struct_passwd],
    groups: list[tuple[str, int, list[str]]] | None = None,
) -> None:
    by_name = {e.pw_name: e for e in entries}
    grp_objs = [
        SimpleNamespace(gr_name=n, gr_gid=g, gr_mem=m)
        for n, g, m in (groups or [("users", 1000, []), ("sudo", 27, ["adminuser"])])
    ]
    by_gid = {g.gr_gid: g for g in grp_objs}
    monkeypatch.setattr(users.pwd, "getpwall", lambda: list(entries))

    def _getpwnam(name: str) -> pwd.struct_passwd:
        if name not in by_name:
            raise KeyError(name)
        return by_name[name]

    def _getgrgid(gid: int) -> object:
        if gid not in by_gid:
            raise KeyError(gid)
        return by_gid[gid]

    monkeypatch.setattr(users.pwd, "getpwnam", _getpwnam)
    monkeypatch.setattr(users.grp, "getgrall", lambda: grp_objs)
    monkeypatch.setattr(users.grp, "getgrgid", _getgrgid)


def test_admin_state_wal_permissions_persistence_and_readonly(tmp_path: Path) -> None:
    sdir = tmp_path / "state"
    # Read-only on absent dir creates nothing and returns empty results.
    with AdminState(sdir, read_only=True) as ro_empty:
        assert ro_empty.retired_uids() == set()
        assert ro_empty.last_quota_notice("alice") is None
        with pytest.raises(RuntimeError, match="read-only"):
            ro_empty.retire_uid(1001, "alice")
    assert not sdir.exists()

    with AdminState(sdir) as st:
        assert stat.S_IMODE(sdir.stat().st_mode) == 0o700
        assert stat.S_IMODE(st.db_path.stat().st_mode) == 0o600
        conn = sqlite3.connect(st.db_path)
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        conn.close()

        st.retire_uid(1005, "alice")
        assert st.is_retired_uid(1005) is True
        assert st.retired_uids() == {1005}
        st.record_quota_notice("alice", 1000.0, False)
        assert st.last_quota_notice("alice") == (1000.0, False)
        assert st.last_scratch_warn_ok() is None
        st.record_scratch_warn_ok(500.0)
        assert st.last_scratch_warn_ok() == 500.0
        st.clear_scratch_warn_ok()
        assert st.last_scratch_warn_ok() is None
        st.record_scratch_warn_ok(500.0)
        st.record_disk_alert("/", 800.0, True)
        assert st.last_disk_alert("/") == (800.0, True)

    with AdminState(sdir, read_only=True) as ro:
        assert ro.retired_uids() == {1005}
        assert ro.last_quota_notice("alice") == (1000.0, False)
        assert ro.last_scratch_warn_ok() == 500.0
        assert ro.last_disk_alert("/") == (800.0, True)


def test_add_user_password_ssh_key_dry_run_and_error_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_accounts(monkeypatch, [_pw("root", 0, 0), _pw("existing", 1000, 1000)])
    root = tmp_path / "root"
    host = _FakeHost()
    mailer = _FakeMailer()

    with AdminState(tmp_path / "state") as st:
        st.retire_uid(1001, "former")
        uid, pw = add_user(
            UserAddSpec("alice", "Alice Smith", "alice@example.com"),
            host=host,
            state=st,
            mailer=mailer,
            root=root,
        )
        assert uid == 1002
        assert pw is not None
        # Password must travel ONLY via stdin to chpasswd, never in argv, and after chown/setquota.
        assert all(pw not in " ".join(cmd) for cmd, _ in host.calls)
        cmd_names = [c[0] for c, _ in host.calls]
        assert cmd_names.index("chown") < cmd_names.index("setquota") < cmd_names.index("chpasswd")
        chpasswd_calls = [(c, s) for c, s in host.calls if c[0] == "chpasswd"]
        assert chpasswd_calls == [(["chpasswd"], f"alice:{pw}\n")]
        assert any(c == ["chage", "-d", "0", "alice"] for c, _ in host.calls)
        assert any(c[:3] == ["setquota", "-u", "alice"] for c, _ in host.calls)
        assert (root / "home/alice/projects").is_dir()
        assert (root / "scratch/users/alice").is_dir()
        assert len(mailer.sent) == 1
        assert pw not in mailer.sent[0][2]

        # If setquota fails, password must never be set and authorized_keys must not be installed.
        quota_fail_host = _FakeHost(
            lambda cmd, _s: CommandResult(1, "", "quota err")
            if cmd[0] == "setquota"
            else CommandResult(0, "", "")
        )
        with pytest.raises(UserAdminError, match="set disk quota"):
            add_user(
                UserAddSpec(
                    "frank", "Frank", "frank@example.com",
                    password="pw-never", ssh_key="ssh-ed25519 AAAA frank@host",
                ),
                host=quota_fail_host,
                state=st,
                mailer=mailer,
                root=root,
            )
        assert not any(c[0] == "chpasswd" for c, _ in quota_fail_host.calls)
        assert not (root / "home/frank/.ssh/authorized_keys").exists()

        # SSH-key-only locks password and writes 0700/0600 authorized_keys.
        host.calls.clear()
        uid_bob, pw_bob = add_user(
            UserAddSpec("bob", "Bob Lee", "bob@example.com", ssh_key="ssh-ed25519 AAAA bob@host"),
            host=host,
            state=st,
            mailer=_FakeMailer(fail=True),
            root=root,
        )
        assert uid_bob == 1002
        assert pw_bob is None
        assert any(c == ["passwd", "-l", "bob"] for c, _ in host.calls)
        ak = root / "home/bob/.ssh/authorized_keys"
        assert ak.read_text(encoding="utf-8") == "ssh-ed25519 AAAA bob@host\n"
        assert stat.S_IMODE(ak.stat().st_mode) == 0o600

        # Dry run makes zero commands and zero filesystem mutations.
        host.calls.clear()
        dry_uid, _ = add_user(
            UserAddSpec("carol", "Carol", "carol@example.com"),
            host=host,
            state=st,
            mailer=mailer,
            dry_run=True,
            root=root,
        )
        assert dry_uid == 1002
        assert host.calls == []
        assert not (root / "home/carol").exists()

        # chpasswd error redacts secret; chage error locks account.
        def _fail_chpasswd(cmd: list[str], stdin_text: str | None) -> CommandResult:
            del stdin_text
            if cmd[0] == "chpasswd":
                return CommandResult(1, "", "chpasswd: secret-pw-999 bad")
            return CommandResult(0, "", "")

        with pytest.raises(UserAdminError) as exc_cp:
            add_user(
                UserAddSpec("dave", "Dave", "dave@example.com", password="secret-pw-999"),
                host=_FakeHost(_fail_chpasswd),
                state=st,
                mailer=mailer,
                root=root,
            )
        assert "secret-pw-999" not in str(exc_cp.value)

        lock_host = _FakeHost(
            lambda cmd, _s: CommandResult(1, "", "chage err")
            if cmd[0] == "chage"
            else CommandResult(0, "", "")
        )
        with pytest.raises(UserAdminError, match="expire password"):
            add_user(
                UserAddSpec("erin", "Erin", "erin@example.com", password="pw1"),
                host=lock_host,
                state=st,
                mailer=mailer,
                root=root,
            )
        assert any(c == ["passwd", "-l", "erin"] for c, _ in lock_host.calls)


def test_add_users_from_csv_validation_permissions_and_list_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        _pw("root", 0, 0),
        _pw("adminuser", 1000, 1000, "Admin,,,,admin@example.com"),
        _pw("alice", 1001, 1001, "Alice,,,,alice@example.com"),
    ]
    _patch_accounts(monkeypatch, entries)
    root = tmp_path / "root"

    csv_pw = tmp_path / "users.csv"
    csv_pw.write_text(
        "username,fullname,email,password\n"
        "bob,Bob One,bob@example.com,pw-secret\n"
        "carol,Carol Two,carol@example.com,\n",
        encoding="utf-8",
    )
    csv_pw.chmod(0o644)
    with AdminState(tmp_path / "state") as st:
        with pytest.raises(UserAdminError, match="0600"):
            add_users_from_csv(
                csv_pw, host=_FakeHost(), state=st, mailer=_FakeMailer(),
                root=root, expected_csv_uid=os.getuid(),
            )
        csv_pw.chmod(0o600)
        res = add_users_from_csv(
            csv_pw, host=_FakeHost(), state=st, mailer=_FakeMailer(),
            root=root, expected_csv_uid=os.getuid(),
        )
        assert [(u, uid) for u, uid, _ in res] == [("bob", 1002), ("carol", 1003)]

        rows = list_users(state=st)
        by_u = {r["username"]: r for r in rows}
        assert by_u["adminuser"]["admin"] is True
        assert by_u["alice"]["email"] == "alice@example.com"

    del_csv = tmp_path / "del.csv"
    del_csv.write_text("username\nbob\ncarol\n", encoding="utf-8")
    assert read_delete_csv(del_csv) == ["bob", "carol"]


def test_add_user_clears_scratch_warn_ok_preserves_dir_uids_and_streams_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_accounts(monkeypatch, [_pw("root", 0, 0), _pw("admin", 1000, 1000)])
    root = tmp_path / "root"
    alice_scratch = root / "scratch/users/alice"
    bob_scratch = root / "scratch/users/bob"
    carol_scratch = root / "scratch/users/carol"
    carol_home = root / "home/carol"
    erin_scratch = root / "scratch/users/erin"
    for d in (alice_scratch, bob_scratch, carol_scratch, carol_home, erin_scratch):
        d.mkdir(parents=True)
    (root / "scratch/users/linkdir").symlink_to(bob_scratch)

    uid_by_path = {
        str(alice_scratch): 1050,
        str(bob_scratch): 1002,
        str(carol_scratch): 1060,
        str(carol_home): 1061,
        str(erin_scratch): 1001,
    }
    real_lstat = os.lstat

    class _UidStat:
        def __init__(self, inner: os.stat_result, uid: int) -> None:
            self._inner = inner
            self.st_uid = uid

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    def _fake_lstat(path: object) -> object:
        st = real_lstat(path)  # type: ignore[arg-type]
        if (uid := uid_by_path.get(os.fspath(path))) is not None:  # type: ignore[arg-type]
            return _UidStat(st, uid)
        return st

    monkeypatch.setattr(users.os, "lstat", _fake_lstat)

    with AdminState(tmp_path / "state") as st:
        st.retire_uid(1001, "former")
        st.record_scratch_warn_ok(12345.0)

        # Dry run must preserve last_warn_ok_ts while showing the reused UID.
        dry_uid, _ = add_user(
            UserAddSpec("alice", "Alice", "alice@example.com"),
            host=_FakeHost(), state=st, mailer=_FakeMailer(), dry_run=True, root=root,
        )
        assert dry_uid == 1050
        assert st.last_scratch_warn_ok() == 12345.0

        # New user without existing dir skips bob's existing scratch UID (1002) and retired 1001.
        dave_uid, _ = add_user(
            UserAddSpec("dave", "Dave", "dave@example.com"),
            host=_FakeHost(), state=st, mailer=_FakeMailer(), root=root,
        )
        assert dave_uid == 1003
        assert st.last_scratch_warn_ok() is None

        # Existing /scratch/users/alice UID (1050) is reused.
        st.record_scratch_warn_ok(99999.0)
        alice_uid, _ = add_user(
            UserAddSpec("alice", "Alice", "alice@example.com"),
            host=_FakeHost(), state=st, mailer=_FakeMailer(), root=root,
        )
        assert alice_uid == 1050
        assert st.last_scratch_warn_ok() is None

        # Conflicting UIDs between /scratch/users/carol and /home/carol fail clearly.
        with pytest.raises(UserAdminError, match="Conflicting existing directory UIDs"):
            add_user(
                UserAddSpec("carol", "Carol", "carol@example.com"),
                host=_FakeHost(), state=st, mailer=_FakeMailer(), root=root,
            )

        # Existing dir with retired UID (1001) is not reused.
        erin_uid, _ = add_user(
            UserAddSpec("erin", "Erin", "erin@example.com"),
            host=_FakeHost(), state=st, mailer=_FakeMailer(), root=root,
        )
        assert erin_uid != 1001

        # CSV batch invokes on_created immediately before a subsequent row fails.
        batch_csv = tmp_path / "batch.csv"
        batch_csv.write_text(
            "username,fullname,email\n"
            "frank,Frank,frank@example.com\n"
            "grace,Grace,grace@example.com\n",
            encoding="utf-8",
        )
        streamed: list[tuple[str, int, str | None]] = []

        def _fail_grace(cmd: list[str], _s: str | None) -> CommandResult:
            if cmd[0] == "useradd" and cmd[-1] == "grace":
                return CommandResult(1, "", "simulated useradd failure")
            return CommandResult(0, "", "")

        with pytest.raises(UserAdminError, match="create account 'grace'"):
            add_users_from_csv(
                batch_csv,
                host=_FakeHost(_fail_grace),
                state=st,
                mailer=_FakeMailer(),
                root=root,
                check_csv_permissions=False,
                on_created=lambda u, uid, pw: streamed.append((u, uid, pw)),
            )
        assert len(streamed) == 1
        assert streamed[0][0] == "frank"
        assert streamed[0][2] is not None


def test_delete_users_order_drain_backup_retirement_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        _pw("root", 0, 0),
        _pw("adminuser", 1000, 1000),
        _pw("alice", 1001, 1001, "Alice,,,,alice@example.com", "/home/alice"),
    ]
    _patch_accounts(monkeypatch, entries)
    root = tmp_path / "root"
    (root / "home/alice").mkdir(parents=True)
    (root / "home/alice/work.txt").write_text("important", encoding="utf-8")
    (root / "scratch/users/alice").mkdir(parents=True)
    (root / "scratch/users/alice/tmp.bin").write_bytes(b"1234")

    # Protected/invalid batch targets must be refused before running any commands.
    host = _FakeHost()
    for bad in ([], ["root"], ["adminuser"], ["missing"], ["alice", "alice"]):
        with pytest.raises(UserAdminError):
            delete_users(bad, host=host, root=root)
    assert host.calls == []

    # Happy path: lock -> drain -> crontab -> loginctl -> backup -> retire -> userdel -> quota.
    events: list[str] = []
    monkeypatch.setattr(users, "_pids_for_uid", lambda _uid: [])

    def _rec_host(cmd: list[str], _s: str | None) -> CommandResult:
        events.append(cmd[0])
        if cmd[0] == "cp":
            Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
        return CommandResult(0, "", "")

    with AdminState(tmp_path / "state") as st:
        deleted = delete_users(
            ["alice"],
            host=_FakeHost(_rec_host),
            state=st,
            drain_fn=lambda uid: events.append(f"drain:{uid}"),
            root=root,
        )
        assert deleted == ["alice"]
        assert st.is_retired_uid(1001) is True

    assert events.index("usermod") < events.index("drain:1001") < events.index("userdel")
    assert events.index("cp") < events.index("setquota") < events.index("userdel")
    assert not (root / "scratch/users/alice").exists()
    backups = list((root / "var/backups/ruqola/deleted_users").glob("alice_*"))
    assert len(backups) == 1
    assert (backups[0] / "user_info.txt").is_file()

    # If clearing quota fails during deletion, userdel must not run so retry stays possible.
    quota_err_host = _FakeHost(
        lambda cmd, _s: CommandResult(1, "", "quota err")
        if cmd[0] == "setquota"
        else CommandResult(0, "", "")
    )
    with (
        AdminState(tmp_path / "state_retry") as st,
        pytest.raises(UserAdminError, match="clear quota"),
    ):
        delete_users(
            ["alice"], skip_backup=True, host=quota_err_host, state=st,
            drain_fn=lambda _u: None, root=root,
        )
    assert not any(c[0] == "userdel" for c, _ in quota_err_host.calls)


def test_delete_users_drain_retry_process_kill_and_space_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [_pw("alice", 1001, 1001, "Alice,,,,a@b.com", "/home/alice")]
    _patch_accounts(monkeypatch, entries)
    root = tmp_path / "root"
    (root / "home/alice").mkdir(parents=True)

    # Default drain retries on 'draining' and succeeds when draining=True.
    replies = iter([
        {"ok": False, "error": "draining, retry"},
        {"ok": True, "draining": True},
    ])
    monkeypatch.setattr(users.protocol, "call", lambda req: next(replies))
    monkeypatch.setattr(users.time, "sleep", lambda _s: None)
    signals_sent: list[tuple[int, signal.Signals]] = []
    pid_scans = iter([[4242], [4242], []])
    monkeypatch.setattr(users, "_pids_for_uid", lambda _uid: next(pid_scans))
    monkeypatch.setattr(users.os, "kill", lambda pid, sig: signals_sent.append((pid, sig)))

    with AdminState(tmp_path / "state") as st:
        deleted = delete_users(["alice"], skip_backup=True, host=_FakeHost(), state=st, root=root)
        assert deleted == ["alice"]
    assert signals_sent == [(4242, signal.SIGTERM), (4242, signal.SIGKILL)]

    # Insufficient free disk space aborts before userdel.
    monkeypatch.setattr(users, "_pids_for_uid", lambda _uid: [])
    low_host = _FakeHost(free_bytes=1024)
    with AdminState(tmp_path / "state2") as st:
        with pytest.raises(UserAdminError, match=r"Insufficient free space.*--no-backup"):
            delete_users(["alice"], host=low_host, state=st, drain_fn=lambda _u: None, root=root)
        assert not any(c[0] == "userdel" for c, _ in low_host.calls)

    # Busy lock aborts cleanly.
    lock = tmp_path / "user.lock"
    with file_lock(lock), pytest.raises(UserAdminError, match="Lock busy"):
        delete_users(
            ["alice"], host=_FakeHost(), drain_fn=lambda _u: None, lock_path=lock, root=root
        )
