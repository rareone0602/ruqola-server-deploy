from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from ruqola.admin import cli, gpuq_ops
from ruqola.admin.quota import QuotaCheckSummary, QuotaError, QuotaRow
from ruqola.admin.scratch import CleanupSummary
from ruqola.admin.users import UserAddSpec, UserAdminError
from ruqola.deploy import DeployItem, DeployPlan, DeployReport, DoctorCheck
from ruqola.mail import MailConfig, Mailer


class _DummyState:
    read_only_calls: list[bool] = []

    def __init__(self, state_dir: Path, *, read_only: bool = False) -> None:
        self.state_dir = state_dir
        self.read_only = read_only
        self.read_only_calls.append(read_only)

    def __enter__(self) -> _DummyState:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def test_gpuq_ops_wrappers_and_drain_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        "ruqola.admin.gpuq_ops.confine.main",
        lambda argv: (seen.append(("confine", list(argv))) or 0),
    )
    monkeypatch.setattr(
        "ruqola.admin.gpuq_ops.smoke.main",
        lambda argv: (seen.append(("smoke", list(argv))) or 0),
    )
    assert gpuq_ops.run_confine(["--user", "alice"]) == 0
    assert gpuq_ops.run_smoke(["--cards", "0,1"]) == 0
    assert seen == [("confine", ["--user", "alice"]), ("smoke", ["--cards", "0,1"])]

    monkeypatch.setattr(
        "ruqola.admin.gpuq_ops.protocol.call",
        lambda req, path=None, timeout=30.0: {"ok": True, "req": req, "path": path},
    )
    cfg = gpuq_ops.query_daemon_config("/tmp/gpuqd.sock")
    assert cfg["req"] == {"op": "config"}
    assert cfg["path"] == "/tmp/gpuqd.sock"

    replies = iter(
        [
            {"ok": False, "error": "draining, retry to verify termination"},
            {"ok": True, "draining": True},
        ]
    )
    monkeypatch.setattr(
        "ruqola.admin.gpuq_ops.protocol.call",
        lambda req, path=None, timeout=30.0: next(replies),
    )
    monkeypatch.setattr("ruqola.admin.gpuq_ops.time.sleep", lambda _s: None)
    assert gpuq_ops.drain_uid(1001, timeout_s=5.0) == {"ok": True, "draining": True}

    with pytest.raises(gpuq_ops.GpuqOpsError, match="Refused invalid UID"):
        gpuq_ops.drain_uid(0)


def test_cli_deploy_subcommands_exit_codes_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "ruqola.admin.cli.deploy.plan_deploy",
        lambda *, source_root, dest_root: DeployPlan(
            "2.0.0-a", (DeployItem("file", "/etc/environment", "differs"),), True
        ),
    )
    rc = cli.main(["deploy", "plan", "--source", str(tmp_path), "--root", str(tmp_path), "--json"])
    assert rc == 1
    assert json.loads(capsys.readouterr().out)["release_id"] == "2.0.0-a"

    monkeypatch.setattr(
        "ruqola.admin.cli.deploy.diff_deploy",
        lambda *, source_root, dest_root: (False, ""),
    )
    assert cli.main(["deploy", "diff"]) == 0
    assert "No drift." in capsys.readouterr().out

    seen_apply: dict[str, Any] = {}

    def _fake_apply(*, source_root: Path, dest_root: Path, run_systemctl: bool) -> DeployReport:
        seen_apply.update(source=source_root, root=dest_root, run_systemctl=run_systemctl)
        return DeployReport("2.0.0-a", dest_root / "rel", None, 3, True, False)

    monkeypatch.setattr("ruqola.admin.cli.deploy.apply_deploy", _fake_apply)
    rc = cli.main(["deploy", "apply", "--root", str(tmp_path), "--json"])
    assert rc == 0
    assert seen_apply["run_systemctl"] is False
    assert json.loads(capsys.readouterr().out)["changed_count"] == 3

    monkeypatch.setattr(
        "ruqola.admin.cli.deploy.run_doctor",
        lambda *, source_root, dest_root: [
            DoctorCheck("deploy_drift", True, "clean"),
            DoctorCheck("gpuqd_socket", False, "unreachable"),
        ],
    )
    assert cli.main(["deploy", "doctor"]) == 1
    assert "FAIL" in capsys.readouterr().out

    monkeypatch.setattr(
        "ruqola.admin.cli.deploy.build_bundle",
        lambda *, source_root, output_dir: (output_dir / "ruqola.tar.gz", output_dir / "SHA256SUMS"),
    )
    assert cli.main(["deploy", "bundle", "--output-dir", str(tmp_path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["bundle"].endswith("ruqola.tar.gz")


def test_cli_user_add_refuses_cli_password_flag_and_supports_stdin_and_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "user",
                "add",
                "--single",
                "alice",
                "--fullname",
                "Alice",
                "--email",
                "alice@example.com",
                "--password",
                "leaked-in-argv",
            ]
        )
    assert excinfo.value.code == 2
    captured_pw_err = capsys.readouterr()
    assert "leaked-in-argv" not in captured_pw_err.err
    assert "leaked-in-argv" not in captured_pw_err.out

    # --password alone must NOT be abbreviated to --password-stdin.
    with pytest.raises(SystemExit) as excinfo2:
        cli.main(
            [
                "user",
                "add",
                "--single",
                "alice",
                "--fullname",
                "Alice",
                "--email",
                "alice@example.com",
                "--password",
            ]
        )
    assert excinfo2.value.code == 2
    capsys.readouterr()

    captured: list[tuple[UserAddSpec, bool, bool]] = []

    def _fake_add(
        spec: UserAddSpec,
        *,
        mail_password: bool = False,
        dry_run: bool = False,
        mail_failures: list[str] | None = None,
    ) -> tuple[int, str | None]:
        del mail_failures
        captured.append((spec, mail_password, dry_run))
        pw = spec.password if spec.password is not None else (None if spec.ssh_key else "auto-pw-123")
        return (1005, pw)

    monkeypatch.setattr("ruqola.admin.cli.users.add_user", _fake_add)
    monkeypatch.setattr("sys.stdin", io.StringIO("s3cr3t-pass\n"))
    rc = cli.main(
        [
            "user",
            "add",
            "--single",
            "alice",
            "--fullname",
            "Alice Smith",
            "--email",
            "alice@example.com",
            "--password-stdin",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "alice\tuid=1005" in out
    assert "s3cr3t-pass" not in out
    assert captured[0][0].password == "s3cr3t-pass"
    assert captured[0][2] is True

    assert cli.main(["user", "add", "--single", "bob"]) == 2

    # Default single-user add (no auth flags) must print generated password rather than stranding it.
    rc_default = cli.main(
        [
            "user",
            "add",
            "--single",
            "dave",
            "--fullname",
            "Dave",
            "--email",
            "dave@example.com",
        ]
    )
    assert rc_default == 0
    assert "password=auto-pw-123" in capsys.readouterr().out

    rc_gen = cli.main(
        [
            "user",
            "add",
            "--single",
            "carol",
            "--fullname",
            "Carol",
            "--email",
            "carol@example.com",
            "--generate-password",
        ]
    )
    assert rc_gen == 0
    assert captured[-1][0].password is not None
    assert "password=" in capsys.readouterr().out

    csv_file = tmp_path / "users.csv"
    csv_file.write_text("username,fullname,email\nbob,Bob,bob@example.com\n", encoding="utf-8")

    def _fake_csv_add(
        path: Path,
        *,
        mail_password: bool = False,
        dry_run: bool = False,
        generated_users: set[str] | None = None,
        mail_failures: list[str] | None = None,
        on_created: Any = None,
    ) -> list[tuple[str, int, str | None]]:
        del path, mail_password, dry_run, mail_failures
        if generated_users is not None:
            generated_users.add("bob")
        if on_created is not None:
            on_created("bob", 1006, "csv-gen-pw")
        return [("bob", 1006, "csv-gen-pw")]

    monkeypatch.setattr("ruqola.admin.cli.users.add_users_from_csv", _fake_csv_add)
    assert cli.main(["user", "add", "--csv", str(csv_file)]) == 0
    assert "bob\tuid=1006\tpassword=csv-gen-pw" in capsys.readouterr().out
    assert cli.main(["user", "add", "--csv", str(csv_file), "--mail-password"]) == 0
    mailed_out = capsys.readouterr().out
    assert "bob\tuid=1006" in mailed_out
    assert "csv-gen-pw" not in mailed_out
    assert cli.main(["user", "add", "--csv", str(csv_file), "--fullname", "Oops"]) == 2

    # Mid-batch CSV failure still emits already-created user's password before exiting 1.
    def _fake_csv_partial_fail(
        path: Path,
        *,
        mail_password: bool = False,
        dry_run: bool = False,
        generated_users: set[str] | None = None,
        mail_failures: list[str] | None = None,
        on_created: Any = None,
    ) -> list[tuple[str, int, str | None]]:
        del path, mail_password, dry_run, mail_failures
        if generated_users is not None:
            generated_users.add("bob")
        if on_created is not None:
            on_created("bob", 1006, "kept-gen-pw")
        raise UserAdminError("Failed to create account 'carol': boom")

    monkeypatch.setattr("ruqola.admin.cli.users.add_users_from_csv", _fake_csv_partial_fail)
    assert cli.main(["user", "add", "--csv", str(csv_file)]) == 1
    partial_io = capsys.readouterr()
    assert "bob\tuid=1006\tpassword=kept-gen-pw" in partial_io.out
    assert "create account 'carol'" in partial_io.err


def test_cli_user_del_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert cli.main(["user", "del", "--single", "alice"]) == 2
    assert "without --yes" in capsys.readouterr().err

    seen_del: list[tuple[list[str], bool]] = []
    monkeypatch.setattr(
        "ruqola.admin.cli.users.delete_users",
        lambda names, *, skip_backup=False: (
            seen_del.append((list(names), skip_backup)) or list(names)
        ),
    )
    assert cli.main(["user", "del", "--single", "alice", "--no-backup", "--yes"]) == 0
    assert seen_del == [(["alice"], True)]
    assert "deleted\talice" in capsys.readouterr().out

    csv_path = tmp_path / "del.csv"
    monkeypatch.setattr("ruqola.admin.cli.users.read_delete_csv", lambda _p: ["bob", "carol"])
    assert cli.main(["user", "del", "--csv", str(csv_path), "--yes"]) == 0
    assert seen_del[-1] == (["bob", "carol"], False)
    assert "deleted\tcarol" in capsys.readouterr().out

    monkeypatch.setattr("ruqola.admin.cli.AdminState", _DummyState)
    monkeypatch.setattr(
        "ruqola.admin.cli.users.list_users",
        lambda *, state: [
            {
                "username": "alice",
                "uid": 1001,
                "fullname": "Alice",
                "email": "alice@example.com",
                "admin": False,
            }
        ],
    )
    assert cli.main(["user", "list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["username"] == "alice"

    assert cli.main(["user", "list"]) == 0
    table = capsys.readouterr().out
    assert "USERNAME" in table and "alice" in table


def test_cli_scratch_quota_gpuq_and_mail_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("ruqola.admin.cli.Mailer.from_path", lambda *a, **k: Mailer(None))
    monkeypatch.setattr(
        "ruqola.admin.cli.scratch.run_cleanup",
        lambda **kwargs: CleanupSummary(1, 1, 0, 0, 0, 0, True, 0),
    )
    assert cli.main(["scratch", "cleanup", "--dry-run", "--allow-large-delete", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["degraded_warn_only"] is True

    target_readme = tmp_path / "README.txt"
    assert cli.main(["scratch", "readme", "--target", str(target_readme)]) == 0
    assert not target_readme.exists()
    assert "SCRATCH FOLDER USAGE GUIDELINES" in capsys.readouterr().out
    assert cli.main(["scratch", "readme", "--write", "--target", str(target_readme)]) == 0
    assert target_readme.is_file()

    monkeypatch.setattr("ruqola.admin.cli.AdminState", _DummyState)
    monkeypatch.setattr(
        "ruqola.admin.cli.quota.check_quotas",
        lambda **kwargs: QuotaCheckSummary(2, 1, 1, 0, 0, False, 0, 1),
    )
    assert cli.main(["quota", "check", "--dry-run"]) == 0
    out_q = capsys.readouterr().out
    assert "checked=2" in out_q
    assert "disk_alerts=1" in out_q
    assert cli.main(["quota", "check", "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["disk_alerts"] == 1

    monkeypatch.setattr(
        "ruqola.admin.cli.quota.query_quotas",
        lambda: [QuotaRow("alice", 1000, 900, 1100, 3600.0, True)],
    )
    assert cli.main(["quota", "status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["username"] == "alice"

    forwarded: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        "ruqola.admin.cli.gpuq_ops.run_confine",
        lambda argv: (forwarded.append(("confine", list(argv))) or 0),
    )
    monkeypatch.setattr(
        "ruqola.admin.cli.gpuq_ops.run_smoke",
        lambda argv: (forwarded.append(("smoke", list(argv))) or 0),
    )
    assert cli.main(["gpuq", "confine", "--user", "alice", "--card", "0"]) == 0
    assert cli.main(["gpuq", "smoke", "--", "--cards", "0,1"]) == 0
    assert forwarded == [
        ("confine", ["--user", "alice", "--card", "0"]),
        ("smoke", ["--cards", "0,1"]),
    ]

    monkeypatch.setattr(
        "ruqola.admin.cli.gpuq_ops.query_daemon_config",
        lambda *, socket_path=None: {"ok": True, "host": "ruqola"},
    )
    assert cli.main(["gpuq", "config", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["host"] == "ruqola"

    monkeypatch.setattr(
        "ruqola.admin.cli.gpuq_ops.drain_uid",
        lambda uid, *, socket_path=None, resume=False, timeout_s=30.0: {
            "ok": True,
            "draining": not resume,
            "uid": uid,
        },
    )
    assert cli.main(["gpuq", "drain", "--uid", "1001", "--resume"]) == 0
    assert "uid=1001 draining=False" in capsys.readouterr().out

    sent: list[tuple[str, str, str]] = []

    class _FakeMailer(Mailer):
        def send_address(
            self, to: str, subject: str, body: str, *, content_type: str = "text/plain"
        ) -> None:
            del content_type
            sent.append((to, subject, body))

    cfg = MailConfig("smtp.example.com", 587, "u", "p", "from@example.com", "admin@example.com")
    monkeypatch.setattr("ruqola.admin.cli.Mailer.from_path", lambda _p: _FakeMailer(cfg))
    assert cli.main(["mail", "test", "--to", "ops@example.com"]) == 0
    assert sent[0][0] == "ops@example.com"

    monkeypatch.setattr("ruqola.admin.cli.Mailer.from_path", lambda _p: Mailer(None))
    assert cli.main(["mail", "test"]) == 1
    assert "Mail delivery is disabled" in capsys.readouterr().err

    monkeypatch.setattr(
        "ruqola.admin.cli.gpuq_ops.drain_uid",
        lambda uid, *, socket_path=None, resume=False, timeout_s=30.0: {
            "ok": False,
            "error": "root required",
        },
    )
    assert cli.main(["gpuq", "drain", "--uid", "1001"]) == 1
    assert "root required" in capsys.readouterr().err


def test_cli_surfaces_domain_errors_and_usage_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([]) == 2
    assert cli.main(["deploy"]) == 2

    def _fail_quota() -> list[QuotaRow]:
        raise QuotaError("quotas off")

    monkeypatch.setattr("ruqola.admin.cli.quota.query_quotas", _fail_quota)
    assert cli.main(["quota", "status"]) == 1
    assert "quotas off" in capsys.readouterr().err

    def _fail_user(*_args: object, **_kwargs: object) -> tuple[int, str | None]:
        raise UserAdminError("account already exists")

    monkeypatch.setattr("ruqola.admin.cli.users.add_user", _fail_user)
    assert (
        cli.main(["user", "add", "--single", "alice", "--fullname", "A", "--email", "a@b.com"]) == 1
    )
    assert "account already exists" in capsys.readouterr().err


def test_cli_password_safety_and_readonly_state(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Attached -pVALUE must be rejected without echoing secret.
    with pytest.raises(SystemExit) as exc_p:
        cli.main(
            [
                "user",
                "add",
                "--single",
                "alice",
                "--fullname",
                "Alice",
                "--email",
                "alice@example.com",
                "-pTopSecret999",
            ]
        )
    assert exc_p.value.code == 2
    io_p = capsys.readouterr()
    assert "TopSecret999" not in io_p.out and "TopSecret999" not in io_p.err

    # 2. --password-stdin --mail-password failure must NOT echo supplied password.
    def _fake_add_mail_fail(
        spec: UserAddSpec,
        *,
        mail_password: bool = False,
        dry_run: bool = False,
        mail_failures: list[str] | None = None,
    ) -> tuple[int, str | None]:
        del mail_password, dry_run
        if mail_failures is not None:
            mail_failures.append(spec.username)
        return (1010, spec.password)

    monkeypatch.setattr("ruqola.admin.cli.users.add_user", _fake_add_mail_fail)
    monkeypatch.setattr("sys.stdin", io.StringIO("SuppliedPass!77\n"))
    assert (
        cli.main(
            [
                "user",
                "add",
                "--single",
                "alice",
                "--fullname",
                "Alice",
                "--email",
                "alice@example.com",
                "--password-stdin",
                "--mail-password",
            ]
        )
        == 0
    )
    io_sup = capsys.readouterr()
    assert "SuppliedPass!77" not in io_sup.out
    assert "deliver supplied password out-of-band" in io_sup.err

    # 3. --generate-password --dry-run must NOT print an unset password.
    assert (
        cli.main(
            [
                "user",
                "add",
                "--single",
                "alice",
                "--fullname",
                "Alice",
                "--email",
                "alice@example.com",
                "--generate-password",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "password=" not in capsys.readouterr().out

    # 4. quota check --dry-run opens AdminState in read-only mode.
    _DummyState.read_only_calls.clear()
    monkeypatch.setattr("ruqola.admin.cli.AdminState", _DummyState)
    monkeypatch.setattr(
        "ruqola.admin.cli.quota.check_quotas",
        lambda **kwargs: QuotaCheckSummary(1, 0, 0, 0, 0, False, 0),
    )
    assert cli.main(["quota", "check", "--dry-run"]) == 0
    assert _DummyState.read_only_calls[-1] is True

    # 5. Attached -pVALUE and --password after '--' must also be rejected without echo.
    for bad_tail in (
        ["--", "-pTopSecret999"],
        ["--", "--password=TopSecret999"],
        ["--", "--password", "TopSecret999"],
    ):
        with pytest.raises(SystemExit) as exc_sep:
            cli.main(
                [
                    "user",
                    "add",
                    "--single",
                    "alice",
                    "--fullname",
                    "Alice",
                    "--email",
                    "alice@example.com",
                    *bad_tail,
                ]
            )
        assert exc_sep.value.code == 2
        io_sep = capsys.readouterr()
        assert "TopSecret999" not in io_sep.out and "TopSecret999" not in io_sep.err
