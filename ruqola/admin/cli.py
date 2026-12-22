"""Administrator CLI dispatcher for ruqola-admin."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ruqola import deploy
from ruqola.admin import gpuq_ops, quota, scratch, users
from ruqola.admin.state import AdminState
from ruqola.mail import Mailer, MailError
from ruqola.policy import PATHS
from ruqola.sysops import SysOpsError

_DEFAULT_SOURCE = Path(__file__).resolve().parents[2]
_DOMAIN_ERRORS = (
    deploy.DeployError,
    users.UserAdminError,
    quota.QuotaError,
    scratch.ScratchCleanupError,
    gpuq_ops.GpuqOpsError,
    MailError,
    SysOpsError,
)
_VALUE_FLAGS = frozenset({"--single", "--csv", "--fullname", "--email", "--ssh-key"})


class _StrictArgumentParser(argparse.ArgumentParser):
    """ArgumentParser with allow_abbrev=False so --password is never aliased."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def _reject_cli_password_flags(raw_argv: list[str]) -> None:
    if raw_argv[:2] != ["user", "add"]:
        return
    skip = False
    for tok in raw_argv[2:]:
        if skip:
            skip = False
            continue
        if tok in _VALUE_FLAGS:
            skip = True
            continue
        if (
            tok in {"--password", "-p"}
            or tok.startswith("--password=")
            or (tok.startswith("--password") and tok != "--password-stdin")
            or (tok.startswith("-p") and not tok.startswith("--"))
        ):
            print("Refused password argument on CLI; use --password-stdin or CSV.", file=sys.stderr)
            raise SystemExit(2)


def _add_deploy_user_parsers(
    deploy_p: argparse.ArgumentParser, user_p: argparse.ArgumentParser
) -> None:
    dsub = deploy_p.add_subparsers(dest="action")
    for verb in ("plan", "diff", "doctor", "apply"):
        p = dsub.add_parser(verb)
        p.add_argument("--source", type=Path, default=_DEFAULT_SOURCE)
        p.add_argument("--root", type=Path, default=Path("/"))
        p.add_argument("--json", action="store_true")
        if verb == "apply":
            p.add_argument("--no-systemctl", action="store_true")
    p_bun = dsub.add_parser("bundle")
    p_bun.add_argument("--source", type=Path, default=_DEFAULT_SOURCE)
    p_bun.add_argument("--output-dir", type=Path, default=Path("."))
    p_bun.add_argument("--json", action="store_true")

    usub = user_p.add_subparsers(dest="action")
    p_add = usub.add_parser("add")
    m = p_add.add_mutually_exclusive_group(required=True)
    m.add_argument("--single")
    m.add_argument("--csv", type=Path)
    for flag in ("--fullname", "--email", "--ssh-key"):
        p_add.add_argument(flag)
    pw = p_add.add_mutually_exclusive_group()
    pw.add_argument("--password-stdin", action="store_true")
    pw.add_argument("--generate-password", action="store_true")
    p_add.add_argument("--mail-password", action="store_true")
    p_add.add_argument("--dry-run", action="store_true")

    p_del = usub.add_parser("del")
    dm = p_del.add_mutually_exclusive_group(required=True)
    dm.add_argument("--single")
    dm.add_argument("--csv", type=Path)
    p_del.add_argument("--no-backup", action="store_true")
    p_del.add_argument("--yes", action="store_true")
    usub.add_parser("list").add_argument("--json", action="store_true")


def _add_ops_parsers(
    scratch_p: argparse.ArgumentParser,
    quota_p: argparse.ArgumentParser,
    gpuq_p: argparse.ArgumentParser,
    mail_p: argparse.ArgumentParser,
) -> None:
    ssub = scratch_p.add_subparsers(dest="action")
    p_cl = ssub.add_parser("cleanup")
    p_cl.add_argument("--dry-run", action="store_true")
    p_cl.add_argument("--allow-large-delete", action="store_true")
    p_cl.add_argument("--json", action="store_true")
    p_rm = ssub.add_parser("readme")
    p_rm.add_argument("--write", action="store_true")
    p_rm.add_argument("--target", type=Path, default=PATHS.scratch_readme)

    qsub = quota_p.add_subparsers(dest="action")
    p_ck = qsub.add_parser("check")
    p_ck.add_argument("--dry-run", action="store_true")
    p_ck.add_argument("--json", action="store_true")
    qsub.add_parser("status").add_argument("--json", action="store_true")

    gsub = gpuq_p.add_subparsers(dest="action")
    gsub.add_parser("confine")
    gsub.add_parser("smoke")
    p_cfg = gsub.add_parser("config")
    p_cfg.add_argument("--socket", default=None)
    p_cfg.add_argument("--json", action="store_true")
    p_dr = gsub.add_parser("drain")
    p_dr.add_argument("--uid", type=int, required=True)
    p_dr.add_argument("--resume", action="store_true")
    p_dr.add_argument("--timeout", type=float, default=30.0)
    p_dr.add_argument("--socket", default=None)
    p_dr.add_argument("--json", action="store_true")

    p_mt = mail_p.add_subparsers(dest="action").add_parser("test")
    p_mt.add_argument("--to", default=None)
    p_mt.add_argument("--config", type=Path, default=PATHS.smtp_config)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser for ruqola-admin."""
    parser = _StrictArgumentParser(prog="ruqola-admin", description="Ruqola host admin CLI.")
    sub = parser.add_subparsers(dest="group", parser_class=_StrictArgumentParser)
    _add_deploy_user_parsers(sub.add_parser("deploy"), sub.add_parser("user"))
    _add_ops_parsers(
        sub.add_parser("scratch"),
        sub.add_parser("quota"),
        sub.add_parser("gpuq"),
        sub.add_parser("mail"),
    )
    return parser


def cmd_deploy_plan(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin deploy plan'."""
    plan = deploy.plan_deploy(source_root=args.source, dest_root=args.root)
    if args.json:
        print(json.dumps(asdict(plan), indent=2))
    else:
        print(f"release: {plan.release_id}")
        for i in plan.items:
            print(f"{i.status:8s} {i.kind:8s} {i.target}" + (f" ({i.detail})" if i.detail else ""))
    return 1 if plan.has_changes else 0


def cmd_deploy_diff(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin deploy diff'."""
    has_drift, text = deploy.diff_deploy(source_root=args.source, dest_root=args.root)
    if args.json:
        print(json.dumps({"has_drift": has_drift, "diff": text}, indent=2))
    elif has_drift:
        sys.stdout.write(text)
    else:
        print("No drift.")
    return 1 if has_drift else 0


def cmd_deploy_apply(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin deploy apply'."""
    run_sys = (not args.no_systemctl) and args.root.resolve() == Path("/")
    r = deploy.apply_deploy(source_root=args.source, dest_root=args.root, run_systemctl=run_sys)
    if args.json:
        print(
            json.dumps(
                {
                    "release_id": r.release_id,
                    "release_path": str(r.release_path),
                    "backup_dir": str(r.backup_dir) if r.backup_dir else None,
                    "changed_count": r.changed_count,
                    "units_changed": r.units_changed,
                    "gpuqd_restarted": r.gpuqd_restarted,
                },
                indent=2,
            )
        )
    else:
        print(
            f"Applied {r.release_id}: {r.changed_count} change(s), "
            f"units_changed={r.units_changed}, gpuqd_restarted={r.gpuqd_restarted}"
        )
        if r.backup_dir:
            print(f"Backup: {r.backup_dir}")
    return 0


def cmd_deploy_doctor(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin deploy doctor'."""
    checks = deploy.run_doctor(source_root=args.source, dest_root=args.root)
    if args.json:
        print(json.dumps([asdict(c) for c in checks], indent=2))
    else:
        for c in checks:
            print(f"{'PASS' if c.ok else 'FAIL'}  {c.name:30s}  {c.detail}")
    return 0 if all(c.ok for c in checks) else 1


def cmd_deploy_bundle(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin deploy bundle'."""
    bundle, sha = deploy.build_bundle(source_root=args.source, output_dir=args.output_dir)
    if args.json:
        print(json.dumps({"bundle": str(bundle), "sha256sums": str(sha)}, indent=2))
    else:
        print(f"Bundle: {bundle}\nSHA256SUMS: {sha}")
    return 0


def _emit_user(
    u: str, uid: int, pw: str | None, *, gen: bool, mail_pw: bool, failed: bool, dry: bool
) -> None:
    show = not dry and pw is not None and gen and (not mail_pw or failed)
    print(f"{u}\tuid={uid}\tpassword={pw}" if show else f"{u}\tuid={uid}", flush=True)
    if mail_pw and failed:
        note = (
            "generated password printed above."
            if show
            else "deliver supplied password out-of-band."
        )
        print(f"Warning: welcome email failed for {u}; {note}", file=sys.stderr, flush=True)


def cmd_user_add(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin user add'."""
    if args.csv is not None:
        single_opts = (
            args.fullname, args.email, args.ssh_key, args.password_stdin, args.generate_password
        )
        if any(single_opts):
            print("Refused --csv combined with single-user flags", file=sys.stderr)
            return 2
        gen_set: set[str] = set()
        fails: list[str] = []

        def _on_created(u: str, uid: int, pw: str | None) -> None:
            _emit_user(
                u, uid, pw, gen=u in gen_set, mail_pw=args.mail_password,
                failed=u in fails, dry=args.dry_run,
            )

        users.add_users_from_csv(
            args.csv, mail_password=args.mail_password, dry_run=args.dry_run,
            generated_users=gen_set, mail_failures=fails, on_created=_on_created,
        )
        return 0
    if not args.fullname or not args.email:
        print("Refused --single without --fullname and --email", file=sys.stderr)
        return 2
    pw: str | None = None
    if args.password_stdin:
        pw = sys.stdin.readline().rstrip("\r\n")
        if not pw:
            print("Refused --password-stdin: empty password on stdin", file=sys.stderr)
            return 2
    elif args.generate_password:
        pw = secrets.token_urlsafe(18)
    spec = users.UserAddSpec(args.single, args.fullname, args.email, pw, args.ssh_key)
    fails_one: list[str] = []
    uid, pw_used = users.add_user(
        spec, mail_password=args.mail_password, dry_run=args.dry_run, mail_failures=fails_one
    )
    gen = not args.password_stdin and (args.generate_password or args.ssh_key is None)
    _emit_user(
        args.single, uid, pw_used, gen=gen, mail_pw=args.mail_password,
        failed=args.single in fails_one, dry=args.dry_run,
    )
    return 0


def cmd_user_del(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin user del'."""
    targets = [args.single] if args.single is not None else users.read_delete_csv(args.csv)
    if not args.yes:
        if not sys.stdin.isatty():
            print("Refused user deletion without --yes", file=sys.stderr)
            return 2
        if input(f"Delete {', '.join(targets)}? [y/N]: ").strip().lower() not in {"y", "yes"}:
            print("Aborted", file=sys.stderr)
            return 1
    for u in users.delete_users(targets, skip_backup=args.no_backup):
        print(f"deleted\t{u}")
    return 0


def cmd_user_list(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin user list'."""
    with AdminState(PATHS.ruqola_state_dir, read_only=True) as state:
        records = users.list_users(state=state)
    if args.json:
        print(json.dumps(records, indent=2))
    else:
        print(f"{'USERNAME':16s} {'UID':>6s} {'ADMIN':5s} {'EMAIL':30s} FULLNAME")
        for r in records:
            print(
                f"{r['username']!s:16s} {int(str(r['uid'])):6d} "
                f"{'yes' if r.get('admin') else 'no':5s} {r.get('email') or '-'!s:30s} "
                f"{r['fullname']}"
            )
    return 0


def cmd_scratch_cleanup(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin scratch cleanup'."""
    s = scratch.run_cleanup(
        mailer=Mailer.from_path(dry_run=args.dry_run),
        dry_run=args.dry_run,
        allow_large_delete=args.allow_large_delete,
    )
    if args.json:
        print(json.dumps(asdict(s), indent=2))
    else:
        print(
            f"warned_files={s.warned_files} warned_users={s.warned_users} "
            f"would_delete_files={s.would_delete_files} would_delete_bytes={s.would_delete_bytes} "
            f"deleted_files={s.deleted_files} deleted_bytes={s.deleted_bytes} "
            f"deleted_dirs={s.deleted_dirs} degraded_warn_only={s.degraded_warn_only} "
            f"errors={s.errors}"
        )
    return 1 if s.errors > 0 else 0


def cmd_scratch_readme(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin scratch readme'."""
    text = scratch.write_scratch_readme(target=args.target, dry_run=not args.write)
    print(f"Wrote {args.target}") if args.write else sys.stdout.write(text)
    return 0


def cmd_quota_check(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin quota check'."""
    with AdminState(PATHS.ruqola_state_dir, read_only=args.dry_run) as state:
        s = quota.check_quotas(state=state, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(asdict(s), indent=2))
    else:
        print(
            f"checked={s.checked} over_soft={s.over_soft} notified={s.notified} "
            f"throttled={s.throttled} skipped_no_email={s.skipped_no_email} "
            f"mail_disabled={s.mail_disabled} disk_alerts={s.disk_alerts} failed={s.failed}"
        )
    return 1 if s.failed > 0 else 0


def cmd_quota_status(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin quota status'."""
    rows = quota.query_quotas()
    if args.json:
        print(json.dumps([asdict(r) for r in rows], indent=2))
    else:
        print(
            f"{'USER':16s} {'USED_KB':>12s} {'SOFT_KB':>12s} {'HARD_KB':>12s} {'OVER':5s} GRACE_S"
        )
        for r in rows:
            g = "-" if r.grace_remaining_s is None else f"{r.grace_remaining_s:.0f}"
            print(
                f"{r.username:16s} {r.used_kb:12d} {r.soft_kb:12d} {r.hard_kb:12d} "
                f"{'yes' if r.over_soft else 'no':5s} {g}"
            )
    return 0


def cmd_gpuq_config(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin gpuq config'."""
    cfg = gpuq_ops.query_daemon_config(socket_path=args.socket)
    if args.json:
        print(json.dumps(cfg, indent=2))
    else:
        for k, v in sorted(cfg.items()):
            print(f"{k}={v}")
    return 0 if cfg.get("ok") is True else 1


def cmd_gpuq_drain(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin gpuq drain'."""
    rep = gpuq_ops.drain_uid(
        args.uid, socket_path=args.socket, resume=args.resume, timeout_s=args.timeout
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    elif rep.get("ok") is True:
        print(f"uid={args.uid} draining={rep.get('draining')}")
    else:
        print(str(rep.get("error", "Drain failed")), file=sys.stderr)
    return 0 if rep.get("ok") is True else 1


def cmd_mail_test(args: argparse.Namespace) -> int:
    """Execute 'ruqola-admin mail test'."""
    mailer = Mailer.from_path(args.config)
    if not mailer.enabled:
        print(f"Mail delivery is disabled: {str(args.config)!r} is not configured", file=sys.stderr)
        return 1
    recipient = args.to or mailer.admin_email
    if not recipient:
        print("Missing --to recipient address", file=sys.stderr)
        return 2
    mailer.send_address(
        recipient, "[ruqola] SMTP test", "This is a test message from ruqola-admin mail test.\n"
    )
    print(f"Sent test email to {recipient}")
    return 0


_HANDLERS: dict[tuple[str, str], Callable[[argparse.Namespace], int]] = {
    ("deploy", "plan"): cmd_deploy_plan,
    ("deploy", "diff"): cmd_deploy_diff,
    ("deploy", "apply"): cmd_deploy_apply,
    ("deploy", "doctor"): cmd_deploy_doctor,
    ("deploy", "bundle"): cmd_deploy_bundle,
    ("user", "add"): cmd_user_add,
    ("user", "del"): cmd_user_del,
    ("user", "list"): cmd_user_list,
    ("scratch", "cleanup"): cmd_scratch_cleanup,
    ("scratch", "readme"): cmd_scratch_readme,
    ("quota", "check"): cmd_quota_check,
    ("quota", "status"): cmd_quota_status,
    ("gpuq", "config"): cmd_gpuq_config,
    ("gpuq", "drain"): cmd_gpuq_drain,
    ("mail", "test"): cmd_mail_test,
}


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for ruqola-admin CLI."""
    raw = list(sys.argv[1:] if argv is None else argv)
    _reject_cli_password_flags(raw)
    if len(raw) >= 2 and raw[0] == "gpuq" and raw[1] in {"confine", "smoke"}:
        extra = raw[3:] if len(raw) > 2 and raw[2] == "--" else raw[2:]
        return gpuq_ops.run_confine(extra) if raw[1] == "confine" else gpuq_ops.run_smoke(extra)
    parser = build_parser()
    args = parser.parse_args(raw)
    handler = _HANDLERS.get((str(getattr(args, "group", "")), str(getattr(args, "action", ""))))
    if handler is None:
        parser.print_help(sys.stderr)
        return 2
    try:
        return handler(args)
    except _DOMAIN_ERRORS as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
