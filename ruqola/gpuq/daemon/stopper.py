"""Report outside GPU use by default; stop only explicitly enrolled user-slice logins."""

from __future__ import annotations

import os
import signal
import socket
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ruqola.gpuq.daemon.holders import username
from ruqola.gpuq.daemon.nvsmi import Card, read_cards, read_procs
from ruqola.gpuq.daemon.procinfo import ProcInfo, read_proc
from ruqola.gpuq.daemon.runner import STOP_GRACE_S
from ruqola.policy import GPUQ, PATHS, USERS

UntrackedRow = tuple[str, int, int, float, list[int]]
_SeenKey = tuple[int, str, str, bool, bool]
STOP_MAIL_COOLDOWN_S = 3600.0
REPORT_MAIL_COOLDOWN_S = 6 * 3600.0


class Stopper:
    """Track outside GPU processes per (uid, card_uuid), alert users, and signal offenders."""

    def __init__(
        self,
        config: str | Path = PATHS.etc_dir,
        *,
        mailer: Any = None,
        host: str | None = None,
    ) -> None:
        self.config: Path = Path(config)
        self.mailer: Any = mailer
        self.host: str = host or socket.gethostname()
        self.seen: dict[_SeenKey, tuple[float, float | None]] = {}
        self._last_stop_mail: dict[int, float] = {}
        self._last_report_mail: dict[int, float] = {}

    def reset(self) -> None:
        """Clear observed outside-process tracking after a daemon observation pause."""
        self.seen.clear()

    def enrolled(self) -> set[str]:
        """Return logins (or '*') opted into stopping, or empty set when report-only."""
        try:
            if not (self.config / PATHS.report_only.name).exists():
                enforce_path = self.config / PATHS.enforce_users.name
                return set(enforce_path.read_text(encoding="utf-8").split())
        except (OSError, UnicodeError):
            pass
        return set()

    def _is_enrolled(self, user: str, users: set[str]) -> bool:
        return "*" in users or user in users

    def _is_human_user_slice(self, info: ProcInfo, user: str) -> bool:
        return (
            bool(info.uid)
            and not user.isdecimal()
            and info.cgroup.startswith(f"/user.slice/user-{info.uid}.slice/")
        )

    def _is_eligible(self, proc: str, info: ProcInfo, user: str, users: set[str]) -> bool:
        return (
            proc == "/proc"
            and self._is_human_user_slice(info, user)
            and self._is_enrolled(user, users)
        )

    def _send_outside_mail(
        self,
        now: float,
        uid: int,
        user: str,
        entries: list[tuple[int, int, int]],
        *,
        stopped: bool,
    ) -> None:
        if self.mailer is None or not getattr(self.mailer, "enabled", False):
            return
        cache = self._last_stop_mail if stopped else self._last_report_mail
        cooldown = STOP_MAIL_COOLDOWN_S if stopped else REPORT_MAIL_COOLDOWN_S
        last = cache.get(uid)
        if last is not None and 0.0 <= (now - last) < cooldown:
            return
        cache[uid] = now
        details = "\n".join(f"  - PID {pid} on GPU {card} ({mb} MiB)" for pid, card, mb in entries)
        if stopped:
            subject = f"[gpuq] stopped your GPU process on {self.host}"
            lead = (
                f"Your GPU process(es) running outside gpuq on {self.host} were sent SIGTERM "
                f"after {GPUQ.outside_grace_s} s:\n\n{details}\n\n"
            )
        else:
            subject = f"[gpuq] GPU used outside gpuq on {self.host}"
            lead = (
                f"GPU process(es) under your account on {self.host} are running outside gpuq "
                f"and blocking scheduling on those card(s):\n\n{details}\n\n"
            )
        body = (
            f"{lead}"
            "Please run all GPU workloads through gpuq:\n"
            "  gpuq submit -- <command>\n"
            "  gpuq shell\n\n"
            f"Documentation: {USERS.docs_url}\n"
        )
        self.mailer.send(user, subject, body)

    def _enforce_group(
        self,
        now: float,
        uid: int,
        uuid: str,
        user: str,
        group: list[tuple[ProcInfo, int, int]],
        sent: float | None,
        binary: str | None,
        log: Callable[[str], object],
    ) -> tuple[bool, float | None]:
        sig = signal.SIGTERM if sent is None else signal.SIGKILL
        signalled: list[tuple[int, int, int]] = []
        for info, card, mb in group:
            res = self._signal(info, card, uuid, user, sig, binary)
            if res is None:
                return (False, sent)
            if res:
                signalled.append((info.pid, card, mb))
                log(f"{sig.name} to {user} pid {info.pid} GPU {card}")
        if signalled:
            sent = now
            if sig == signal.SIGTERM:
                self._send_outside_mail(now, uid, user, signalled, stopped=True)
        return (True, sent)

    def observe(
        self,
        now: float,
        outside: Mapping[tuple[ProcInfo, int], int],
        cards: Mapping[int, Card],
        proc: str,
        binary: str | None,
        log: Callable[[str], object],
    ) -> list[UntrackedRow] | None:
        """Observe outside GPU processes, notify users, and signal enrolled offenders."""
        users = self.enrolled()
        groups: dict[_SeenKey, list[tuple[ProcInfo, int, int]]] = {}
        for (info, card), mb in outside.items():
            user = username(info.uid)
            uuid = cards[card].uuid
            is_human = self._is_human_user_slice(info, user)
            eligible = self._is_eligible(proc, info, user, users)
            key: _SeenKey = (info.uid, uuid, user, is_human, eligible)
            groups.setdefault(key, []).append((info, card, mb))

        current: dict[_SeenKey, tuple[float, float | None]] = {}
        rows: list[UntrackedRow] = []
        for key, group in groups.items():
            uid, uuid, user, is_human, eligible = key
            prev_first, sent = self.seen.get(key, (now, None))
            first = min(now, prev_first)
            if sent is not None and now < sent:
                sent = now
            if key not in self.seen:
                first_info, first_card, first_mb = group[0]
                log(f"outside gpuq: {user} pid {first_info.pid} GPU {first_card} ({first_mb} MiB)")
            for info, card, mb in group:
                rows.append((user, card, mb, first, [info.pid]))
            if not eligible:
                if is_human and now - first >= GPUQ.outside_grace_s:
                    entries = [(i.pid, c, m) for i, c, m in group]
                    self._send_outside_mail(now, uid, user, entries, stopped=False)
                current[key] = (first, None)
                continue
            if now - first >= GPUQ.outside_grace_s and (sent is None or now - sent >= STOP_GRACE_S):
                ok, sent = self._enforce_group(now, uid, uuid, user, group, sent, binary, log)
                if not ok:
                    return None
            current[key] = (first, sent)

        self.seen = current
        return rows

    def _signal(
        self,
        info: ProcInfo,
        card: int,
        uuid: str,
        user: str,
        sig: signal.Signals,
        binary: str | None,
    ) -> bool | None:
        try:
            fd = os.pidfd_open(info.pid)
        except OSError:
            return False
        try:
            cards = read_cards(binary)
            if not cards or card not in cards or cards[card].uuid != uuid:
                return None
            procs = read_procs(cards, binary)
            if procs is None:
                return None
            if (
                not any(p.pid == info.pid and p.card == card for p in procs)
                or read_proc(info.pid) != info
                or username(info.uid) != user
                or not self._is_enrolled(user, self.enrolled())
            ):
                return False
            try:
                signal.pidfd_send_signal(fd, sig)
            except OSError:
                return False
            return True
        finally:
            os.close(fd)
