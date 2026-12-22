"""Fair-share history from the previous gpuq's ledger (usage.jsonl), read-only.

Rule 1 needs each user's card-hours held, fading by half each week. The ledger
already records every finished job; the jobs still running add their time so far.
"""
import json
import math

import pytest

from ruqola.gpuq.daemon.history import history, usage
from ruqola.gpuq.daemon.store import Store
from ruqola.gpuq.scheduler.model import HOUR, Job, Running

T0 = 1_790_000_000.0          # an arbitrary epoch in 2026


def iso(t):
    from datetime import datetime
    return datetime.fromtimestamp(t).isoformat(timespec="seconds")


def end(jid, user, cards, start, stop, **kw):
    r = {"v": 2, "event": "end", "id": jid, "user": user, "gpus": list(cards),
         "started_at": iso(start), "ended_at": iso(stop)}
    r.update(kw)
    return json.dumps(r)


def write(path, *lines):
    path.write_text("".join(line + "\n" for line in lines))


def read(tmp_path):
    store = Store(tmp_path)
    store.prepare()
    runs = list(history(store))
    store.close()
    return runs


def test_finished_jobs_become_runs(tmp_path):
    write(tmp_path / "usage.jsonl",
          end(1, "alice", [1, 2], T0, T0 + HOUR),
          json.dumps({"v": 2, "event": "cancelled", "id": 2, "user": "alice", "at": iso(T0)}),
          json.dumps({"v": 2, "event": "rejected", "user": "alice", "at": iso(T0)}))
    [(run, stop)] = read(tmp_path)
    assert (run.job.user, run.cards, run.start_t, stop) == ("alice", (1, 2), T0, T0 + HOUR)


def test_legacy_records_without_an_event_count_as_finished_jobs(tmp_path):
    write(tmp_path / "usage.jsonl",
          json.dumps({"id": 1, "user": "a", "gpus": [0], "started_at": iso(T0),
                      "ended_at": iso(T0 + HOUR)}))
    assert len(read(tmp_path)) == 1


def test_a_corrupt_legacy_line_is_skipped(tmp_path):
    # The live ledger has one: two writers interleaved on line 1507.
    write(tmp_path / "usage.jsonl",
          end(1, "a", [0], T0, T0 + HOUR),
          '{"v":2,"event":"end","id":7,"us{"v":2,"event":"end"',
          end(2, "b", [1], T0, T0 + HOUR),
          end(3, "c", [], T0, T0 + HOUR),                 # no cards: nothing held
          end(4, "d", [2], T0 + HOUR, T0))                # ends before it starts
    assert [r.job.user for r, _ in read(tmp_path)] == ["a", "b"]


def test_rotated_ledgers_are_read_oldest_first(tmp_path):
    write(tmp_path / "usage-2026-01.jsonl", end(1, "old", [0], T0, T0 + HOUR))
    write(tmp_path / "usage.jsonl", end(2, "new", [0], T0 + HOUR, T0 + 2 * HOUR))
    assert [r.job.user for r, _ in read(tmp_path)] == ["old", "new"]


def test_a_missing_ledger_is_no_history(tmp_path):
    assert read(tmp_path) == []


def _running(user, cards, start):
    return Running(Job("r", user, len(cards), 10.0, 48.0, start), tuple(cards), start)


def _k(h, half_life=168.0):
    return half_life / math.log(2) * (1 - 2 ** (-h / half_life))


def test_a_running_job_counts_its_time_so_far(tmp_path):
    u = usage([], [_running("a", [0, 1], T0)], now=T0 + 2 * HOUR)
    assert u["a"] == pytest.approx(2 * _k(2.0))

