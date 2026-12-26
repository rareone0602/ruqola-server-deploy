"""The planning pass: who starts now, who is promised a start, who waits and why.

Every job may run MAX_RUNTIME_H (there is no -t), so a running job is
described by when it must end. Cards are whole: a user owns a card while any
of their jobs run on it and may stack more of their OWN jobs there if VRAM
allows. Nobody else may use it.
"""

from __future__ import annotations

import math

from ruqola.gpuq.scheduler.book import CardBook
from ruqola.gpuq.scheduler.model import HOUR, MAX_RUNTIME_H, Job, Running
from ruqola.gpuq.scheduler.planner import plan

CARDS4 = {0: 140.0, 1: 140.0, 2: 140.0, 3: 140.0}
CARDS3 = {0: 140.0, 1: 140.0, 2: 140.0}
CARDS2 = {0: 140.0, 1: 140.0}


def job(jid, user, gpus=1, mem=100.0, submit_h=0.0):
    return Job(id=jid, user=user, gpus=gpus, mem_gb=mem, limit_h=MAX_RUNTIME_H,
               submit_t=submit_h * HOUR)


def running(jid, user, cards, ends_h, mem=100.0):
    """A job holding `cards` that must end `ends_h` hours from time 0."""
    j = job(jid, user, len(cards), mem)
    return Running(job=j, cards=tuple(cards), start_t=(ends_h - MAX_RUNTIME_H) * HOUR)


def starts(p):
    return {s.job_id: s.cards for s in p.starts}


def resv(p):
    return {r.job_id: (r.start_t / HOUR, r.cards) for r in p.reservations}


# ---- whole cards ----------------------------------------------------------------

def test_nothing_queued_nothing_starts():
    p = plan(now=0, cards=CARDS4, running=[], queue=[], usage={})
    assert p.starts == [] and p.reservations == []


def test_a_job_starts_at_once_on_an_idle_host():
    p = plan(now=0, cards=CARDS4, running=[], queue=[job("j", "a")], usage={})
    assert starts(p) == {"j": (0,)}


def test_another_users_card_is_off_limits_so_the_job_is_promised_the_next_one():
    busy = [running("r", "v", [0], ends_h=6), running("r2", "v", [1], ends_h=9)]
    p = plan(now=0, cards=CARDS2, running=busy, queue=[job("j", "u")], usage={})
    assert starts(p) == {}
    assert resv(p) == {"j": (6.0, (0,))}


def test_own_card_is_shared_with_your_next_job_when_vram_fits():
    busy = [running("r", "u", [2], ends_h=40, mem=20)]
    p = plan(now=0, cards=CARDS4, running=busy, queue=[job("j", "u", mem=20)], usage={})
    assert starts(p) == {"j": (2,)}


def test_own_card_without_room_means_a_fresh_card():
    busy = [running("r", "u", [0], ends_h=40, mem=100)]
    p = plan(now=0, cards=CARDS4, running=busy, queue=[job("j", "u", mem=100)], usage={})
    assert starts(p) == {"j": (1,)}


def test_no_card_cap_lets_one_user_fill_an_idle_host():
    busy = [running(f"r{c}", "u", [c], ends_h=40) for c in range(3)]
    p = plan(now=0, cards=CARDS4, running=busy, queue=[job("j", "u")], usage={})
    assert starts(p) == {"j": (3,)}


def test_requests_that_can_never_fit_are_flagged_not_planned():
    queue = [job("wide", "a", gpus=5), job("fat", "b", mem=500)]
    p = plan(now=0, cards=CARDS4, running=[], queue=queue, usage={})
    assert p.starts == [] and p.reservations == []
    assert p.waiting == {"wide": "impossible", "fat": "impossible"}


def test_a_job_past_its_limit_still_blocks_its_card_until_it_is_gone():
    busy = [running("late", "x", [0], ends_h=-1)]
    p = plan(now=0, cards={0: 140.0}, running=busy, queue=[job("j", "u")], usage={})
    assert starts(p) == {}
    assert "j" in resv(p)


# ---- the starvation fix -----------------------------------------------------------

def test_a_two_gpu_job_is_not_overtaken_by_a_one_gpu_job():
    # Card 0 frees at 10 h. The 2-GPU job is promised cards 0 and 1 then; the free
    # card 1 must not go to a 1-GPU job that would still be running at 10 h.
    busy = [running("r", "x", [0], ends_h=10)]
    queue = [job("big", "b", gpus=2, submit_h=0), job("small", "c", submit_h=0.1)]
    p = plan(now=0, cards=CARDS2, running=busy, queue=queue, usage={})
    assert starts(p) == {}
    assert resv(p) == {"big": (10.0, (0, 1))}
    assert p.waiting["small"] == "queued"


def test_stacking_on_your_own_card_may_not_outlast_someone_elses_promise():
    # u's card 0 frees at 4 h and is promised to b's 2-GPU job then.
    busy = [running("r", "u", [0], ends_h=4, mem=20), running("r2", "x", [1], ends_h=4)]
    queue = [job("big", "b", gpus=2), job("stack", "u", mem=20, submit_h=0.1)]
    p = plan(now=0, cards=CARDS2, running=busy, queue=queue, usage={"u": 50})
    assert "stack" not in starts(p)
    assert resv(p)["big"] == (4.0, (0, 1))


def test_stacking_on_your_own_card_is_fine_while_nobody_is_promised_it():
    # The promise takes cards 0 and 2; u's card 1 is not part of it.
    busy = [running("x0", "x", [0], ends_h=10), running("u1", "u", [1], ends_h=30, mem=20)]
    queue = [job("big", "b", gpus=2), job("stack", "u", mem=20, submit_h=0.1)]
    p = plan(now=0, cards=CARDS3, running=busy, queue=queue, usage={"u": 50})
    assert resv(p) == {"big": (10.0, (0, 2))}
    assert starts(p) == {"stack": (1,)}


def test_only_the_first_blocked_job_gets_a_new_promise_each_pass():
    # EASY backfill: big1 is promised cards 0 and 2 at 10 h; big2 just waits.
    busy = [running("r0", "x", [0], ends_h=10), running("r1", "y", [1], ends_h=20)]
    queue = [job("big1", "b", gpus=2, submit_h=0), job("big2", "c", gpus=2, submit_h=0.1),
             job("small", "d", submit_h=0.2)]
    p = plan(now=0, cards=CARDS3, running=busy, queue=queue, usage={})
    assert set(resv(p)) == {"big1"}
    assert p.waiting["big2"] == "queued"


# ---- fairness ---------------------------------------------------------------------

def test_the_lighter_user_goes_first_even_if_they_submitted_later():
    p = plan(now=0, cards={0: 140.0}, running=[],
             queue=[job("heavy", "h", submit_h=0), job("light", "l", submit_h=1)],
             usage={"h": 100.0, "l": 1.0})
    assert starts(p) == {"light": (0,)}


def test_equal_usage_falls_back_to_first_come_first_served():
    p = plan(now=0, cards={0: 140.0}, running=[],
             queue=[job("second", "b", submit_h=1), job("first", "a", submit_h=0)],
             usage={})
    assert starts(p) == {"first": (0,)}


def test_least_usage_wins_without_a_per_pass_turn_counter():
    queue = [job("a1", "a", submit_h=0), job("a2", "a", submit_h=0.1), job("b1", "b", submit_h=0.2)]
    p = plan(now=0, cards=CARDS2, running=[], queue=queue, usage={"a": 0.0, "b": 50.0})
    assert set(starts(p)) == {"a1", "a2"}


# ---- measured VRAM ----------------------------------------------------------------

def test_measured_free_vram_decides_stacking_on_your_own_card():
    # u declared 120 GB but really uses far less; nvidia-smi says 100 GB are free.
    busy = [running("r", "u", [0], ends_h=40, mem=120)]
    p = plan(now=0, cards=CARDS2, running=busy, queue=[job("j", "u", mem=100)], usage={},
             free_gb={0: 100.0, 1: 140.0})
    assert starts(p) == {"j": (0,)}


def test_measured_free_vram_can_also_forbid_a_stack_the_declarations_allow():
    busy = [running("r", "u", [0], ends_h=40, mem=20)]
    p = plan(now=0, cards=CARDS2, running=busy, queue=[job("j", "u", mem=20)], usage={},
             free_gb={0: 10.0, 1: 140.0})
    assert starts(p) == {"j": (1,)}


# ---- promises are kept ------------------------------------------------------------

def test_a_promise_once_made_is_kept_when_a_lighter_user_arrives():
    # Without this, a 2-GPU job lost its promise to each lighter 1-GPU
    # arrival in turn and starved in the trace replay.
    busy = [running("x", "x", [0], ends_h=10), running("y", "y", [1], ends_h=5)]
    queue = [job("big", "h", gpus=2, submit_h=0), job("light", "l", submit_h=1)]
    p = plan(now=1 * HOUR, cards=CARDS2, running=busy, queue=queue,
             usage={"h": 100.0, "l": 0.0}, promised=("big",))
    assert resv(p) == {"big": (10.0, (0, 1))}
    assert p.waiting["light"] == "queued"


def test_after_eight_hours_older_jobs_pass_fresh_users_in_arrival_order():
    queue = [job("old", "a", 2), job("next", "b", 2, submit_h=1), job("new", "c", submit_h=9)]
    p = plan(9 * HOUR, CARDS2, [], queue, {"a": 300, "b": 100})
    assert starts(p) == {"old": (0, 1)}
    assert set(resv(p)) == {"next"}


def test_only_the_oldest_job_of_each_user_without_cards_is_promoted():
    busy = [running("held", "active", [0], ends_h=10)]
    queue = [job("active", "active"), job("later", "idle", submit_h=1),
             job("oldest", "idle", submit_h=0.5), job("fresh", "new", submit_h=9)]
    p = plan(9 * HOUR, CARDS3, busy, queue, {"active": 50, "idle": 100})
    assert list(starts(p)) == ["oldest", "fresh"]


def test_only_multi_card_jobs_keep_their_promise():
    # A 1-card job starts on the first card that frees, so it cannot starve the
    # way a 2-card job can; letting fair-share reorder it keeps light users fast.
    busy = [running("x", "x", [0], ends_h=10)]
    queue = [job("heavy1", "h", submit_h=0), job("light1", "l", submit_h=0.5)]
    p = plan(now=1 * HOUR, cards={0: 140.0}, running=busy, queue=queue,
             usage={"h": 100.0, "l": 0.0}, promised=("heavy1",))
    assert set(resv(p)) == {"light1"}
    assert p.waiting["heavy1"] == "queued"


# ---- joining your own cards (--devices) -----------------------------------------

def joining(jid, user, cards, ends_h, mem=4.0, now_h=0.0):
    """A job joining `user`'s own `cards`, whose hold ends `ends_h` from time 0."""
    return Job(id=jid, user=user, gpus=len(cards), mem_gb=mem, limit_h=ends_h - now_h,
               submit_t=now_h * HOUR, join=tuple(cards))


def test_a_join_starts_on_your_card_even_when_it_is_promised_to_someone_ahead():
    busy = [running("mine", "u", [0], ends_h=8)] + [
        running(f"r{c}", "v", [c], ends_h=30) for c in (1, 2, 3)]
    free = {0: 80.0, 1: 0.0, 2: 0.0, 3: 0.0}
    use = {"u": 50.0, "w": 5.0}
    stack = job("stack", "u", mem=4.0)                     # -m alone: may run 48 h
    p = plan(now=0, cards=CARDS4, running=busy, queue=[job("w1", "w"), stack], usage=use,
             free_gb=free)
    assert starts(p) == {} and resv(p)["w1"] == (8.0, (0,))
    p = plan(now=0, cards=CARDS4, running=busy, queue=[job("w1", "w"), joining("j", "u", [0], 8)],
             usage=use, free_gb=free)
    assert starts(p) == {"j": (0,)} and resv(p)["w1"] == (8.0, (0,))


def test_a_join_waits_for_room_on_its_cards_and_never_takes_another():
    busy = [running("mine", "u", [0], ends_h=8)]
    p = plan(now=0, cards=CARDS2, running=busy, queue=[joining("j", "u", [0], 8, mem=10.0)],
             usage={}, free_gb={0: 6.0, 1: 140.0})
    assert starts(p) == {} and p.waiting == {"j": "room"} and p.reservations == []


def test_whole_card_means_no_other_jobs_even_with_full_measured_vram():
    pending = job("j", "u", mem=None)
    busy = [running("r", "u", [0], ends_h=1)]
    p = plan(0, {0: 140., 1: 40.}, busy, [pending], {}, free_gb={0: 140., 1: 40.})
    assert starts(p) == {"j": (1,)}


def test_an_incomplete_free_map_never_falls_back_to_capacity():
    p = plan(0, CARDS2, [], [job("big", "u", gpus=2)], {}, free_gb={1: 140.})
    assert not p.starts and not p.reservations


def test_zero_limit_job_never_steals_another_users_busy_card():
    busy = [running("r", "v", [0], ends_h=10)]
    zero = Job("z", "u", gpus=1, mem_gb=100.0, limit_h=0.0, submit_t=0.0)
    p = plan(0, {0: 140.0}, busy, [zero], {})
    assert starts(p) == {}
    assert resv(p) == {"z": (10.0, (0,))}


def test_reserve_ignores_non_future_span_end_times():
    book = CardBook({0: 140.0}, [], now=0.0)
    zero = Job("z", "u", gpus=1, mem_gb=100.0, limit_h=0.0, submit_t=0.0)
    book.add(zero, (0,), 0.0)
    assert book.reserve(job("w", "v", gpus=1, mem=100.0)) is None


def test_degenerate_gpu_memory_and_limit_requests_are_impossible():
    queue = [
        Job("zero_gpu", "a", gpus=0, mem_gb=10.0, limit_h=1.0, submit_t=0.0),
        Job("neg_gpu", "a", gpus=-1, mem_gb=10.0, limit_h=1.0, submit_t=0.0),
        Job("zero_mem", "a", gpus=1, mem_gb=0.0, limit_h=1.0, submit_t=0.0),
        Job("neg_mem", "a", gpus=1, mem_gb=-5.0, limit_h=1.0, submit_t=0.0),
        Job("nan_mem", "a", gpus=1, mem_gb=math.nan, limit_h=1.0, submit_t=0.0),
        Job("neg_lim", "a", gpus=1, mem_gb=10.0, limit_h=-1.0, submit_t=0.0),
        Job("inf_lim", "a", gpus=1, mem_gb=10.0, limit_h=math.inf, submit_t=0.0),
    ]
    p = plan(0, CARDS2, [], queue, {})
    assert p.starts == []
    assert p.reservations == []
    assert p.waiting == {j.id: "impossible" for j in queue}


def test_join_targeting_missing_or_undersized_card_is_impossible():
    busy = [running("mine", "u", [0], ends_h=8, mem=10.0)]
    queue = [
        joining("too_big", "u", [0], 8, mem=80.0),
        joining("missing_card", "u", [9], 8, mem=4.0),
        Job("dup_cards", "u", gpus=2, mem_gb=4.0, limit_h=8.0, submit_t=0.0, join=(0, 0)),
    ]
    p = plan(0, {0: 40.0, 1: 140.0}, busy, queue, {}, free_gb={0: 30.0, 1: 140.0})
    assert p.starts == []
    assert p.reservations == []
    assert p.waiting == {j.id: "impossible" for j in queue}


def test_impossible_job_does_not_steal_idle_users_eight_hour_promotion():
    queue = [
        job("impossible", "u", gpus=5, submit_h=0),
        job("valid_old", "u", gpus=1, submit_h=0.5),
        job("fresh", "v", gpus=1, submit_h=9),
    ]
    p = plan(9 * HOUR, {0: 140.0}, [], queue, {"u": 100.0, "v": 0.0})
    assert starts(p) == {"valid_old": (0,)}
    assert p.waiting["impossible"] == "impossible"


def test_join_job_does_not_steal_idle_users_eight_hour_promotion():
    queue = [
        joining("old_join", "u", [0], ends_h=12, mem=10.0, now_h=0),
        job("valid_old", "u", gpus=1, submit_h=0.5),
        job("fresh", "v", gpus=1, submit_h=9),
    ]
    p = plan(
        9 * HOUR,
        CARDS2,
        [],
        queue,
        {"u": 100.0, "v": 0.0},
        free_gb={0: 0.0, 1: 140.0},
    )
    assert starts(p) == {"valid_old": (1,)}
    assert p.waiting["old_join"] == "room"
