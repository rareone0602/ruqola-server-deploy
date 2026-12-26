"""Fair-share accounting: what a user has recently cost everyone else.

The unit is card-hours HELD: a card someone owns is a card nobody else can use,
however many of the owner's jobs are stacked on it. Old usage fades with a
half-life, so yesterday's heavy week does not follow you forever.
"""
from __future__ import annotations

import math

import pytest

from ruqola.gpuq.scheduler.fairshare import UsageMeter, decayed_usage, held_intervals
from ruqola.gpuq.scheduler.model import HOUR, Job, Running


def run(user, cards, start_h, end_h=None, jid=None):
    """A job that held `cards` from start_h to end_h (None = still running)."""
    job = Job(id=jid or f"{user}-{start_h}", user=user, gpus=len(cards),
              mem_gb=10, limit_h=48, submit_t=start_h * HOUR)
    return Running(job=job, cards=tuple(cards), start_t=start_h * HOUR), (
        None if end_h is None else end_h * HOUR)


def test_one_card_for_one_hour_costs_one_card_hour_without_decay():
    usage = decayed_usage(held_intervals([run("a", [0], 0, 1)], now=1 * HOUR),
                          now=1 * HOUR, half_life_h=math.inf)
    assert usage == pytest.approx({"a": 1.0})


def test_stacked_jobs_on_one_card_are_charged_once():
    # Two of a's jobs share card 0 over [0,2h] and [1,3h]: a held card 0 for 3h.
    spans = held_intervals([run("a", [0], 0, 2, "j1"), run("a", [0], 1, 3, "j2")],
                           now=3 * HOUR)
    assert decayed_usage(spans, now=3 * HOUR, half_life_h=math.inf) == pytest.approx({"a": 3.0})


def test_a_two_card_job_is_charged_per_card():
    spans = held_intervals([run("a", [0, 1], 0, 2)], now=2 * HOUR)
    assert decayed_usage(spans, now=2 * HOUR, half_life_h=math.inf) == pytest.approx({"a": 4.0})


def test_usage_halves_after_one_half_life():
    spans = held_intervals([run("a", [0], 0, 0.001)], now=0.001 * HOUR)
    fresh = decayed_usage(spans, now=0.001 * HOUR, half_life_h=24)["a"]
    later = decayed_usage(spans, now=24.001 * HOUR, half_life_h=24)["a"]
    assert later == pytest.approx(fresh / 2, rel=1e-6)


def test_a_running_job_accrues_up_to_now():
    spans = held_intervals([run("a", [2], 0)], now=5 * HOUR)
    assert decayed_usage(spans, now=5 * HOUR, half_life_h=math.inf) == pytest.approx({"a": 5.0})


def test_incremental_meter_matches_batch_accounting():
    # a holds card 0 over [0,4h]; b holds cards 1,2 over [1h,3h]; read at 10h.
    history = [run("a", [0], 0, 4), run("b", [1, 2], 1, 3)]
    batch = decayed_usage(held_intervals(history, now=10 * HOUR), now=10 * HOUR, half_life_h=6)

    meter = UsageMeter(half_life_h=6, now=0)
    meter.advance(1 * HOUR, held={"a": 1})
    meter.advance(3 * HOUR, held={"a": 1, "b": 2})
    meter.advance(4 * HOUR, held={"a": 1})
    meter.advance(10 * HOUR, held={})
    assert meter.usage == pytest.approx(batch)


def test_meter_charges_distinct_cards_not_jobs():
    meter = UsageMeter(half_life_h=math.inf, now=0)
    meter.advance(2 * HOUR, held={"a": 1})
    assert meter.usage == pytest.approx({"a": 2.0})


def test_backward_clock_step_clamps_duration_and_decay():
    spans = held_intervals([run("a", [0], 10, 12)], now=5 * HOUR)
    u = decayed_usage(spans, now=5 * HOUR, half_life_h=168.0)
    assert 0.0 < u["a"] <= 2.0
    # Running job whose start_t is ahead of now due to NTP step backwards accrues zero, never negative.
    rev = held_intervals([run("b", [0], 10, None)], now=8 * HOUR)
    assert decayed_usage(rev, now=8 * HOUR, half_life_h=168.0)["b"] == 0.0


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
def test_non_positive_or_nan_half_life_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="half_life_h must be positive"):
        decayed_usage([], now=0.0, half_life_h=bad)
    with pytest.raises(ValueError, match="half_life_h must be positive"):
        UsageMeter(now=0.0, half_life_h=bad)
