"""The trace replayer: same submissions, different rules, compare the waits."""

import pytest

from ruqola.gpuq.scheduler.model import HOUR, Job
from ruqola.gpuq.sim.engine import TraceJob, simulate
from ruqola.gpuq.sim.policies import FairPolicy, GreedyPolicy

CARDS2 = {0: 140.0, 1: 140.0}


def tj(jid, user, submit_h, run_h, gpus=1, limit_h=None, mem=100.0):
    return TraceJob(job=Job(id=jid, user=user, gpus=gpus, mem_gb=mem,
                            limit_h=limit_h or run_h, submit_t=submit_h * HOUR),
                    run_h=run_h)


def one_gpu_stream():
    """Users a and c each keep one card busy with back-to-back 3h jobs, offset
    by 1.5h, so both cards are never free at the same moment."""
    jobs = []
    for k in range(10):
        jobs.append(tj(f"a{k}", "a", submit_h=3 * k, run_h=3))
        jobs.append(tj(f"c{k}", "c", submit_h=1.5 + 3 * k, run_h=3))
    return jobs


def test_greedy_starts_whatever_fits_and_starves_the_two_gpu_job():
    trace = one_gpu_stream() + [tj("big", "b", submit_h=0.5, run_h=2, gpus=2)]
    res = simulate(trace, GreedyPolicy(), CARDS2)
    # big only starts after both streams have drained.
    assert res.start["big"] / HOUR >= 30


def test_fair_policy_promises_the_two_gpu_job_the_next_pair_of_cards():
    trace = one_gpu_stream() + [tj("big", "b", submit_h=0.5, run_h=2, gpus=2)]
    res = simulate(trace, FairPolicy(), CARDS2)
    assert res.start["big"] / HOUR <= 4.5


def test_jobs_run_for_their_real_runtime_not_their_limit():
    trace = [tj("x", "a", submit_h=0, run_h=1, limit_h=10), tj("y", "b", submit_h=0, run_h=1)]
    res = simulate(trace, FairPolicy(), {0: 140.0})
    assert res.start["y"] / HOUR == pytest.approx(1.0)


def test_fair_policy_charges_usage_as_jobs_hold_cards():
    trace = [tj("x", "a", submit_h=0, run_h=2)]
    res = simulate(trace, FairPolicy(), {0: 140.0})
    assert res.usage["a"] == pytest.approx(2.0, rel=0.01)   # 2 h barely fade in a week


def test_aged_detached_sweep_does_not_delay_a_fresh_user_for_51_hours():
    sweep = [tj(f"H{i}", "heavy", 0, 12, limit_h=48, mem=None) for i in range(20)]
    fresh = tj("F1", "fresh", 9, 1, limit_h=48, mem=None)
    res = simulate(sweep + [fresh], FairPolicy(), {i: 140.0 for i in range(4)})
    assert res.start["F1"] == 12 * HOUR
    assert not res.never_started


def test_records_idle_card_hours_while_someone_waits():
    # A 2-GPU job waits 5h for card 0; card 1 idles meanwhile under the fair policy.
    trace = [tj("hog", "a", submit_h=0, run_h=5), tj("big", "b", submit_h=0.001, run_h=1, gpus=2)]
    res = simulate(trace, FairPolicy(), CARDS2)
    assert res.idle_while_waiting_h == pytest.approx(5.0, abs=0.01)


def test_a_chained_job_arrives_when_its_predecessor_really_ends():
    # p waits 5h for the card, so its follow-up j arrives 5h later than in the trace.
    trace = [tj("hog", "x", submit_h=0, run_h=5),
             tj("p", "u", submit_h=0.001, run_h=1),
             TraceJob(job=Job(id="j", user="u", gpus=1, mem_gb=100, limit_h=1,
                              submit_t=1.002 * HOUR), run_h=1, after="p", gap_s=36.0)]
    res = simulate(trace, FairPolicy(), {0: 140.0})
    assert res.end["p"] / HOUR == pytest.approx(6.0)
    assert res.arrive["j"] / HOUR == pytest.approx(6.01)
    assert res.start["j"] == res.arrive["j"]


def test_policies_can_trust_measured_vram_on_your_own_card():
    # Declared 120 + 100 GB overflows the card; with VRAM trusted they stack.
    trace = [tj("r", "u", submit_h=0, run_h=5, mem=120), tj("j", "u", submit_h=0.1, run_h=1, mem=100)]
    strict = simulate(trace, FairPolicy(), {0: 140.0})
    trusting = simulate(trace, FairPolicy(vram="trust"), {0: 140.0})
    assert strict.start["j"] / HOUR == pytest.approx(5.0)
    assert trusting.start["j"] / HOUR == pytest.approx(0.1)
    greedy = simulate(trace, GreedyPolicy(vram="trust"), {0: 140.0})
    assert greedy.start["j"] / HOUR == pytest.approx(0.1)


def test_records_how_many_cards_the_user_held_when_each_job_arrived():
    trace = [tj("first", "u", submit_h=0, run_h=5), tj("second", "u", submit_h=1, run_h=1),
             tj("other", "v", submit_h=1, run_h=1)]
    res = simulate(trace, FairPolicy(), {0: 140.0, 1: 140.0, 2: 140.0})
    assert res.held_at_arrival == {"first": 0, "second": 1, "other": 0}


class Forgetful(FairPolicy):
    """Textbook EASY: every pass starts from scratch."""
    def decide(self, *args):
        self.promised = ()
        return super().decide(*args)


def test_the_fair_policy_keeps_its_promises_between_passes():
    # big (h, 2 cards) is promised cards 0+1 at 10h. Then light (l, lighter user)
    # arrives wanting a card for up to 20h. Keeping the promise makes light wait;
    # forgetting it lets light take card 0 and big waits until light finishes.
    trace = [tj("h0", "h", submit_h=0, run_h=3), tj("x0", "x", submit_h=0, run_h=10),
             tj("big", "h", submit_h=0.1, run_h=2, gpus=2),
             tj("light", "l", submit_h=4, run_h=15, limit_h=20)]
    kept = simulate(trace, FairPolicy(), CARDS2)
    forgot = simulate(trace, Forgetful(), CARDS2)
    assert kept.start["big"] / HOUR == pytest.approx(10.0)
    assert forgot.start["big"] / HOUR == pytest.approx(19.0)


def test_long_mixed_trace_and_sustained_competition():
    from ruqola.gpuq.sim.benchmark import benchmark, mixed, stream

    for workload in (mixed, stream):
        stats, fairness, util, slips = benchmark(list(workload()))
        assert stats["all"]["never_started"] == slips["late"] == 0
        if workload is mixed:
            assert [stats[g]["max"] for g in (1, 2, 3, 4)] == pytest.approx([13, 13.5, 9.8, 4.8])
            assert stats[2]["mean"] < 3.36 and fairness > 0.94 and util > 0.87
        else:
            assert [stats[g]["max"] for g in (1, 2, 3, 4)] == pytest.approx([6, 0.75, 9.25, 9.75])
            assert stats[2]["max"] <= 0.75 and util > 0.95


def test_two_gpu_job_gets_a_turn_before_a_stream_of_new_users_drains():
    trace = [tj("burn", "h", 0, 8, 2),
             tj("big", "h", 8.1, 1, 2, limit_h=48)]
    trace += [tj(str(i), str(i), 8 + i / 4, 1, limit_h=48) for i in range(100)]
    res = simulate(trace, FairPolicy(), CARDS2)
    assert res.start["big"] / HOUR < 20
    assert not res.never_started
