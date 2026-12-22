"""Turning a replay into the numbers the design is judged by."""
import pytest

from ruqola.gpuq.scheduler.model import HOUR, Job
from ruqola.gpuq.sim.engine import Result, TraceJob
from ruqola.gpuq.sim.report import percentile, promise_slips, wait_stats


def tj(jid, user, gpus, submit_h):
    return TraceJob(job=Job(id=jid, user=user, gpus=gpus, mem_gb=1, limit_h=1,
                            submit_t=submit_h * HOUR), run_h=1)


def test_percentile_is_nearest_rank():
    xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert (percentile(xs, 50), percentile(xs, 90), percentile(xs, 100)) == (5, 9, 10)
    assert percentile([], 50) is None


def test_wait_stats_group_waits_in_hours():
    trace = [tj("a", "u", 1, 0), tj("b", "u", 1, 0), tj("c", "v", 2, 0)]
    res = Result(start={"a": 0.5 * HOUR, "b": 2 * HOUR, "c": 30 * HOUR})
    by_size = wait_stats(res, trace, key=lambda t: t.job.gpus)
    assert by_size[1]["n"] == 2 and by_size[1]["max"] == pytest.approx(2.0)
    assert by_size[1]["over_1h"] == 1
    assert by_size[2]["over_24h"] == 1


def test_jobs_that_never_started_count_as_waiting_until_the_end():
    trace = [tj("a", "u", 2, 0)]
    res = Result(start={}, span_h=10.0)
    assert wait_stats(res, trace, key=lambda t: t.job.gpus)[2]["never_started"] == 1


def test_warmup_jobs_are_left_out():
    trace = [tj("early", "u", 1, 0), tj("late", "u", 1, 200)]
    res = Result(start={"early": 5 * HOUR, "late": 200 * HOUR})
    stats = wait_stats(res, trace, key=lambda t: "all", since=100 * HOUR)
    assert stats["all"]["n"] == 1 and stats["all"]["max"] == 0.0


def test_promise_slips_measure_how_late_a_promised_start_came():
    trace = [tj("kept", "u", 2, 0), tj("late", "v", 2, 0)]
    res = Result(start={"kept": 5 * HOUR, "late": 9 * HOUR},
                 first_promise={"kept": 6 * HOUR, "late": 7 * HOUR})
    s = promise_slips(res, trace)
    assert s["promised"] == 2 and s["late"] == 1
    assert s["worst_h"] == pytest.approx(2.0)


def test_waits_are_measured_from_the_simulated_arrival():
    trace = [tj("j", "u", 1, 0)]
    res = Result(start={"j": 7 * HOUR}, arrive={"j": 6 * HOUR})
    assert wait_stats(res, trace, key=lambda t: 1)[1]["max"] == pytest.approx(1.0)
