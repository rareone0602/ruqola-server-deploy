"""Loading the ledger export (trace/jobs.csv) into simulator jobs."""
import pytest

from ruqola.gpuq.scheduler.model import HOUR
from ruqola.gpuq.sim.trace import load_trace

HEADER = ("id,user,submit_s,start_s,end_s,submit_iso,gpus_requested,gpus_granted,pinned,"
          "memory_gb,limit_h,elapsed_h,priority,over_quota,end_reason,queue_wait_sec\n")


def write(tmp_path, *rows):
    p = tmp_path / "jobs.csv"
    p.write_text(HEADER + "".join(r + "\n" for r in rows))
    return p


def test_a_row_becomes_a_job_with_its_real_runtime(tmp_path):
    p = write(tmp_path, "7,ann,1000,1600,8800,x,2,0;1,0,80,4,2.0,normal,0,completed,600")
    [tj] = load_trace(p)
    assert (tj.job.id, tj.job.user, tj.job.gpus, tj.job.mem_gb, tj.job.limit_h) == ("7", "ann", 2, 80.0, 4.0)
    assert tj.job.submit_t == 1000 and tj.real_start_t == 1600
    assert tj.run_h == pytest.approx(2.0)


def test_runtime_never_exceeds_the_declared_limit(tmp_path):
    p = write(tmp_path, "7,ann,0,0,0,x,1,0,0,80,1,1.2,normal,0,time_limit,0")
    assert load_trace(p)[0].run_h == pytest.approx(1.0)


def test_missing_memory_and_limit_fall_back_to_defaults(tmp_path):
    p = write(tmp_path, "7,ann,0,0,0,x,1,0,0,,,0.5,normal,0,completed,0")
    [tj] = load_trace(p, default_mem_gb=120, default_limit_h=48)
    assert (tj.job.mem_gb, tj.job.limit_h) == (120.0, 48.0)


def test_rows_come_back_in_submit_order_and_can_be_windowed(tmp_path):
    p = write(tmp_path,
              f"b,u,{2 * HOUR},0,0,x,1,0,0,80,1,1,normal,0,completed,0",
              f"a,u,{1 * HOUR},0,0,x,1,0,0,80,1,1,normal,0,completed,0",
              f"c,u,{9 * HOUR},0,0,x,1,0,0,80,1,1,normal,0,completed,0")
    assert [t.job.id for t in load_trace(p)] == ["a", "b", "c"]
    assert [t.job.id for t in load_trace(p, since=1.5 * HOUR, until=5 * HOUR)] == ["b"]


def test_a_submit_right_after_your_previous_job_ended_is_chained_to_it(tmp_path):
    # Scripts that wait for one job and then submit the next are common (29.63%
    # of real submits): replaying them at fixed times would misstate the load.
    p = write(tmp_path,
              "p,u,0,0,100,x,1,0,0,80,1,0.03,normal,0,completed,0",
              "j,u,130,130,200,x,1,0,0,80,1,0.02,normal,0,completed,0",
              "other,v,110,110,200,x,1,0,0,80,1,0.02,normal,0,completed,0",
              "late,u,161,161,200,x,1,0,0,80,1,0.01,normal,0,completed,0",
              "early,u,50,100,200,x,1,0,0,80,1,0.03,normal,0,completed,0")
    chained = {t.job.id: (t.after, t.gap_s) for t in load_trace(p)}
    assert chained["j"] == ("p", 30.0)
    assert chained["other"] == (None, 0.0)
    assert chained["late"] == (None, 0.0)       # 61 s after p: an ordinary submit
    assert chained["early"] == (None, 0.0)      # submitted while p still ran


def test_limits_can_be_clamped_to_todays_cap(tmp_path):
    # Before 2026-08-14 jobs could declare 96 h. Under a 48 h cap they would have
    # declared at most 48 h and been stopped there.
    p = write(tmp_path, "7,ann,0,0,0,x,1,0,0,80,96,70,normal,0,completed,0")
    [tj] = load_trace(p, max_limit_h=48)
    assert tj.job.limit_h == 48.0 and tj.run_h == 48.0


def test_every_job_can_be_given_the_same_limit_to_model_dropping_dash_t(tmp_path):
    # Without -t, every job would be planned (and stopped) at the maximum.
    p = write(tmp_path,
              "a,ann,0,0,0,x,1,0,0,80,6,2.0,normal,0,completed,0",
              "b,bob,0,0,0,x,1,0,0,80,96,70,normal,0,completed,0")
    jobs = {t.job.id: t for t in load_trace(p, fixed_limit_h=48)}
    assert (jobs["a"].job.limit_h, jobs["a"].run_h) == (48.0, 2.0)
    assert (jobs["b"].job.limit_h, jobs["b"].run_h) == (48.0, 48.0)
