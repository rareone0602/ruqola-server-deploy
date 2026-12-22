"""All GPU contexts affect occupancy, independently of signal eligibility."""
import pytest

from ruqola.gpuq.daemon.holders import outside
from ruqola.gpuq.daemon.nvsmi import GpuProc
from test_gpuqd_procinfo import fake_proc


@pytest.mark.parametrize("uid", [0, 5, 999, 1000, 5000])
def test_no_uid_or_memory_exemption(tmp_path, uid):
    fake_proc(tmp_path, 42, uid=uid)
    assert outside([GpuProc(42, 1, 0)], {}, tmp_path)


def test_only_the_exact_cgroup_uid_and_card_are_accounted_for(tmp_path):
    fake_proc(tmp_path, 42, uid=1004, cgroup="0::/gpuq.slice/gpuq-job-7.service")
    procs = [GpuProc(42, 2, 4)]
    assert not outside(procs, {7: dict(uid=1004, cards=[2])}, tmp_path)
    for jid, uid, card in [(7, 1003, 2), (7, 1004, 3), (8, 1004, 2)]:
        assert outside(procs, {jid: dict(uid=uid, cards=[card])}, tmp_path)
    assert outside([GpuProc(999, 2, 4)], {}, tmp_path) is None
