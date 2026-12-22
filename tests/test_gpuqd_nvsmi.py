"""Reading cards and GPU processes from nvidia-smi.

A failed or wedged driver must read as "unknown" (None), never as "no cards" or
"no processes": the daemon plans and stops nothing on a bad reading.
"""
import json
import os
import stat

from ruqola.gpuq.daemon.nvsmi import Card, GpuProc, read_cards, read_procs

from conftest import FAKE_NVSMI

H200_MB = 143771


def _state(tmp_path, monkeypatch, gpus, apps=()):
    p = tmp_path / "nvsmi.json"
    p.write_text(json.dumps({"gpus": gpus, "compute_apps": list(apps)}))
    monkeypatch.setenv("FAKE_NVSMI_STATE", str(p))


def _gpu(i, used=0, total=H200_MB):
    return {"index": i, "name": "H200", "uuid": f"GPU-{i}", "memory_used_mb": used,
            "memory_total_mb": total, "utilization": 0}


def _script(tmp_path, body):
    p = tmp_path / "nvsmi.sh"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def test_cards_are_read_with_their_free_memory(tmp_path, monkeypatch):
    _state(tmp_path, monkeypatch, [_gpu(0, used=50069), _gpu(1)])
    cards = read_cards(str(FAKE_NVSMI))
    assert cards == {0: Card(0, "GPU-0", H200_MB, 50069), 1: Card(1, "GPU-1", H200_MB, 0)}
    assert cards[0].total_gb == H200_MB / 1024
    assert cards[0].free_gb == (H200_MB - 50069) / 1024


def test_processes_are_mapped_to_card_indices(tmp_path, monkeypatch):
    _state(tmp_path, monkeypatch, [_gpu(0), _gpu(1)], [
        {"pid": 11, "process_name": "python", "gpu_uuid": "GPU-1", "used_memory_mb": 2564},
        {"pid": 12, "process_name": "VLLM::EngineCore", "gpu_uuid": "GPU-0",
         "used_memory_mb": 51972},
    ])
    cards = read_cards(str(FAKE_NVSMI))
    assert read_procs(cards, str(FAKE_NVSMI)) == [
        GpuProc(11, 1, 2564), GpuProc(12, 0, 51972)]


def test_process_names_are_never_parsed(tmp_path, monkeypatch):
    _state(tmp_path, monkeypatch, [_gpu(0)], [
        {"pid": 11, "process_name": "/opt/a, b/python", "gpu_uuid": "GPU-0",
         "used_memory_mb": 10}])
    procs = read_procs(read_cards(str(FAKE_NVSMI)), str(FAKE_NVSMI))
    assert procs == [GpuProc(11, 0, 10)]


def test_an_unknown_uuid_invalidates_the_snapshot(tmp_path, monkeypatch):
    # A MIG instance or a card that vanished: still a process on a GPU.
    _state(tmp_path, monkeypatch, [_gpu(0)], [
        {"pid": 11, "process_name": "python", "gpu_uuid": "MIG-x", "used_memory_mb": 10}])
    procs = read_procs(read_cards(str(FAKE_NVSMI)), str(FAKE_NVSMI))
    assert procs is None


def test_unreadable_process_memory_fails_closed(tmp_path):
    cards = {0: Card(0, "GPU-0", H200_MB, 0)}
    fake = _script(tmp_path, 'echo "11, GPU-0, [N/A]"')
    assert read_procs(cards, fake) is None


def test_no_processes_is_an_empty_list(tmp_path, monkeypatch):
    _state(tmp_path, monkeypatch, [_gpu(0)])
    assert read_procs(read_cards(str(FAKE_NVSMI)), str(FAKE_NVSMI)) == []


def test_a_failing_driver_reads_as_unknown(tmp_path):
    fake = _script(tmp_path, "echo 'NVIDIA-SMI has failed' >&2; exit 9")
    assert read_cards(fake) is None
    assert read_procs({0: Card(0, "GPU-0", H200_MB, 0)}, fake) is None


def test_a_missing_binary_reads_as_unknown(tmp_path):
    assert read_cards(str(tmp_path / "no-such-nvidia-smi")) is None


def test_a_wedged_driver_times_out_as_unknown(tmp_path):
    fake = _script(tmp_path, "sleep 5")
    assert read_cards(fake, timeout=0.3) is None


def test_zero_cards_reads_as_unknown(tmp_path, monkeypatch):
    # An empty answer from a driver that should see 4 H200s is a bad reading.
    _state(tmp_path, monkeypatch, [])
    assert read_cards(str(FAKE_NVSMI)) is None


def test_the_binary_defaults_to_the_gpuq_override(tmp_path, monkeypatch):
    _state(tmp_path, monkeypatch, [_gpu(0)])
    monkeypatch.setenv("GPUQ_NVSMI", str(FAKE_NVSMI))
    assert list(read_cards()) == [0]


def test_duplicate_bad_or_partial_gpu_rows_fail_closed(tmp_path):
    for text in ("0, GPU-0, 1, 0", "0, GPU-0, -1, 1024", "0, GPU-0, 0, 5, x",
                 "0, GPU-0, 0, 5\n1, GPU-0, 0, 5", "0, GPU-0, 0, 5\n0, GPU-1, 0, 5"):
        assert read_cards(_script(tmp_path, f"echo '{text}'")) is None


def test_broken_process_rows_invalidate_even_an_otherwise_valid_sample(tmp_path):
    for line in ("45", "2, GPU-0, -1", "[N/A], GPU-0, 4", "3, GPU-0, 0, name", "NVML failed"):
        fake = _script(tmp_path, f"echo '12, GPU-0, 5\n{line}'")
        assert read_procs({0: Card(0, "GPU-0", H200_MB, 5)}, fake) is None


def test_timeout_closes_pipes_and_returns_promptly_without_fd_leak(tmp_path):
    import time

    before = len(os.listdir("/proc/self/fd"))
    # Child spawns a subshell that holds stdout open while sleeping; timeout must not hang waiting on pipes.
    fake = _script(tmp_path, "sleep 30 & wait")
    started = time.monotonic()
    assert read_cards(fake, timeout=0.2) is None
    assert time.monotonic() - started < 2.5
    assert len(os.listdir("/proc/self/fd")) == before
