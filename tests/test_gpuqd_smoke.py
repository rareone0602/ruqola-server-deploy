"""gpuqd.smoke's guards. The checks themselves start real units as root; their
non-GPU half was run under a user manager on 2026-10-01 (all passed)."""
import json
from unittest.mock import Mock

import pytest

from ruqola.gpuq.daemon import smoke

from conftest import FAKE_NVSMI


@pytest.fixture
def host(tmp_path, monkeypatch):
    state = tmp_path / "nvsmi.json"
    gpus = [{"index": i, "name": "H200", "uuid": f"GPU-{i}", "memory_used_mb": 0,
             "memory_total_mb": 143771, "utilization": 0} for i in range(4)]
    state.write_text(json.dumps({"gpus": gpus, "compute_apps": []}))
    monkeypatch.setenv("FAKE_NVSMI_STATE", str(state))
    monkeypatch.setenv("GPUQ_NVSMI", str(FAKE_NVSMI))
    monkeypatch.setattr(smoke.os, "geteuid", lambda: 0)
    return state


def test_it_needs_root(monkeypatch, capsys):
    monkeypatch.setattr(smoke.os, "geteuid", lambda: 1004)
    assert smoke.main(["--user", "x"]) == 2 and "needs root" in capsys.readouterr().err


@pytest.mark.parametrize("cards", ["0", "0,0", "0,7", "a,b", "0,1,2"])
def test_it_needs_two_different_cards_that_exist(host, capsys, cards):
    assert smoke.main(["--user", "x", "--cards", cards]) == 2
    assert "give two different cards" in capsys.readouterr().err


def test_it_refuses_cards_someone_is_using(host, capsys):
    data = json.loads(host.read_text())
    data["compute_apps"] = [{"pid": 4242, "process_name": "python", "gpu_uuid": "GPU-1",
                             "used_memory_mb": 9000}]
    host.write_text(json.dumps(data))
    assert smoke.main(["--user", "x", "--cards", "0,1"]) == 2
    assert "GPU [1] has processes on it" in capsys.readouterr().err


@pytest.mark.parametrize("mb, busy", [(16, False), (64, False), (65, True)])
def test_idle_memory_limit(host, monkeypatch, mb, busy):
    data = json.loads(host.read_text())
    data["gpus"][0]["memory_used_mb"] = mb
    host.write_text(json.dumps(data))
    next_guard = Mock(return_value=None)
    monkeypatch.setattr(smoke, "device_minors", next_guard)
    assert smoke.main(["--user", "x"]) == 2
    assert next_guard.called == (not busy)


def test_missing_telemetry_and_empty_selections_are_not_passes(host, monkeypatch):
    assert smoke.main(["--user", "x", "--only", "typo"]) == 2
    monkeypatch.setattr(smoke, "read_procs", lambda _: None)
    assert smoke.main(["--user", "x"]) == 2


def test_warns_when_gpuqd_is_active(monkeypatch, capsys):
    calls = []

    def missing(req, *_args, **kwargs):
        calls.append((req, kwargs.get("timeout")))
        raise FileNotFoundError("no sock")

    monkeypatch.setattr(smoke.protocol, "call", missing)
    smoke._warn_if_gpuqd_active()
    assert capsys.readouterr().err == ""
    assert calls == [({"op": "config"}, 2.0)]

    calls.clear()

    def active(req, *_args, **kwargs):
        calls.append((req, kwargs.get("timeout")))
        return {"ok": True, "host": "ruqola"}

    monkeypatch.setattr(smoke.protocol, "call", active)
    smoke._warn_if_gpuqd_active()
    err = capsys.readouterr().err
    assert calls == [({"op": "config"}, 2.0)]
    assert all(req.get("op") != "status" for req, _ in calls)
    assert len(err.splitlines()) == 1
    assert "warning: gpuqd is active" in err
    assert "pause gpuqd dispatch while running" in err
