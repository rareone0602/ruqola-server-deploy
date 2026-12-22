"""The one-off confinement check. The real run needs root and live cards; these
cover how the units are built and how their answers are judged."""
import json

from ruqola.gpuq.daemon import confine
from ruqola.gpuq.daemon.confine import format_uuid, unit_argv, verdicts
from ruqola.gpuq.daemon.devices import device_minors, device_properties
from ruqola.gpuq.daemon.nvsmi import Card

CARDS = {i: Card(i, f"GPU-{i}", 143771, 0) for i in range(4)}


def _driver_table(root, rows):
    for bus, uuid, minor in rows:
        d = root / bus
        d.mkdir(parents=True)
        (d / "information").write_text(
            f"Model: \t\t NVIDIA H200 NVL\nGPU UUID: \t GPU-{uuid}\n"
            f"Bus Location: \t {bus}\nDevice Minor: \t {minor}\n")


def test_device_files_are_found_by_uuid_not_by_index(tmp_path):
    # wsserver1's real layout: nvidia-smi GPU 0 is /dev/nvidia1, GPU 3 is /dev/nvidia0.
    _driver_table(tmp_path, [("0000:01:00.0", "5de3", 1), ("0000:11:00.0", "bf85", 3),
                             ("0000:61:00.0", "c6a3", 2), ("0000:71:00.0", "14ec", 0)])
    assert device_minors(str(tmp_path)) == {"GPU-5de3": 1, "GPU-bf85": 3, "GPU-c6a3": 2,
                                            "GPU-14ec": 0}


def test_an_unreadable_driver_table_is_unknown(tmp_path):
    assert device_minors(str(tmp_path)) is None
    (tmp_path / "0000:01:00.0").mkdir()
    (tmp_path / "0000:01:00.0" / "information").write_text("GPU UUID: GPU-x\n")
    assert device_minors(str(tmp_path)) is None


def test_the_driver_table_on_this_host_matches_nvidia_smi():
    from ruqola.gpuq.daemon.nvsmi import read_cards
    cards, minors = read_cards(), device_minors()
    if cards is None or minors is None:
        import pytest
        pytest.skip("no NVIDIA driver here")
    assert sorted(minors) == sorted(c.uuid for c in cards.values())


def test_a_job_may_open_only_its_own_cards_and_the_shared_devices():
    props = device_properties([2, 0])
    assert props[0] == "DevicePolicy=closed"
    assert "DeviceAllow=/dev/nvidiactl rw" in props and "DeviceAllow=/dev/nvidia-uvm rw" in props
    assert [p for p in props if p.startswith("DeviceAllow=/dev/nvidia") and p[-4].isdigit()] == [
        "DeviceAllow=/dev/nvidia0 rw", "DeviceAllow=/dev/nvidia2 rw"]


def test_cuda_uuid_bytes_are_spelled_like_nvidia_smi():
    raw = bytes.fromhex("c6a3d0c968bb09991da10b9161ef7bd1")
    assert format_uuid(raw) == "GPU-c6a3d0c9-68bb-0999-1da1-0b9161ef7bd1"


def test_the_unit_runs_as_the_user_with_its_device_list_and_env():
    argv = unit_argv("alice", [0], env={"CUDA_VISIBLE_DEVICES": "GPU-1"}, program=["true"])
    assert argv[:6] == ["systemd-run", "--quiet", "--wait", "--pipe", "--collect", "--uid=alice"]
    assert "--property=DevicePolicy=closed" in argv
    assert "--setenv=CUDA_VISIBLE_DEVICES=GPU-1" in argv
    assert argv[-2:] == ["--", "true"]
    assert not any("DevicePolicy" in a for a in unit_argv("alice"))


def _probe(uuids, rc=0):
    return {"rc": rc, "out": json.dumps({"init": 0, "uuids": uuids}) + "\n", "err": ""}


def _smi(uuids, rc=0):
    return {"rc": rc, "out": "".join(f"0, {u}\n" for u in uuids), "err": ""}


def test_all_four_checks_pass_when_confinement_holds():
    results = {"open": _probe(["GPU-0", "GPU-1", "GPU-2", "GPU-3"]), "confined": _probe(["GPU-0"]),
               "rebind": _probe([]), "smi": _smi(["GPU-0"])}
    assert [ok for _, ok, _ in verdicts(results, CARDS, 0, 1)] == [True] * 4


def test_confinement_that_leaks_fails_its_checks():
    results = {"open": _probe(["GPU-0", "GPU-1", "GPU-2", "GPU-3"]),
               "confined": _probe(["GPU-0", "GPU-1", "GPU-2", "GPU-3"]),
               "rebind": _probe(["GPU-1"]), "smi": _smi([], rc=9)}
    assert [ok for _, ok, _ in verdicts(results, CARDS, 0, 1)] == [True, False, False, False]


def test_a_broken_probe_fails_the_first_check_so_nothing_passes_by_accident():
    results = {"open": {"rc": 1, "out": "", "err": "libcuda.so.1: cannot open"},
               "confined": _probe([]), "rebind": _probe([]), "smi": _smi(["GPU-0"])}
    assert verdicts(results, CARDS, 0, 1)[0][1] is False


def test_a_crashed_test_job_never_counts_as_a_pass():
    crashed = {"rc": 1, "out": "", "err": "Traceback ..."}
    results = {"open": _probe(["GPU-0", "GPU-1", "GPU-2", "GPU-3"]), "confined": _probe(["GPU-0"]),
               "rebind": crashed, "smi": _smi(["GPU-0"])}
    assert [ok for _, ok, _ in verdicts(results, CARDS, 0, 1)] == [True, True, False, True]
    timed_out = {"rc": None, "out": "", "err": "timed out"}
    assert verdicts(dict(results, confined=timed_out), CARDS, 0, 1)[1][1] is False


def test_cuda_saying_no_device_is_a_clean_answer_for_the_rebind_check():
    no_device = {"rc": 0, "out": json.dumps({"init": 100, "uuids": []}) + "\n", "err": ""}
    broken = {"rc": 0, "out": json.dumps({"init": 999, "uuids": []}) + "\n", "err": ""}
    base = {"open": _probe(["GPU-0", "GPU-1", "GPU-2", "GPU-3"]), "confined": _probe(["GPU-0"]),
            "smi": _smi(["GPU-0"])}
    assert verdicts(dict(base, rebind=no_device), CARDS, 0, 1)[2][1] is True
    assert verdicts(dict(base, rebind=broken), CARDS, 0, 1)[2][1] is False


def test_it_refuses_to_run_without_root(monkeypatch, capsys):
    monkeypatch.setattr(confine.os, "geteuid", lambda: 1004)
    assert confine.main(["--user", "alice"]) == 2
    assert "sudo" in capsys.readouterr().err


def test_generated_probe_evaluates_annotations_in_standalone_py312_namespace():
    import ast

    tree = ast.parse(confine.PROBE, feature_version=(3, 12))
    ns: dict[str, object] = {}
    prefix_nodes = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    prefix_mod = ast.Module(body=prefix_nodes, type_ignores=[])
    exec(compile(prefix_mod, "<probe>", "exec"), ns, ns)
    for node in prefix_nodes:
        if isinstance(node, ast.FunctionDef):
            for arg in node.args.args:
                if arg.annotation is not None:
                    eval(compile(ast.Expression(arg.annotation), "<ann>", "eval"), ns, ns)
            if node.returns is not None:
                eval(compile(ast.Expression(node.returns), "<ret>", "eval"), ns, ns)
    fn = ns["format_uuid"]
    assert callable(fn)
    assert fn(bytes.fromhex("c6a3d0c968bb09991da10b9161ef7bd1")) == (
        "GPU-c6a3d0c9-68bb-0999-1da1-0b9161ef7bd1"
    )
