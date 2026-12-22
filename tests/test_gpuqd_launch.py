"""launch.py and exithook.py: the two scripts systemd runs for each job."""
import json
import os
import subprocess
import sys
from pathlib import Path

from ruqola.gpuq.daemon.store import Store

GPUQD = Path(__file__).resolve().parent.parent / "ruqola" / "gpuq" / "daemon"
LAUNCH = GPUQD / "launch.py"
HOOK = GPUQD / "exithook.py"


def launch(tmp_path, argv, env=None, cwd=None, log=None, **kw):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": argv, "env": env or {"PATH": os.environ["PATH"]},
                                "cwd": str(cwd or tmp_path), "log": log}))
    return subprocess.run([sys.executable, "-I", str(LAUNCH), str(spec)],
                          capture_output=True, text=True, timeout=30, **kw)


def test_the_command_runs_with_exactly_the_given_environment_and_folder(tmp_path):
    (tmp_path / "here").mkdir()
    r = launch(tmp_path, ["sh", "-c", 'echo "$A|$B|$(pwd)"; env | grep -c PYTHON || true'],
               env={"PATH": "/usr/bin:/bin", "A": "x y", "B": "$HOME"}, cwd=tmp_path / "here")
    first, count = r.stdout.splitlines()
    assert first == f"x y|$HOME|{tmp_path / 'here'}" and count == "0"


def test_the_command_becomes_the_process_so_signals_and_exit_codes_are_its_own(tmp_path):
    r = launch(tmp_path, ["sh", "-c", "echo $$; exit 7"])
    assert r.returncode == 7


def test_sigpipe_behaves_as_from_a_shell(tmp_path):
    r = launch(tmp_path, ["sh", "-c", "yes | head -1"])
    assert r.returncode == 0 and r.stdout == "y\n"
    # What the command inherits: the kernel's list of ignored signals, as grep sees it.
    r = launch(tmp_path, ["grep", "SigIgn", "/proc/self/status"])
    ignored = int(r.stdout.split()[1], 16)
    assert ignored & (1 << (13 - 1)) == 0 and ignored & (1 << (25 - 1)) == 0  # SIGPIPE, SIGXFSZ


def test_command_not_found_is_127_and_a_folder_that_is_gone_is_an_error(tmp_path):
    r = launch(tmp_path, ["no-such-command-xyz"])
    assert (r.returncode, r.stderr.strip()) == (127, "gpuq: no-such-command-xyz: command not found")
    r = launch(tmp_path, ["true"], cwd=tmp_path / "gone")
    assert r.returncode == 1 and "cannot enter" in r.stderr


def test_a_detached_job_appends_to_its_log_and_reads_nothing(tmp_path):
    log = tmp_path / "gpuq-logs" / "5.log"
    for word in ("one", "two"):
        r = launch(tmp_path, ["sh", "-c", f"echo {word}; echo err >&2; cat"], log=str(log),
                   input="ignored\n")
        assert r.returncode == 0 and r.stdout == ""
    assert log.read_text() == "one\nerr\ntwo\nerr\n"


def test_the_exit_hook_records_how_the_unit_ended(tmp_path):
    env = {"SERVICE_RESULT": "timeout", "EXIT_CODE": "killed", "EXIT_STATUS": "TERM"}
    store = Store(tmp_path)
    store.prepare()
    store.save({"id": 42})
    subprocess.run([sys.executable, "-I", str(HOOK), str(store.state), "42"], env=env, check=True)
    rep = store.read_exit(42)
    assert (rep["result"], rep["code"], rep["status"]) == ("timeout", "killed", "TERM")
    store.close()


def test_systemd_credential_is_read_and_wrong_account_never_executes(tmp_path):
    spec = tmp_path / "job"
    spec.write_text(json.dumps(dict(owner=["wrong"], argv=["touch", "unexpected"],
                                    cwd=str(tmp_path), env={})))
    r = subprocess.run([sys.executable, "-I", str(LAUNCH)], env={"CREDENTIALS_DIRECTORY": str(tmp_path)},
                       capture_output=True)
    assert r.returncode != 0 and not (tmp_path / "unexpected").exists()
