"""A fake host for gpuqd tests: 4 H200 cards (fake nvidia-smi), a fake /proc,
a state folder in tmp, and a fake systemd that records what it was asked to do.
"""
import json
import os
from datetime import datetime

from ruqola.gpuq.daemon.daemon import Daemon
from ruqola.gpuq.daemon.store import Store

from conftest import FAKE_NVSMI
from test_gpuqd_procinfo import fake_proc

HOST = "wsserver1"
H200_MB = 143771
T = datetime(2026, 9, 30, 13, 9, 48).timestamp()
MINORS = {"GPU-0": 1, "GPU-1": 3, "GPU-2": 2, "GPU-3": 0}   # as on wsserver1


class FakeHelper:
    """A systemd-run helper process that stays up until told to exit."""

    def __init__(self):
        self.rc = None
        self.signals = []

    def poll(self):
        return self.rc

    def send_signal(self, sig):
        self.signals.append(sig)


def unit(job):
    return dict(ActiveState="active", User=str(job["uid"]), Description=job["description"], InvocationID=f'inv-{job["id"]}',
                ControlGroup=f'/gpuq.slice/gpuq-job-{job["id"]}.service')


class FakeRunner:
    boot = "local-boot"

    def __init__(self, store):
        self.store = store
        self.started = []           # (job id, cards, minors, mode)
        self.signals = []
        self.stops = []
        self.live = {}             # job id -> active?
        self.helpers = {}
        self.fail = None            # set to a message to make the next start fail

    def start(self, job, minors, fds, now):
        from ruqola.gpuq.daemon.runner import StartError
        if self.fail:
            msg, self.fail = self.fail, None
            raise StartError(msg)
        assert (fds is not None) == (job["mode"] != "detached")
        self.started.append((job["id"], list(job["cards"]), list(minors), job["mode"]))
        self.live[job["id"]] = unit(job)
        if job["mode"] == "detached":
            return None
        self.helpers[job["id"]] = FakeHelper()
        return self.helpers[job["id"]]

    def signal(self, jid, sig):
        self.signals.append((jid, sig))
        return True

    def stop(self, jid):
        self.stops.append(jid)
        return True

    def units(self):
        return {jid: info for jid, info in self.live.items() if info}

    def end(self, jid, code="exited", status="0", result="success", t=None):
        """The unit stops: the exit hook writes its report."""
        rep = dict(result=result, code=code, status=status, t=t, invocation=f"inv-{jid}")
        with self.store.db:
            self.store.db.execute("UPDATE jobs SET receipt=? WHERE id=?", (json.dumps(rep), jid))
        self.live[jid] = False
        if jid in self.helpers:
            self.helpers[jid].rc = 0


class FakeMailer:
    enabled = True
    admin_email = "admin@example.com"

    def __init__(self):
        self.sent = []
        self.admin_sent = []

    def send(self, user, subject, body):
        self.sent.append((user, subject, body))

    def send_admin(self, subject, body):
        self.admin_sent.append((subject, body))


class FakeConn:
    def __init__(self, pid=None, uid=None):
        self.peer = (pid or os.getpid(), os.getuid() if uid is None else uid, os.getgid())
        self.job = None
        self.alive = True
        self.got = []

    def send(self, msg):
        self.got.append(msg)

    def events(self, kind=None):
        return [m for m in self.got if kind is None or m.get("event") == kind]


def terminal():
    return [os.open(os.devnull, os.O_RDWR) for _ in range(3)]


def fake_identity(uid):
    import pwd
    pw = pwd.getpwuid(uid)
    return [uid, pw.pw_name, pw.pw_gid, pw.pw_dir, 1, 2]


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.proc = tmp_path / "proc"
        self.proc.mkdir()
        self.nv = tmp_path / "nvsmi.json"
        monkeypatch.setenv("FAKE_NVSMI_STATE", str(self.nv))
        self.apps = []
        self.used = {}
        self.store = Store(tmp_path / "gpuq")
        self.store.prepare()
        self.runner = FakeRunner(self.store)
        self.mailer = FakeMailer()
        from ruqola.gpuq.daemon.stopper import Stopper
        self.stopper = Stopper(tmp_path)
        monkeypatch.setattr("ruqola.gpuq.daemon.daemon.identity", fake_identity)
        self.lines = []
        self.write()

    def daemon(self, minors=lambda: MINORS):
        d = Daemon(self.store, self.runner, self.mailer, host=HOST, nvsmi=str(FAKE_NVSMI),
                   proc=str(self.proc), minors=minors,
                   log=self.lines.append, stopper=self.stopper)
        return d

    def gpu_proc(self, pid, card, mb, uid=1008, cgroup=None, start=500):
        fake_proc(self.proc, pid, uid=uid, start=start,
                  cgroup=cgroup or f"0::/user.slice/user-{uid}.slice/session-1.scope")
        self.apps.append({"pid": pid, "process_name": "python", "gpu_uuid": f"GPU-{card}",
                          "used_memory_mb": mb})
        self.write()

    def job_proc(self, pid, jid, card, mb, uid=None):
        self.gpu_proc(pid, card, mb, uid=os.getuid() if uid is None else uid,
                      cgroup=f"0::/gpuq.slice/gpuq-job-{jid}.service")

    def write(self):
        used = dict(self.used)
        for a in self.apps:
            c = int(a["gpu_uuid"].split("-")[1])
            used[c] = used.get(c, 0) + a["used_memory_mb"]
        gpus = [{"index": i, "name": "H200", "uuid": f"GPU-{i}", "memory_used_mb": used.get(i, 0),
                 "memory_total_mb": H200_MB, "utilization": 0} for i in range(4)]
        self.nv.write_text(json.dumps({"gpus": gpus, "compute_apps": self.apps}))

    def ledger(self):
        path = self.store.ledger
        return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def submit(d, now, argv=("python", "train.py"), conn=None, mode="attached", **kw):
    conn = conn or FakeConn()
    msg = {"op": "submit", "argv": list(argv), "env": {"PATH": "/usr/bin", "HOME": "/h"},
           "cwd": "/tmp", "mode": mode, **kw}
    reply = d.submit(conn, msg, [] if mode == "detached" else terminal(), now)
    return reply, conn


class LocalRunner:
    """Runs each job as a plain child process of the test, through the real
    launch.py and exithook.py: everything but systemd."""

    def __init__(self, store):
        import subprocess
        import sys
        import threading
        from pathlib import Path
        self.sp, self.sys, self.threading = subprocess, sys, threading
        self.store = store
        self.lib = Path(__file__).resolve().parent.parent / "ruqola" / "gpuq" / "daemon"
        self.procs = {}
        self.boot = "local"
        self.live = {}

    def start(self, job, minors, fds, now):
        from ruqola.gpuq.daemon.jobs import job_env
        spec = {"argv": job["argv"], "env": job_env(job), "cwd": job["cwd"], "log": job.get("log")}
        path = self.store.write_launch(job["id"], spec)
        self.live[job["id"]] = unit(job)
        io = fds or [self.sp.DEVNULL] * 3
        p = self.sp.Popen([self.sys.executable, "-I", str(self.lib / "launch.py"), str(path)],
                          stdin=io[0], stdout=io[1], stderr=io[2], start_new_session=True)
        self.procs[job["id"]] = p
        self.threading.Thread(target=self._wait, args=(job["id"], p), daemon=True).start()
        return None

    def _wait(self, jid, p):
        rc = p.wait()
        import signal as sg
        if rc < 0:
            env = {"EXIT_CODE": "killed", "EXIT_STATUS": sg.Signals(-rc).name[3:],
                   "SERVICE_RESULT": "signal"}
        else:
            env = {"EXIT_CODE": "exited", "EXIT_STATUS": str(rc),
                   "SERVICE_RESULT": "success" if rc == 0 else "exit-code"}
        self.sp.run([self.sys.executable, "-I", str(self.lib / "exithook.py"),
                     str(self.store.state), str(jid)], env=dict(env, INVOCATION_ID=f"inv-{jid}"), check=True)
        self.live.pop(jid)

    def signal(self, jid, sig):
        try:
            os.killpg(self.procs[jid].pid, sig)
        except (KeyError, ProcessLookupError):
            pass

    def stop(self, jid):
        import signal as sg
        self.signal(jid, sg.SIGTERM)
        return True

    def units(self):
        return self.live.copy()
