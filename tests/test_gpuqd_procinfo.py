"""Reading one process from /proc: owner, parent, group, start time, cgroup.

Tests point `proc` at a fake tree. One test reads this test process from the
real /proc, so the parsing is checked against the kernel's actual format.
"""
import os

from ruqola.gpuq.daemon.procinfo import ProcInfo, read_proc


def fake_proc(root, pid, *, uid=1004, ppid=1, pgid=None, start=500, comm="python",
              cgroup="0::/user.slice/user-1004.slice/session-1.scope"):
    d = root / str(pid)
    d.mkdir(parents=True)
    pgid = pid if pgid is None else pgid
    # Fields after the comm: state ppid pgrp session tty tpgid flags minflt cminflt
    # majflt cmajflt utime stime cutime cstime priority nice threads itreal starttime
    rest = ["S", ppid, pgid, pgid, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 1, 0, start]
    (d / "stat").write_text(f"{pid} ({comm}) " + " ".join(map(str, rest)) + "\n")
    (d / "status").write_text(f"Name:\t{comm}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
    (d / "cgroup").write_text(cgroup + "\n")
    return d


def test_a_process_is_read_whole(tmp_path):
    fake_proc(tmp_path, 42, uid=1008, ppid=7, pgid=40, start=12345,
              cgroup="0::/user.slice/user-1008.slice/user@1008.service/app.slice/gpuq-9.scope")
    assert read_proc(42, str(tmp_path)) == ProcInfo(
        pid=42, uid=1008, ppid=7, pgid=40, start=12345,
        cgroup="/user.slice/user-1008.slice/user@1008.service/app.slice/gpuq-9.scope")


def test_a_command_name_with_spaces_and_parens_parses(tmp_path):
    fake_proc(tmp_path, 42, comm="a) (b c", ppid=9, start=77)
    info = read_proc(42, str(tmp_path))
    assert (info.ppid, info.start) == (9, 77)


def test_a_process_that_is_gone_reads_as_none(tmp_path):
    assert read_proc(42, str(tmp_path)) is None


def test_a_half_written_entry_reads_as_none(tmp_path):
    d = fake_proc(tmp_path, 42)
    (d / "stat").write_text("42 (python")
    assert read_proc(42, str(tmp_path)) is None


def test_this_process_reads_from_the_real_proc():
    info = read_proc(os.getpid())
    assert info.uid == os.getuid()
    assert info.ppid == os.getppid()
    assert info.pgid == os.getpgid(0)
    assert info.cgroup.startswith("/")


def test_non_utf8_comm_bytes_in_proc_stat_still_parse(tmp_path):
    d = fake_proc(tmp_path, 99, uid=1008, ppid=5, pgid=99, start=888)
    rest = ["S", 5, 99, 99, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 1, 0, 888]
    raw = b"99 (bad\xff\xfe) " + " ".join(map(str, rest)).encode("ascii") + b"\n"
    (d / "stat").write_bytes(raw)
    info = read_proc(99, str(tmp_path))
    assert info == ProcInfo(
        pid=99,
        uid=1008,
        ppid=5,
        pgid=99,
        start=888,
        cgroup="/user.slice/user-1004.slice/session-1.scope",
    )
