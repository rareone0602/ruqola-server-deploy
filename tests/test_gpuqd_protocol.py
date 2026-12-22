"""The client/daemon wire: one JSON message per packet, files passed alongside,
and the caller's identity from the kernel. Also gpuqd's own files."""
import json
import os
import socket

import pytest

from ruqola.gpuq.daemon import protocol
from ruqola.gpuq.daemon.holders import job_of
from ruqola.gpuq.daemon.procinfo import read_limits, read_umask
from ruqola.gpuq.daemon.store import Store


def pair():
    return socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)


def test_a_message_and_its_files_arrive_together():
    a, b = pair()
    r, w = os.pipe()
    fds: list[int] = []
    try:
        with a, b:
            protocol.send(a, {"op": "submit", "argv": ["x"] * 1000}, [r])
            msg, fds = protocol.recv(b)
            assert msg["argv"] == ["x"] * 1000 and len(fds) == 1
            os.write(w, b"hi")
            assert os.read(fds[0], 2) == b"hi"
    finally:
        for fd in (r, w, *fds):
            os.close(fd)


def test_the_kernel_says_who_is_calling():
    a, b = pair()
    with a, b:
        assert protocol.peer(b) == (os.getpid(), os.getuid(), os.getgid())


def test_a_hang_up_is_closed_and_garbage_is_refused_without_leaking_files():
    a, b = pair()
    r, w = os.pipe()
    try:
        with a, b:
            socket.send_fds(a, [b"not json"], [r])
            before = len(os.listdir("/proc/self/fd"))
            with pytest.raises(ValueError):
                protocol.recv(b)
            assert len(os.listdir("/proc/self/fd")) == before
            a.close()
            with pytest.raises(protocol.Closed):
                protocol.recv(b)
    finally:
        os.close(r)
        os.close(w)


def test_an_oversized_message_is_refused_before_sending():
    a, b = pair()
    with a, b:
        with pytest.raises(ValueError):
            protocol.send(a, {"env": {"X": "y" * protocol.MAX_MSG}})


def test_job_cgroups_are_recognised_exactly():
    assert job_of("/gpuq.slice/gpuq-job-42.service") == 42
    assert job_of("/gpuq.slice/gpuq-job-42.service/inner") == 42
    for other in ("/user.slice/user-1004.slice/user@1004.service/gpuq.slice/gpuq-job-42.service",
                  "/gpuq.slice/gpuq-job-42.serviceX", "/gpuq.slice/gpuq-job-x.service", ""):
        assert job_of(other) is None


def test_limits_and_umask_are_read_from_the_kernel():
    lim = read_limits(os.getpid())
    soft, hard = (int(x) if x != "infinity" else x for x in lim["LimitNOFILE"].split(":"))
    import resource
    s, h = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert (soft, hard) == (s, h)
    old = os.umask(0o027)
    try:
        assert read_umask(os.getpid()) == 0o027
    finally:
        os.umask(old)


def test_state_is_private_and_completion_atomic(tmp_path):
    s = Store(tmp_path / "gpuq")
    s.prepare()
    job = dict(id=1, owner=[1, "x"], env={"X": "private"})
    s.save(job)
    s.promise("1")
    assert s.db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert s.db.execute("PRAGMA synchronous").fetchone() == (2,)
    assert s.state.stat().st_mode & 0o777 == 0o600
    assert s.load() == ({1: job}, ("1",))
    s.finish(job, {"v": 2, "id": 1}, 0, "completed")
    assert s.load() == ({}, ())
    assert s.ledger.stat().st_mode & 0o777 == 0o644
    assert json.loads(s.ledger.read_text()) == {"v": 2, "id": 1}
    assert s.launch.stat().st_mode & 0o777 == 0o700
    assert "env" not in s.get(1)
    s.close()


def test_private_state_and_append_only_public_ledger(tmp_path):
    priv = tmp_path / "gpuq"
    pub = tmp_path / "gpuq-public"
    s = Store(priv, public_dir=pub)
    s.prepare()
    assert priv.stat().st_mode & 0o777 == 0o700
    assert pub.stat().st_mode & 0o777 == 0o755
    assert s.ledger == pub / "usage-gpuqd.jsonl"
    job1 = dict(id=1, owner=[1, "x"], env={"SECRET": "1"})
    job2 = dict(id=2, owner=[1, "x"], env={"SECRET": "2"})
    s.save(job1)
    s.finish(job1, {"v": 2, "id": 1}, 0, "completed")
    inode_after_first = s.ledger.stat().st_ino
    s.save(job2)
    s.finish(job2, {"v": 2, "id": 2}, 0, "completed")
    assert s.ledger.stat().st_ino == inode_after_first
    rows = [json.loads(line) for line in s.ledger.read_text().splitlines()]
    assert [r["id"] for r in rows] == [1, 2]
    # Deleting public ledger triggers full rebuild on next export/finish.
    s.ledger.unlink()
    s.export()
    rebuilt = [json.loads(line) for line in s.ledger.read_text().splitlines()]
    assert [r["id"] for r in rebuilt] == [1, 2]
    s.close()


def test_store_refuses_pending_legacy_state_json_and_missing_db_with_legacy_ledger(tmp_path):
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "state.json").write_text(json.dumps({"jobs": {"1": {"state": "queued"}}}))
    s = Store(legacy_root, public_dir=tmp_path / "pub1")
    with pytest.raises(RuntimeError, match="legacy queue"):
        s.prepare()

    ledger_root = tmp_path / "old_ledger_root"
    ledger_root.mkdir()
    (ledger_root / "usage-gpuqd.jsonl").write_text('{"v":2,"id":1}\n')
    s2 = Store(ledger_root, public_dir=tmp_path / "pub2")
    with pytest.raises(RuntimeError, match="restore queue.db"):
        s2.prepare()

    # Zero-byte queue.db alongside a populated public ledger must also refuse startup and preserve history.
    zroot = tmp_path / "zero_db_root"
    zpub = tmp_path / "zero_db_pub"
    zroot.mkdir()
    zpub.mkdir()
    (zroot / "queue.db").write_bytes(b"")
    pub_ledger = zpub / "usage-gpuqd.jsonl"
    pub_ledger.write_text('{"v":2,"id":42}\n', encoding="utf-8")
    s3 = Store(zroot, public_dir=zpub)
    with pytest.raises(RuntimeError, match="restore queue.db"):
        s3.prepare()
    assert pub_ledger.read_text(encoding="utf-8") == '{"v":2,"id":42}\n'


def test_rejected_second_writer_never_changes_private_root_permissions(tmp_path):
    priv = tmp_path / "gpuq"
    pub = tmp_path / "gpuq-public"
    first = Store(priv, public_dir=pub)
    first.prepare()
    try:
        assert priv.stat().st_mode & 0o777 == 0o700
        second = Store(priv)
        with pytest.raises(OSError):
            second.prepare()
        assert priv.stat().st_mode & 0o777 == 0o700
    finally:
        first.close()


@pytest.mark.parametrize("packet", [b'{"a":NaN}', b'{"a":1e999}', b'{"a":' + b'['*1100 + b']'*1100 + b'}',
                                    b'{"a":' + b'['*10 + b']'*10 + b'}', b'\xff', b'[]'])
def test_bad_requests_with_terminal_descriptors_are_closed(packet):
    a, b = pair()
    with a, b, open(os.devnull) as f:
        before = len(os.listdir("/proc/self/fd"))
        socket.send_fds(a, [packet], [f.fileno()] * 3)
        with pytest.raises(ValueError):
            protocol.recv(b)
        assert len(os.listdir("/proc/self/fd")) == before


def test_received_fds_are_close_on_exec_and_too_many_are_all_closed():
    a, b = pair()
    with a, b, open(os.devnull) as f:
        before = len(os.listdir("/proc/self/fd"))
        socket.send_fds(a, [b"{}"], [f.fileno()] * 5)
        with pytest.raises(ValueError):
            protocol.recv(b)
        assert len(os.listdir("/proc/self/fd")) == before
        protocol.send(a, {}, [f.fileno()])
        _, [fd] = protocol.recv(b)
        assert not os.get_inheritable(fd)
        os.close(fd)
