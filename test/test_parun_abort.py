"""An exception that one rank raises and nothing catches ends the whole parun or pro run job, with a nonzero exit.

Before, the rank that raised printed its traceback and exited, and the others waited in their next collective until the
job's wall time ran out: on LONI QB (job 1173802, 4096 ranks) one rank's Archiver raised a ValueError in the first
archive write and the other ranks hung for 2.7 h. parun and pro now install proteus.runtime's
abort_on_uncaught_exception, a sys.excepthook that writes the traceback with the rank to stderr and the log and calls
MPI Abort(1). Measured (macOS arm64, MPICH, fillingTank at 2 ranks; step_retry_mpi.py
with RAISERANK=1, the first archive write raising on rank 1 only):

    before  no exit: rank 0 waits in a collective until the 300 s timeout kills it
    after   exit 1 in 1.3 s from launch, "parun: uncaught exception on rank 1 of 2; aborting the MPI job"

and pro run on test/ci's ladr_2d at 2 ranks (parun_exit_status/ladr_2d_raise_n.py, RAISERANK=1):

    before  no exit: rank 0 waits until the 300 s timeout kills it
    after   exit 1 in 0.7 s ("pro: uncaught exception on rank 1 of 2; aborting the MPI job")

A StepTimeError, which every rank raises together, is still caught and exits 1 without an abort, by parun
(test_step_time_check.py::test_a_nan_on_one_rank_stops_every_rank) and now by pro run too, which before let it
reach the top level on every rank.
"""
import glob
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "step_retry_mpi.py")
PARUN = os.path.join(HERE, os.pardir, "scripts", "parun")
DRIVERS = {
    # the source tree's parun when there is one: an installed parun is a copy made at install time
    "parun": [sys.executable, PARUN if os.path.isfile(PARUN) else shutil.which("parun")],
    "pro": [sys.executable, "-m", "proteus.cli", "run"],
}
# a run that aborts exits in seconds; one that hangs would wait for the CI job's timeout instead
TIMEOUT = 180


def _env(**overrides):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.update({k: str(v) for k, v in overrides.items()})
    return env


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


def _run(cwd, ranks=None, **overrides):
    cmd = [sys.executable, HELPER] if ranks is None else [_mpiexec(), "-n", str(ranks), sys.executable, HELPER]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, env=_env(**overrides),
                             cwd=str(cwd))
    except subprocess.TimeoutExpired:
        pytest.fail("parun did not exit within %d s: the ranks that did not raise are hung" % TIMEOUT)
    log = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(str(cwd), "*.log"))))
    return out, log


@pytest.mark.skipif(_mpiexec() is None, reason="needs mpiexec")
@pytest.mark.parametrize("rank", [1, 0])
def test_an_exception_on_one_rank_aborts_every_rank(tmp_path, rank):
    out, log = _run(tmp_path, ranks=2, RAISERANK=rank)
    report = out.stdout[-3000:] + out.stderr[-3000:] + log[-3000:]
    assert out.returncode != 0, report
    assert "parun: uncaught exception on rank %d of 2; aborting the MPI job" % rank in out.stderr, report
    assert "ValueError: RAISERANK: rank %d fails its first archive write" % rank in out.stderr, report
    if rank == 0:
        # only rank 0 writes the log (without -a): the traceback is there too
        assert "uncaught exception on rank 0 of 2" in log, log[-3000:]


def test_an_exception_in_a_serial_run_exits_one(tmp_path):
    out, log = _run(tmp_path, RAISERANK=0)
    report = out.stdout[-3000:] + out.stderr[-3000:] + log[-3000:]
    assert out.returncode == 1, report
    assert "parun: uncaught exception on rank 0 of 1\n" in out.stderr, report
    assert "uncaught exception on rank 0 of 1" in log, log[-3000:]


def _run_driver(cwd, driver, ranks=None, **overrides):
    """Run test/ci's ladr_2d under ``driver`` with parun_exit_status/ladr_2d_raise_n.py."""
    for name in ("adr.py", "ladr_2d_p.py", "ladr_2d_n.py"):
        shutil.copy(os.path.join(HERE, "ci", name), str(cwd))
    shutil.copy(os.path.join(HERE, "parun_exit_status", "ladr_2d_raise_n.py"), str(cwd))
    cmd = DRIVERS[driver] + ["ladr_2d_p.py", "ladr_2d_raise_n.py"]
    if ranks is not None:
        cmd = [_mpiexec(), "-n", str(ranks)] + cmd
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, env=_env(**overrides),
                              cwd=str(cwd))
    except subprocess.TimeoutExpired:
        pytest.fail("%s did not exit within %d s: the ranks that did not raise are hung" % (driver, TIMEOUT))


@pytest.mark.skipif(_mpiexec() is None, reason="needs mpiexec")
@pytest.mark.parametrize("driver", sorted(DRIVERS))
def test_each_driver_aborts_on_an_exception_on_one_rank(tmp_path, driver):
    out = _run_driver(tmp_path, driver, ranks=2, RAISERANK=1)
    report = out.stdout[-3000:] + out.stderr[-3000:]
    assert out.returncode != 0, report
    assert "%s: uncaught exception on rank 1 of 2; aborting the MPI job" % driver in out.stderr, report


@pytest.mark.skipif(_mpiexec() is None, reason="needs mpiexec")
@pytest.mark.parametrize("driver", sorted(DRIVERS))
def test_each_driver_exits_one_without_an_abort_on_a_step_time_error(tmp_path, driver):
    """Every rank raises the StepTimeError together: the driver catches it and every rank exits 1."""
    out = _run_driver(tmp_path, driver, ranks=2, RAISERANK="all")
    report = out.stdout[-3000:] + out.stderr[-3000:]
    assert out.returncode == 1, report
    assert "uncaught exception" not in out.stderr and "MPI_Abort" not in out.stderr, report


@pytest.mark.skipif(_mpiexec() is None, reason="needs mpiexec")
@pytest.mark.parametrize("driver", sorted(DRIVERS))
def test_each_driver_runs_the_deck_without_raising(tmp_path, driver):
    out = _run_driver(tmp_path, driver, ranks=2)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]


class _FakeComm:
    """What the hook uses of proteus.Comm.comm; Abort records its code instead of ending the test run."""
    def __init__(self, rank, size):
        self._rank, self._size, self.aborted = rank, size, []
        self.comm = self

    def rank(self):
        return self._rank

    def size(self):
        return self._size

    def tompi4py(self):
        return self

    def Abort(self, code):
        self.aborted.append(code)


class _BrokenStream:
    """A stdout or log that cannot be written: the hook must still get to the abort."""
    def write(self, text):
        raise OSError("closed")

    flush = write


def _hook(monkeypatch, comm, logFile=None):
    from proteus import Comm, Profiling, runtime
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)    # put back after the test
    monkeypatch.setattr(Comm, "comm", comm)
    monkeypatch.setattr(Profiling, "logFile", logFile)
    monkeypatch.setattr(Profiling, "logLevel", 1)
    # only rank 0 writes the log (without -a)
    monkeypatch.setattr(Profiling, "procID", 0)
    monkeypatch.setattr(Profiling, "logAllProcesses", False)
    hook = runtime.abort_on_uncaught_exception("prog")
    assert sys.excepthook is hook
    try:
        raise ValueError("on this rank only")
    except ValueError:
        hook(*sys.exc_info())


def test_the_hook_logs_and_aborts_with_more_than_one_rank(monkeypatch, capsys):
    """In process, so coverage sees the hook: the drivers' runs above end in the abort, before coverage writes."""
    import io
    comm, log = _FakeComm(0, 4), io.StringIO()
    _hook(monkeypatch, comm, log)
    err = capsys.readouterr().err
    assert err.startswith("prog: uncaught exception on rank 0 of 4; aborting the MPI job\n"), err
    assert "ValueError: on this rank only" in err
    assert "prog: uncaught exception on rank 0 of 4" in log.getvalue()
    assert comm.aborted == [1]


def test_the_hook_only_logs_with_one_rank_or_before_mpi(monkeypatch, capsys):
    comm = _FakeComm(0, 1)
    _hook(monkeypatch, comm)
    assert capsys.readouterr().err.startswith("prog: uncaught exception on rank 0 of 1\n")
    assert comm.aborted == []
    _hook(monkeypatch, None)                                  # MPI not started
    assert capsys.readouterr().err.startswith("prog: uncaught exception on rank 0 of 1\n")


def test_the_hook_aborts_when_stdout_and_the_log_cannot_be_written(monkeypatch):
    comm = _FakeComm(0, 2)
    monkeypatch.setattr(sys, "stdout", _BrokenStream())
    _hook(monkeypatch, comm, _BrokenStream())
    assert comm.aborted == [1]


def test_the_hook_drains_before_it_aborts(monkeypatch):
    """The wait comes after the message and before Abort: a launcher that is killed by the abort has forwarded it."""
    from proteus import runtime
    order = []
    monkeypatch.setattr(runtime, "drain_before_abort", lambda *a: order.append("drain"))
    comm = _FakeComm(0, 2)
    comm.Abort = lambda code: order.append("abort")
    _hook(monkeypatch, comm)
    assert order == ["drain", "abort"]


def test_drain_before_abort_flushes_and_waits(monkeypatch):
    import time
    from proteus import runtime
    flushed = []

    class _Stream:
        def flush(self):
            flushed.append(1)
    monkeypatch.setattr(sys, "stdout", _Stream())
    monkeypatch.setattr(sys, "stderr", _Stream())
    t0 = time.time()
    runtime.drain_before_abort()
    assert len(flushed) == 2
    assert time.time() - t0 >= runtime.ABORT_DRAIN_SECONDS * 0.9


def test_start_installs_the_hook_only_when_asked(monkeypatch):
    from proteus import Comm, Profiling, runtime
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(Comm, "comm", _FakeComm(0, 2))
    monkeypatch.setattr(Profiling, "procID", 0)
    before = sys.excepthook
    runtime.start(log=None)
    assert sys.excepthook is before
    runtime.start(log=None, abort_program="script")
    assert sys.excepthook is not before


def test_abort_job_drains_then_aborts_with_a_failing_code_by_default(monkeypatch):
    """Every Abort in the Python code is runtime.abort_job: drain first, and a code that says the run failed
    (mpi4py's own default is 0)."""
    from proteus import runtime
    order = []
    monkeypatch.setattr(runtime, "drain_before_abort", lambda *a: order.append("drain"))
    comm = _FakeComm(0, 2)
    comm.Abort = lambda code: order.append(("abort", code))
    runtime.abort_job(comm)
    runtime.abort_job(comm, 2)
    assert order == ["drain", ("abort", 1), "drain", ("abort", 2)]


def test_no_source_aborts_without_the_drain():
    """A new ``Abort`` or ``MPI_Abort`` goes through runtime.abort_job (Python) or abortAfterDrain (C++): the
    launcher can exit on an abort before it has forwarded what the ranks wrote."""
    import re
    root = os.path.join(HERE, os.pardir)
    if not os.path.isfile(PARUN):
        pytest.skip("not a source tree")
    allowed = {"proteus/runtime.py", "proteus/partitioning.cpp"}
    pattern = re.compile(r"\bMPI_Abort\s*\(|\.Abort\s*\(")
    found = []
    for base in ("proteus", "scripts"):
        for dirpath, _, names in os.walk(os.path.join(root, base)):
            for name in names:
                if not name.endswith((".py", ".pyx", ".cpp", ".h", ".c")) and name != "parun":
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                if rel in allowed:
                    continue
                with open(path, errors="replace") as f:
                    for n, line in enumerate(f, 1):
                        code = line.split("//")[0].lstrip()
                        if pattern.search(code) and not code.startswith(("#", "*", "/*")):
                            found.append("%s:%d: %s" % (rel, n, line.strip()))
    assert not found, "Abort without the drain:\n" + "\n".join(found)


@pytest.mark.skipif(_mpiexec() is None, reason="needs mpiexec")
@pytest.mark.parametrize("driver", sorted(DRIVERS))
def test_an_unusable_data_dir_says_why_and_ends_every_rank_with_a_failure(tmp_path, driver):
    """The data dir cannot be created (its parent is a file): rank 0 prints why, then the job aborts. The message
    was print()ed to a pipe and lost in the buffer, and parun's abort exited with mpi4py's default code 0."""
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory")
    for name in ("adr.py", "ladr_2d_p.py", "ladr_2d_n.py"):
        shutil.copy(os.path.join(HERE, "ci", name), str(tmp_path))
    flag = "-D" if driver == "parun" else "--data-dir"
    cmd = [_mpiexec(), "-n", "2"] + DRIVERS[driver] + ["ladr_2d_p.py", "ladr_2d_n.py", flag, str(blocker / "out")]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, env=_env(), cwd=str(tmp_path))
    except subprocess.TimeoutExpired:
        pytest.fail("%s did not exit within %d s" % (driver, TIMEOUT))
    report = out.stdout[-3000:] + out.stderr[-3000:]
    assert out.returncode != 0, report
    assert "blocker" in out.stdout + out.stderr, report
