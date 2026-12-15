"""C17/C14 round 7: ``--state-every N`` and the per-step archive flags (``so.archiveFlag``).

The solver state a continue hot start needs is one section of the archive, ``solver_state/<model>``, rewritten in place
and stamped with the frame it belongs to (``NumericalSolution.archiveSolverState``). A run writes it at the final step, at
a checkpoint (``--wall-limit``) and with every N-th frame (``--state-every N``). So the archive holds the state of the
*last* frame that carried one, and what ``--state-every`` buys is a run that dies (a solver failure, a node, a wall
time with no ``--wall-limit``) after frame k: it hot starts, exactly, from the last multiple of N at or before k.

``so.archiveFlag`` decides what a frame is: ``EVERY_USER_STEP`` (the default, one per output time ``tnList``),
``EVERY_SEQUENCE_STEP`` (one per accepted system step) and ``EVERY_MODEL_STEP`` (one per model step). The frame
counter ``tCount`` counts them, and ``--state-every`` counts frames, so the multiples of N are the frames that carry the
state under each flag.

Tested here (the damBreakLevelSet deck of test/TwoPhaseFlow, RANS2P + VOF + NCLS + RDLS + MCorr, through
test/step_retry_mpi.py, whose ARCHIVEFLAG / CRASHAFTERFRAME / STATEEVERY variables set the flag, kill the run after a
frame and pass ``--state-every``):

* the command lines: ``pro run --state-every`` reaches ``RunOptions.stateEvery``, a negative number is refused, and
  ``--state-every`` is parun's too;
* under each flag the frames that carry the state are the multiples of N after the initial frame, and the final one;
* a run killed after frame k, hot started at the last state frame (continue), is the uninterrupted run bit for bit with
  no warning; a hot start at a later frame warns that it carries the solution only and continues as a restart.
"""
import os
import re
import subprocess
import sys

import numpy
import pytest

from proteus.cli import build_parser

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "step_retry_mpi.py")
DECK = "damBreakLevelSet.py"
LOG = "damBreakLevelSet.log"
FLAGS = ["user", "sequence", "model"]


def _env(**overrides):
    env = dict(os.environ, OMP_NUM_THREADS="1", DECK=DECK, LOGL="3", PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.update({k: str(v) for k, v in overrides.items()})
    return env


def _run(cwd, **overrides):
    os.makedirs(str(cwd), exist_ok=True)
    return subprocess.run([sys.executable, HELPER], capture_output=True, text=True, timeout=1800,
                          env=_env(**overrides), cwd=str(cwd))


def _log(cwd):
    return open(os.path.join(str(cwd), LOG), errors="replace").read()


def _frames(cwd, model="rans2p"):
    """``[(frame, t, carries the state)]`` of ``model``, in the order the log wrote them."""
    return [(int(m.group(1)), float(m.group(2)), "solver state in" in m.group(3))
            for m in re.finditer(r"Archive: frame (\d+) of model %s at t=(\S+)(.*)" % model, _log(cwd))]


def _u(cwd):
    return numpy.loadtxt(os.path.join(str(cwd), "u.csv"), delimiter=",", skiprows=1)


# --- the command lines ---------------------------------------------------------------------------------------------

def _pro_options(*argv):
    from proteus.cli.run import _options
    args = build_parser().parse_args(["run", "x_p.py", "x_n.py"] + list(argv))
    return _options(args)


def test_pro_run_passes_state_every_to_the_run_options():
    assert _pro_options().stateEvery == 0
    assert _pro_options("--state-every", "3").stateEvery == 3
    assert _pro_options("--state-every", "1", "--state-mode", "dofs").stateMode == "dofs"


def test_pro_run_refuses_a_state_every_that_is_not_a_number(capsys):
    with pytest.raises(SystemExit):
        _pro_options("--state-every", "often")
    assert "state-every" in capsys.readouterr().err


def test_parun_has_state_every_with_the_default_the_run_options_have():
    from proteus import runtime
    path = os.path.join(HERE, os.pardir, "scripts", "parun")
    if not os.path.exists(path):
        pytest.skip("needs the source tree's scripts/parun")
    text = open(path).read()
    assert re.search(r'add_option\("--state-every",\s*dest="stateEvery",\s*type="int",\s*default=0', text)
    assert runtime.RunOptions().stateEvery == 0


def test_a_negative_state_every_stops_the_run_before_it_starts(tmp_path):
    out = _run(tmp_path, FT=0.01, DTOUT=0.01, STATEEVERY=-1)
    assert out.returncode != 0
    assert "stateEvery must be 0" in out.stderr


# --- which frames carry the state ----------------------------------------------------------------------------------

@pytest.mark.parametrize("flag", FLAGS)
def test_the_state_goes_with_every_nth_frame_and_the_final_one_under_each_archive_flag(tmp_path, flag):
    n = 3
    out = _run(tmp_path, FT=0.04, DTOUT=0.01, ARCHIVEFLAG=flag, STATEEVERY=n)
    assert out.returncode == 0, out.stderr[-2000:]
    frames = _frames(tmp_path)
    assert [f for f, _, _ in frames] == list(range(len(frames)))
    if flag != "user":
        # a frame per step: more frames than the five output times of the deck, so the flag acts
        assert len(frames) > 5
    final = frames[-1][0]
    assert not frames[0][2]            # the initial frame never carries it
    assert [f for f, _, s in frames if s] == sorted({f for f in range(n, final + 1, n)} | {final})
    # and the same run without --state-every: the final frame only
    out = _run(tmp_path / "default", FT=0.04, DTOUT=0.01, ARCHIVEFLAG=flag)
    assert out.returncode == 0, out.stderr[-2000:]
    default = _frames(tmp_path / "default")
    assert [f for f, _, s in default if s] == [default[-1][0]]
    assert [t for _, t, _ in default] == [t for _, t, _ in frames]  # the flag, not --state-every, decides the frames


# --- a run that dies, hot started from its last state frame ----------------------------------------------------------

def _warnings(out):
    return [l for l in out.stderr.splitlines() if "RuntimeWarning: hot start" in l]


MODEL_STEP_FRAMES_ARE_NOT_RESTARTABLE = pytest.mark.xfail(
    strict=True, reason="EVERY_MODEL_STEP writes a frame (and the state with it, when it is due) after each MODEL's step, "
    "between the steps of the other models of the system step, so the archive holds a state of the system that never "
    "existed: a hot start from it runs but is not the uninterrupted run (damBreakLevelSet, 5 models: u differs by 1.5 "
    "in a dof at t = 0.06). Nothing uses it with a hot start (re_gl_6_3d writes frames this way)")


@pytest.mark.parametrize("flag", ["user", "sequence", pytest.param("model", marks=MODEL_STEP_FRAMES_ARE_NOT_RESTARTABLE)])
def test_a_run_killed_after_frame_k_continues_exactly_from_its_last_state_frame(tmp_path, flag):
    """frames 0..k written, k = 8 with N = 3 (user: the output frames are 0..6, so k = 5 with N = 2): the last
    state frame is the last multiple of N at or before k, and the hot start from its time is the uninterrupted run."""
    n, kill = (2, 5) if flag == "user" else (3, 8)
    ft, dtout = 0.06, 0.01
    full = _run(tmp_path / "full", FT=ft, DTOUT=dtout, ARCHIVEFLAG=flag)
    assert full.returncode == 0, full.stderr[-2000:]
    crash = _run(tmp_path / "crash", FT=ft, DTOUT=dtout, ARCHIVEFLAG=flag, STATEEVERY=n, CRASHAFTERFRAME=kill)
    assert crash.returncode != 0 and "CRASHAFTERFRAME" in crash.stderr
    frames = _frames(tmp_path / "crash")
    assert [f for f, _, _ in frames] == list(range(kill + 1))
    state_frames = [(f, t) for f, t, s in frames if s]
    assert state_frames and state_frames[-1][0] == (kill // n) * n
    t_state = state_frames[-1][1]
    assert state_frames[-1][0] < kill          # the frames after it carry the solution only
    for name in ("u.csv", "accepted.txt", "retries.txt"):
        if os.path.exists(str(tmp_path / "crash" / name)):
            os.remove(str(tmp_path / "crash" / name))
    hot = _run(tmp_path / "crash", FT=ft, DTOUT=dtout, ARCHIVEFLAG=flag, STATEEVERY=n, HOTSTART=repr(t_state + 1.0e-9))
    assert hot.returncode == 0, hot.stderr[-2000:]
    assert not _warnings(hot)
    a, b = _u(tmp_path / "full"), _u(tmp_path / "crash")
    assert a.shape == b.shape
    assert numpy.array_equal(a, b), numpy.abs(a[:, 4] - b[:, 4]).max()


def test_a_hot_start_from_a_frame_after_the_last_state_frame_restarts_from_its_solution(tmp_path):
    flag, n, kill = "sequence", 3, 8
    crash = _run(tmp_path / "crash", FT=0.06, DTOUT=0.01, ARCHIVEFLAG=flag, STATEEVERY=n, CRASHAFTERFRAME=kill)
    assert crash.returncode != 0
    frames = _frames(tmp_path / "crash")
    t_late = frames[kill][1]                   # frame 8, which carries the solution only
    assert not frames[kill][2]
    hot = _run(tmp_path / "crash", FT=0.06, DTOUT=0.01, ARCHIVEFLAG=flag, STATEEVERY=n, HOTSTART=repr(t_late + 1.0e-9))
    assert hot.returncode == 0, hot.stderr[-2000:]
    warned = _warnings(hot)
    assert len(warned) == 1 and "carries the solution only" in warned[0]
    # the log writes t with %g: the hot start is given the time a little later, so that it finds frame 8 whatever the digits
    assert "frame 8 carries the solution only" in warned[0] and "solver state of step 6 only" in warned[0]
