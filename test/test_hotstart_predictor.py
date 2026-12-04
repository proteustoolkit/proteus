"""C14 round 4: the linear initial-guess predictor of HeuristicNL_dt_controller across a hot start.

The Celia sand column of test/richards/test_1 (Richards, van Genuchten-Mualem, Newton, 3-6 iterations per step) is
run by test/step_retry_mpi.py under ``HeuristicNL_dt_controller`` with ``useInitialGuessPredictor = True``
(``re_vgm_sand_1d_predictor_n.py``): uninterrupted to t = 1 d (500 steps), and stopped at t = 0.1 d then hot started
(continue). The step controller's ``state()`` (``StepControl._InitialGuessPredictorState``: u^n, u^{n-1}, dt^n and
the flag that there is a history) is what the hot start puts back.

* The predictor as it stands does not act: ``setInitialGuess`` builds y^{n+1,p} in the free unknowns and then calls
  ``setFreeDOF(u)``, which copies the model's dofs (still y^n) back over them. A run with the predictor and one
  without it are bit for bit the same (``test_the_predictor_as_it_stands_does_not_act``). It is the whole reason the
  hot start of the 37 article decks that select it was bitwise before this state existed.
* The same controller with ``setUnknowns`` (``ActingPredictor``, ``PREDICTOR=acting``) uses it: 1538 -> 1085
  Newton iterations over the 500 steps. A hot start without the state starts its first Newton from y^n, and the
  trajectory differs by 5.3e-11 (relative L2 of u at t = 1 d); with it the continued run is bitwise the uninterrupted one,
  serially, and on another number of ranks to rounding (1e-14, the unknowns moved by ``StateRepartition`` as space U).
"""
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "step_retry_mpi.py")
DECK = os.path.join(HERE, "richards", "test_1")
T0 = "0.1"
#: the deck's Krylov solve in parallel (LU is refused there), tight enough for serial = N ranks to 1e-14
PARALLEL_PETSC = ("-mat_partitioning_type current -richards_ksp_type gmres -richards_ksp_rtol 1e-14 "
                  "-richards_ksp_atol 1e-14 -richards_pc_type asm -richards_pc_asm_overlap 1 "
                  "-richards_sub_pc_type lu -richards_ksp_max_it 500")


def _find_mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _find_mpiexec()
needs_mpi = pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")


def _pythonpath():
    """The child runs the parent's proteus (its build): the parent's sys.path, not a guess at the checkout."""
    return os.pathsep.join([p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]).strip(os.pathsep)


def _run(tmp, name, ranks=1, extra=None):
    """One run of the deck in tmp/name: ``extra`` are environment variables (STOPAT, HOTSTART, PREDICTOR...); the
    harness leaves its.txt (model t dt its rank per accepted step) and u.csv (u<rank>.csv in parallel)."""
    out = os.path.join(str(tmp), name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="1", ITSLOG="its.txt", DIR=DECK,
               SO="re_vgm_sand_10m_1d_p.py re_vgm_sand_1d_predictor_n.py", OPTS="STABILIZATION_TYPE=0 FCT=False",
               PYTHONPATH=_pythonpath())
    env.update(extra or {})
    cmd = [sys.executable, HARNESS]
    if ranks > 1:
        env["PETSC_OPTIONS"] = PARALLEL_PETSC
        env.setdefault("FI_PROVIDER", "tcp")
        cmd = [MPIEXEC, "-n", str(ranks)] + cmd
    subprocess.run(cmd, cwd=out, env=env, check=True, capture_output=True, timeout=900)
    return out


def _hot(tmp, name, ranks_stop, ranks_hot, extra=None):
    """Stop at T0 on ranks_stop, hot start (continue) on ranks_hot; the directory of the hot run."""
    stop = _run(tmp, name + "_stop", ranks_stop, dict(extra or {}, STOPAT=T0))
    hot = os.path.join(str(tmp), name + "_hot")
    shutil.copytree(stop, hot)
    for f in ["its.txt"] + glob.glob(os.path.join(hot, "u*.csv")):
        if os.path.exists(f):
            os.remove(f)
    return _run(tmp, name + "_hot", ranks_hot, dict(extra or {}, HOTSTART=T0))


def _u(directory):
    """The dofs of a run sorted by (x, y, z), one value per node (the ranks' ghost copies dropped)."""
    files = sorted(glob.glob(os.path.join(directory, "u.csv")) + glob.glob(os.path.join(directory, "u[0-9]*.csv")))
    a = np.vstack([np.atleast_2d(np.loadtxt(f, delimiter=",", skiprows=1)) for f in files])
    a = a[np.lexsort((a[:, 3], a[:, 2], a[:, 1], a[:, 0]))]
    keep = np.ones(len(a), dtype=bool)
    keep[1:] = np.any(a[1:, :4] != a[:-1, :4], axis=1)
    return a[keep][:, 4]


def _steps(directory, after=None):
    """(t, dt, Newton iterations) of the accepted model steps (rank 0's lines), after t = ``after``."""
    a = np.loadtxt(os.path.join(directory, "its.txt"), usecols=(1, 2, 3, 4))
    a = a[a[:, 3] == 0][:, :3]
    return a if after is None else a[a[:, 0] > after + 1e-12]


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def test_the_predictor_as_it_stands_does_not_act(tmp_path):
    """HeuristicNL's setInitialGuess ends in setFreeDOF(u), which copies the dofs back over the predicted unknowns:
    with and without the predictor the run is the same bit for bit. When this fails the predictor has been made to act
    (setUnknowns): the article decks' step sequences move, and ActingPredictor's tests below are the ones that gate it."""
    with_predictor = _run(tmp_path, "with")
    without = _run(tmp_path, "without", extra={"NOPREDICTOR": "1"})
    assert np.array_equal(_u(with_predictor), _u(without))
    assert np.array_equal(_steps(with_predictor), _steps(without))


def test_the_predictor_that_acts_saves_newton_iterations(tmp_path):
    """The control of the tests below: ActingPredictor is a predictor (fewer iterations than none, another u)."""
    acting = _run(tmp_path, "acting", extra={"PREDICTOR": "acting"})
    plain = _run(tmp_path, "plain", extra={"NOPREDICTOR": "1"})
    assert _steps(acting)[:, 2].sum() < 0.8 * _steps(plain)[:, 2].sum()
    assert 0.0 < _rel(_u(plain), _u(acting)) < 1.0e-6


def test_a_hot_start_continues_the_predictor_serially_bitwise(tmp_path):
    acting = {"PREDICTOR": "acting"}
    full = _run(tmp_path, "full", extra=acting)
    hot = _hot(tmp_path, "state", 1, 1, acting)
    assert np.array_equal(_steps(full, float(T0)), _steps(hot, float(T0)))
    assert np.array_equal(_u(full), _u(hot))


def test_without_the_state_a_hot_start_starts_its_first_newton_from_u_n(tmp_path):
    """The control: with the controller's state taken away the continued run is the 5e-11 off one."""
    acting = {"PREDICTOR": "acting"}
    full = _run(tmp_path, "full", extra=acting)
    hot = _hot(tmp_path, "nostate", 1, 1, dict(acting, NOPREDICTORSTATE="1"))
    difference = _rel(_u(full), _u(hot))
    assert 1.0e-12 < difference < 1.0e-6, difference


@needs_mpi
@pytest.mark.parametrize("ranks", [(2, 2), (2, 3), (1, 2), (3, 2)], ids=lambda r: "%d_to_%d" % r)
def test_a_hot_start_continues_the_predictor_on_ranks(tmp_path, ranks):
    """The state moves with the unknowns (space U): the continued run on another number of ranks follows the
    uninterrupted run on the new one to rounding, with the same steps and the same iterations; on the same number of
    ranks it is bitwise."""
    acting = {"PREDICTOR": "acting"}
    full = _run(tmp_path, "full", ranks[1], acting)
    hot = _hot(tmp_path, "ranks", ranks[0], ranks[1], acting)
    assert np.array_equal(_steps(full, float(T0)), _steps(hot, float(T0)))
    difference = _rel(_u(full), _u(hot))
    if ranks[0] == ranks[1]:
        assert difference == 0.0
    else:
        assert difference < 1.0e-12, difference
