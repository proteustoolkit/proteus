"""C14 round 4: the linear initial-guess predictor of HeuristicNL_dt_controller across a hot start.

The Celia sand column of test/richards/test_1 (Richards, van Genuchten-Mualem, Newton, 3-6 iterations per step) is
run by test/step_retry_mpi.py under ``HeuristicNL_dt_controller`` with ``useInitialGuessPredictor = True``
(``re_vgm_sand_1d_predictor_n.py``): uninterrupted to t = 1 d (500 steps), and stopped at t = 0.1 d then hot started
(continue). The step controller's ``state()`` (``StepControl._InitialGuessPredictorState``: u^n, u^{n-1}, dt^n and
the flag that there is a history) is what the hot start puts back.

* The predictor acts (C14 round 5, cekees's decision 2026-12-06): ``setInitialGuess`` builds y^{n+1,p} in the free
  unknowns and writes them into the model's dofs with ``setUnknowns(u)``. Until round 4 it called ``setFreeDOF(u)``,
  which copies the dofs (still y^n) back over the prediction, so the predictor never acted and a run with it was bit
  for bit the run without it. Acting, it needs 1538 -> 1085 Newton iterations over the 500 steps of this deck
  (``test_the_predictor_acts`` and ``test_the_predictor_acts_in_both_controllers``).
* A hot start without the state starts its first Newton from y^n, and the trajectory differs by 5.3e-11 (relative L2
  of u at t = 1 d); with it the continued run is bitwise the uninterrupted one, serially, and on another number of
  ranks to rounding (1e-14, the unknowns moved by ``StateRepartition`` as space U).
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


def test_the_predictor_acts(tmp_path):
    """The predictor reaches the nonlinear solve: fewer Newton iterations than with none, another u (the same
    problem to the Newton tolerance). Before C14 round 5 ``setInitialGuess`` ended in ``setFreeDOF(u)``, which copied
    the dofs back over the prediction, and the two runs were the same bit for bit."""
    with_predictor = _run(tmp_path, "with")
    without = _run(tmp_path, "without", extra={"NOPREDICTOR": "1"})
    assert _steps(with_predictor)[:, 2].sum() < 0.8 * _steps(without)[:, 2].sum()
    assert 0.0 < _rel(_u(without), _u(with_predictor)) < 1.0e-6


class _FakeLevel(object):
    """A level model that records which way the predicted unknowns are copied."""

    def __init__(self):
        self.calls = []

    def setUnknowns(self, u):
        self.calls.append(("setUnknowns", u.copy()))

    def setFreeDOF(self, u):
        self.calls.append(("setFreeDOF", u.copy()))

    def getResidual(self, u, r):
        self.calls.append(("getResidual", None))


def _fake_controller(name, solverFailures):
    from proteus import StepControl
    c = object.__new__(getattr(StepControl, name))
    level = _FakeLevel()
    c.model = type("M", (), {"levelModelList": [level]})()
    c.useInitialGuessPredictor = True
    c.predictorHistoryIsValid = True
    c.solverFailures = solverFailures
    c.uListSave = [np.array([2.0, 4.0])]
    c.unm1ListSave = [np.array([1.0, 3.0])]
    c.t_model, c.t_model_last, c.dt_nm1, c.dt_model = 1.5, 1.0, 1.0, 0.5
    # Gustafsson also asks the time integration for its own predictor first
    level.timeIntegration = type("TI", (), {"setInitialGuess": lambda self: None})()
    return c, level


@pytest.mark.parametrize("name", ["HeuristicNL_dt_controller", "GustafssonFullNewton_dt_controller"])
def test_the_predictor_acts_in_both_controllers(name):
    """Both controllers write y^{n+1,p} = y^n + (y^n - y^{n-1})(t - t^n)/dt^n into the dofs (``setUnknowns``) and
    never call ``setFreeDOF``, which would copy the dofs back over it."""
    c, level = _fake_controller(name, 0)
    u, r = np.array([-9.0, -9.0]), np.zeros(2)
    c.setInitialGuess([u], [r])
    kinds = [k for k, _ in level.calls]
    assert kinds == ["setUnknowns", "getResidual"]
    assert np.allclose(level.calls[0][1], [2.5, 4.5])
    assert np.allclose(u, [2.5, 4.5])


@pytest.mark.parametrize("name", ["HeuristicNL_dt_controller", "GustafssonFullNewton_dt_controller"])
def test_a_step_retried_with_another_step_size_starts_from_u_n(name):
    """The predictor serves the first attempt of a step and a retry that repeats it; a retry that cuts the step starts
    from y^n. The levee deck of test_vdft_reproduce_smoke.py cycles between two residual norms on the extrapolated guess,
    at every step size down to 4e-5, and converges in 3-4 iterations from y^n."""
    c, level = _fake_controller(name, 0)
    u, r = np.array([-9.0, -9.0]), np.zeros(2)
    c.setInitialGuess([u], [r])
    assert np.allclose(u, [2.5, 4.5])
    # the solve failed: the controller cuts the step, t_model follows
    c.solverFailures = 1
    c.dt_model, c.t_model = 0.25, 1.25
    c.setInitialGuess([u], [r])
    assert np.allclose(u, [2.0, 4.0])
    assert [k for k, _ in level.calls[2:]] == ["setUnknowns", "getResidual"]


@pytest.mark.parametrize("name", ["HeuristicNL_dt_controller", "GustafssonFullNewton_dt_controller"])
def test_a_step_retried_at_the_same_step_size_repeats_its_guess(name):
    """The retried step is the step without the failure (test_kernel_retry_state.py: m_comp_co2, bitwise)."""
    c, level = _fake_controller(name, 0)
    u, r = np.array([-9.0, -9.0]), np.zeros(2)
    c.setInitialGuess([u], [r])
    first = u.copy()
    c.solverFailures = 1
    u[:] = -9.0
    c.setInitialGuess([u], [r])
    assert np.array_equal(u, first)


def test_a_hot_start_continues_the_predictor_serially_bitwise(tmp_path):
    acting = {}
    full = _run(tmp_path, "full", extra=acting)
    hot = _hot(tmp_path, "state", 1, 1, acting)
    assert np.array_equal(_steps(full, float(T0)), _steps(hot, float(T0)))
    assert np.array_equal(_u(full), _u(hot))


def test_the_coarse_levels_history_does_not_reach_the_solution(tmp_path):
    """The state carries the predictor's history of the finest level only. A two-level column (21 -> 41 nodes: the
    coarse level builds and predicts its own unknowns too) continues bitwise anyway: Newton solves on the finest level
    and nothing of the coarse levels' unknowns reaches it (``multilevelNonlinearSolver = Newton``; a nested iteration
    or FAS solver would read them, and no deck selects one with this controller)."""
    levels = {"NLEVELS": "2"}
    full = _run(tmp_path, "full", extra=levels)
    hot = _hot(tmp_path, "levels", 1, 1, levels)
    assert len(_u(full)) == 41
    assert np.array_equal(_steps(full, float(T0)), _steps(hot, float(T0)))
    assert np.array_equal(_u(full), _u(hot))


def test_without_the_state_a_hot_start_starts_its_first_newton_from_u_n(tmp_path):
    """The control: with the controller's state taken away the continued run is the 5e-11 off one."""
    acting = {}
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
    acting = {}
    full = _run(tmp_path, "full", ranks[1], acting)
    hot = _hot(tmp_path, "ranks", ranks[0], ranks[1], acting)
    assert np.array_equal(_steps(full, float(T0)), _steps(hot, float(T0)))
    difference = _rel(_u(full), _u(hot))
    if ranks[0] == ranks[1]:
        assert difference == 0.0
    else:
        assert difference < 1.0e-12, difference


def test_gustafsson_carries_the_weights_of_its_error_norm():
    """GustafssonFullNewton's temporal error is measured against atol + rtol |m^n| (``WeightedNorm.setWeight`` in
    ``updateTimeHistory``): the first step after a hot start needs the weights the uninterrupted run holds, not the
    unit weights of a controller that has taken no step. They are state, one row per element (space E)."""
    from proteus import StepControl
    from proteus.LinearAlgebraTools import WeightedNorm

    def controller(weights=None):
        c = object.__new__(StepControl.GustafssonFullNewton_dt_controller)
        c.useInitialGuessPredictor = True
        c.predictorHistoryIsValid = True
        c.dt_nm1 = 0.25
        c.uListSave = [np.array([2.0, 4.0])]
        c.unm1ListSave = [np.array([1.0, 3.0])]
        c.errorNorm = {0: WeightedNorm((5, 3), 1.0e-5, 1.0e-3)}
        if weights is not None:
            c.errorNorm[0].setWeight(weights)
        return c

    m = np.random.RandomState(1).rand(5, 3)
    old = controller(m)
    state = old.state()
    assert set(state) == {"predictorHistoryIsValid", "dt_nm1", "un", "unm1", "errorWeight_0"}
    assert old.state_spaces()["errorWeight_0"] == "E" and old.state_spaces()["un"] == "U"
    new = controller()
    assert not np.array_equal(new.errorNorm[0].weight, old.errorNorm[0].weight)
    new.set_state(state)
    assert np.array_equal(new.errorNorm[0].weight, old.errorNorm[0].weight)
    # the same error is the same norm
    error = np.random.RandomState(2).rand(5, 3)
    assert new.errorNorm[0].norm(error, 2) == old.errorNorm[0].norm(error, 2)
    # without a predictor the weights are still carried; a controller with no error norm (BackwardEuler) carries none
    old.useInitialGuessPredictor = False
    assert set(old.state()) == {"errorWeight_0"}
    old.errorNorm = None
    assert old.state() is None
