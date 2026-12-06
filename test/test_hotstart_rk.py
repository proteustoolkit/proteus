"""C14 round 4: the explicit SSP Runge-Kutta integrator (ExplicitRK_base) across a hot start.

The RKDG P1 linear advection of a rotating Gaussian (test/dg/la_gauss_2d: LinearSSPRKintegration, SSPRKNewton, 20 x 20 x 2
triangles, 600 steps to t = 1) is run by test/step_retry_mpi.py uninterrupted and stopped at t = 0.3 then hot started (continue).

* The DG space has no ``readFunctionXdmf`` (a hot start stopped at the first step with an AttributeError): the dofs of a
  continue hot start now come from the solver state (``NumericalSolution._dofsFromState``), and a hot start with no usable
  state says so by name.
* The integrator carries slot 0 of its stage values (m^n and the residual at u^n, ``ExplicitRK_base.state``). Measured
  (relative L2 of u at t = 1, continued vs uninterrupted): without it 1.0 (max abs 0.78), with it 0.0, bitwise, serial and
  on 1, 2, 3 ranks (ceds-model, element partition pinned, 1 layer of overlap, rank counts 2 -> 2, 2 -> 3, 3 -> 2, 1 -> 2,
  2 -> 1, the comparison rounds u to 1e-10 where it has to drop the overlap's duplicates; 2 -> 2 compared exactly: 0.0).
* The vortex / rotation decks' ``rk`` branch cannot build the integrator on the kernel level models NCLS/VOF; the error says why.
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
DECK = os.path.join(HERE, "dg")
T0 = "0.3"
PARALLEL_PETSC = ("-mat_partitioning_type current -dg_ksp_type gmres -dg_ksp_rtol 1e-14 -dg_ksp_atol 1e-14 "
                  "-dg_pc_type bjacobi -dg_sub_pc_type lu")


def _find_mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _find_mpiexec()
needs_mpi = pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")


def _pythonpath():
    """The child runs the parent's proteus (its build): the parent's sys.path, not a guess at the checkout."""
    return os.pathsep.join([p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]).strip(os.pathsep)


def _run(tmp, name, ranks=1, extra=None, check=True):
    out = os.path.join(str(tmp), name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="1", ITSLOG="its.txt", DIR=DECK, STEPEXACT="1",
               SO="la_gauss_2d_p.py la_gauss_2d_dgp1_rk_n.py", OPTS="",
               PYTHONPATH=_pythonpath())
    env.update(extra or {})
    cmd = [sys.executable, HARNESS]
    if ranks > 1:
        env["PETSC_OPTIONS"] = PARALLEL_PETSC
        env.setdefault("FI_PROVIDER", "tcp")
        cmd = [MPIEXEC, "-n", str(ranks)] + cmd
    done = subprocess.run(cmd, cwd=out, env=env, check=check, capture_output=True, text=True, timeout=900)
    return out, done


def _hot(tmp, name, ranks_stop, ranks_hot, extra=None, check=True):
    stop, _ = _run(tmp, name + "_stop", ranks_stop, dict(extra or {}, STOPAT=T0))
    hot = os.path.join(str(tmp), name + "_hot")
    shutil.copytree(stop, hot)
    for f in ["its.txt"] + glob.glob(os.path.join(hot, "u*.csv")):
        if os.path.exists(f):
            os.remove(f)
    return _run(tmp, name + "_hot", ranks_hot, dict(extra or {}, HOTSTART=T0), check=check)


def _files(directory):
    return sorted(glob.glob(os.path.join(directory, "u.csv")) + glob.glob(os.path.join(directory, "u[0-9]*.csv")))


def _values(directory):
    """Every rank's dofs in file order (for the same number of ranks, which partition alike)."""
    return np.concatenate([np.atleast_2d(np.loadtxt(f, delimiter=",", skiprows=1))[:, 4] for f in _files(directory)])


def _rows(directory):
    """The dofs with the overlap's duplicates dropped (rows rounded to 1e-10): comparable across rank counts."""
    a = np.vstack([np.atleast_2d(np.loadtxt(f, delimiter=",", skiprows=1)) for f in _files(directory)])
    a[:, 4] = np.round(a[:, 4], 10)
    return np.unique(a, axis=0)


def _steps(directory, after):
    a = np.loadtxt(os.path.join(directory, "its.txt"), usecols=(1, 2, 3, 4))
    a = a[a[:, 3] == 0][:, :3]
    return a[a[:, 0] > after + 1e-12]


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def test_a_hot_start_continues_the_rk_integrator_bitwise(tmp_path):
    full, _ = _run(tmp_path, "full")
    hot, _ = _hot(tmp_path, "state", 1, 1)
    assert np.array_equal(_steps(full, float(T0)), _steps(hot, float(T0)))
    assert np.array_equal(_values(full), _values(hot))


def test_without_the_integrators_state_the_continued_run_is_wrong(tmp_path):
    """The control: ExplicitRK_base.state() taken away, the hot start's slot 0 is rebuilt from the restart state."""
    full, _ = _run(tmp_path, "full")
    hot, _ = _hot(tmp_path, "nostate", 1, 1, {"NOSTATE": "LinearSSPRKintegration"})
    assert _rel(_values(full), _values(hot)) > 0.1


def test_a_hot_start_that_cannot_read_the_frame_needs_the_state_and_says_so(tmp_path):
    """A DG space cannot read its frame: in restart mode (which does not read the solver state) nothing can put the dofs
    back, and the error names the space's missing reader and the mode."""
    _, done = _hot(tmp_path, "restart", 1, 1, {"HOTSTARTMODE": "restart"}, check=False)
    assert done.returncode != 0
    assert "readFunctionXdmf" in done.stderr and "mode restart" in done.stderr


def test_the_kernel_level_models_say_why_they_cannot_take_the_rk_integrator(tmp_path):
    env = dict(os.environ, HS_TI_LS="rk", OMP_NUM_THREADS="1",
               PYTHONPATH=_pythonpath()+os.pathsep+HERE)
    done = subprocess.run([sys.executable, os.path.join(HERE, "hotstart_measure", "run_case.py"), str(tmp_path), "be", "1",
                           "full"], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode != 0
    assert "keeps its element residual" in done.stderr and "NCLS.RKEV" in done.stderr


@needs_mpi
@pytest.mark.parametrize("ranks", [(2, 2), (2, 3), (3, 2), (1, 2), (2, 1)], ids=lambda r: "%d_to_%d" % r)
def test_a_hot_start_continues_the_rk_integrator_on_ranks(tmp_path, ranks):
    full, _ = _run(tmp_path, "full", ranks[1])
    hot, _ = _hot(tmp_path, "ranks", ranks[0], ranks[1])
    assert np.array_equal(_steps(full, float(T0)), _steps(hot, float(T0)))
    if ranks[0] == ranks[1]:
        assert np.array_equal(_values(full), _values(hot))
    else:
        a, b = _rows(full), _rows(hot)
        assert a.shape == b.shape and np.array_equal(a, b)
