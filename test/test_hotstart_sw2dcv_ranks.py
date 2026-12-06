"""C14 round 4: a hot start of SW2DCV (the edge-based SSP22 shallow water model) on another number of ranks.

SW2DCV's integrator state held ``transport_dLow``, one value per nonzero of the rank's matrix: an array that fits no
space, so M1 (``StateRepartition``) refused the whole state naming it and the hot start fell back to a restart. dLow is
the low-order dissipation of the step's initial solution: it is no longer carried, ``set_state`` recomputes it from the
restored ``u_dof_last`` and ``hEps`` (``RKEV.calculateEdgeBasedCFL``).

SWFlow circular_damBreak (sw_model 0, 2D, 3 components, ~8800 dofs; 18 steps in [0.1, 0.3]), stopped at t = 0.1 and continued,
against the uninterrupted run on the new number of ranks (relative L2 of the dofs at t = 0.3; ceds-model, partition pinned):
  before (restart fallback, state refused):  2 -> 3 and 1 -> 2: 1.5e-5 / 1.5e-4 / 1.5e-4 (h, hu, hv), dt differs 1.3e-7
  after:  1 -> 1, 2 -> 2 bitwise; 2 -> 3, 3 -> 2, 1 -> 2, 2 -> 1: 4e-14 / 6e-13 / 5e-13, dt 8e-13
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


def _find_mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _find_mpiexec()
pytestmark = pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")


def _pythonpath():
    """The child runs the parent's proteus (its build): the parent's sys.path, not a guess at the checkout."""
    return os.pathsep.join([p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]).strip(os.pathsep)


def _run(tmp, name, ranks, extra=None):
    out = os.path.join(str(tmp), name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="1", ITSLOG="its.txt", STEPEXACT="1",
               DIR=os.path.join(HERE, "SWFlow"), SO="--SWEs circular_damBreak.py",
               OPTS="sw_model=0 final_time=0.3 dt_output=0.1", PETSC_OPTIONS="-mat_partitioning_type current",
               PYTHONPATH=_pythonpath())
    env.update(extra or {})
    cmd = [sys.executable, HARNESS]
    if ranks > 1:
        env.setdefault("FI_PROVIDER", "tcp")
        cmd = [MPIEXEC, "-n", str(ranks)] + cmd
    subprocess.run(cmd, cwd=out, env=env, check=True, capture_output=True, timeout=900)
    return out


def _hot(tmp, name, ranks_stop, ranks_hot):
    stop = _run(tmp, name + "_stop", ranks_stop, {"STOPAT": "0.1"})
    hot = os.path.join(str(tmp), name + "_hot")
    shutil.copytree(stop, hot)
    for f in ["its.txt"] + glob.glob(os.path.join(hot, "u*.csv")):
        if os.path.exists(f):
            os.remove(f)
    return _run(tmp, name + "_hot", ranks_hot, {"HOTSTART": "0.1"})


def _dofs(directory):
    """The dofs sorted by (component, x, y, z), one row per node (the ranks' ghost copies dropped)."""
    files = sorted(glob.glob(os.path.join(directory, "u.csv")) + glob.glob(os.path.join(directory, "u[0-9]*.csv")))
    a = np.vstack([np.atleast_2d(np.loadtxt(f, delimiter=",", skiprows=1)) for f in files])
    a = a[np.lexsort((a[:, 3], a[:, 2], a[:, 1], a[:, 0]))]
    keep = np.ones(len(a), dtype=bool)
    keep[1:] = np.any(a[1:, :4] != a[:-1, :4], axis=1)
    return a[keep]


def _steps(directory, after):
    a = np.loadtxt(os.path.join(directory, "its.txt"), usecols=(1, 2, 3, 4))
    a = a[a[:, 3] == 0][:, :3]
    return a[a[:, 0] > after + 1e-12]


@pytest.mark.parametrize("ranks", [(1, 1), (2, 2), (2, 3), (3, 2), (1, 2), (2, 1)], ids=lambda r: "%d_to_%d" % r)
def test_sw2dcv_continues_on_another_number_of_ranks(tmp_path, ranks):
    full = _run(tmp_path, "full", ranks[1])
    hot = _hot(tmp_path, "hot", ranks[0], ranks[1])
    a, b = _dofs(full), _dofs(hot)
    assert a.shape == b.shape
    fs, hs = _steps(full, 0.1), _steps(hot, 0.1)
    assert len(fs) == len(hs)
    log = open(glob.glob(os.path.join(hot, "*.log"))[0]).read()
    if ranks[0] == ranks[1]:
        assert np.array_equal(a, b) and np.array_equal(fs, hs)
    else:
        assert "is moved to this partition" in log and "was refused" not in log
        assert np.abs(fs[:, 1] - hs[:, 1]).max() < 1.0e-10 * fs[:, 1].max()
        for component in set(a[:, 0]):
            m = a[:, 0] == component
            assert np.linalg.norm(a[m, 4] - b[m, 4]) < 1.0e-10 * max(np.linalg.norm(a[m, 4]), 1.0e-300)
