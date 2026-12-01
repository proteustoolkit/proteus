"""A hot start of SW2D with SUPG stabilization (C14 note 3.5 row j): the stabilization lags the depth and the velocities.

The SUPG residual reads h_dof_sge, u_dof_sge, v_dof_sge, the dofs as they were at the end of the previous step
(LevelModel.calculateAuxiliaryQuantitiesAfterStep copies them), a construction-time copy after a hot start. The helper
sw2d_galerkin_mpi.py (the 1.0 / 0.5 dam break of test_sw2d_galerkin.py) runs 4 fixed steps; the archive of the first 2 is hot
started for the other two; the depth and momenta must be the uninterrupted run's. `restart` is the control.
"""
import importlib.util
import os
import shutil

import numpy
import pytest

pytest.importorskip("h5py")
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("test_sw2d_galerkin", os.path.join(HERE, "test_sw2d_galerkin.py"))
_sw2d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sw2d)


def _fields(a):
    return numpy.hstack([a["h"], a["hu"], a["hv"]])


@pytest.fixture(scope="module")
def legs(tmp_path_factory):
    root = tmp_path_factory.mktemp("sw2d")
    out = {}
    for ranks in (1, 2):
        if ranks == 2 and _sw2d.MPIEXEC is None:
            continue
        for name, extra in (("full", dict(NSTEPS=4)), ("stop", dict(NSTEPS=2))):
            d = root / ("%s%d" % (name, ranks))
            d.mkdir()
            out[name, ranks] = _fields(_sw2d._run(ranks, d, SUPG=1, **extra))
        for mode in ("continue", "restart"):
            d = root / ("%s%d" % (mode, ranks))
            shutil.copytree(root / ("stop%d" % ranks), d)
            out[mode, ranks] = _fields(_sw2d._run(ranks, d, SUPG=1, NSTEPS=4, HOTSTART=0.01, HOTSTARTMODE=mode))
    return out


@pytest.mark.parametrize("ranks", (1, 2))
def test_continue_is_the_run_that_was_not_stopped(legs, ranks):
    if ("full", ranks) not in legs:
        pytest.skip("needs mpiexec")
    worst = numpy.abs(legs["full", ranks] - legs["continue", ranks]).max()
    assert worst == 0.0 if ranks == 1 else worst < 1e-12, worst


@pytest.mark.parametrize("ranks", (1, 2))
def test_restart_differs_the_control(legs, ranks):
    if ("full", ranks) not in legs:
        pytest.skip("needs mpiexec")
    assert numpy.abs(legs["full", ranks] - legs["restart", ranks]).max() > 1e-9
