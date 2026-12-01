"""A hot start of the load-stepping solid model (C14 note 3.5 row l): the plastic strain is history.

Confined compression past yield, unloading and reverse yield (the path of test_confined_compression.py), run in three
legs of one load step each. The archive of the first two (t = 0 to 2) is hot started (`continue`) for the third; the plastic
strain after it must be the uninterrupted run's. ElastoPlastic.Coefficients carries strain_last, plasticStrain (the model's
own history, which a rebuilt state starts at zero) and plasticStrain_last at the quadrature points of the elements and
of the exterior faces. `restart` (the history rebuilt from the solution) is the control: it loses the plastic strain.
"""
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("h5py")
from proteus import NumericalSolution
from . import confined_compression as cc
from . import slab_mesh, solid_deck

M = cc.E*(1.0 - cc.NU)/((1.0 + cc.NU)*(1.0 - 2.0*cc.NU))
EPS_Y = cc.SY*(1.0 - cc.NU)/(1.0 - 2.0*cc.NU)/M
PATH = -EPS_Y*np.array([3.0, 1.0, -0.5])  # load past yield, unload inside the elastic range, into reverse yield


def _leg(directory, opts, t_end, hot=None):
    """Run the path to t_end in directory; hot = None or the hot start mode ('continue', 'restart') from t = 2."""
    cwd = os.getcwd()
    os.chdir(directory)
    try:
        path = np.concatenate(([0.0], PATH))
        times = np.arange(len(path), dtype='d')
        slab_mesh.rectangle('cc_mesh', 2, 2, 1.0, cc.LY)
        p = solid_deck.physics('cc_p', 'cc_mesh', cc.bf, solid_deck.material(cc.E, cc.NU, cohesion=0.5*cc.SY,
                                                                          model=solid_deck.VON_MISES), loadStepping=True)
        zero = solid_deck.zero
        b = cc.bf
        solid_deck.boundary_conditions(p, {0: {b['left']: zero, b['right']: zero},
                                           1: {b['bottom']: zero, b['top']: lambda x, t: cc.LY*np.interp(t, times, path)},
                                           2: {b['back']: zero, b['front']: zero}})
        n = solid_deck.numerics('cc_n', 1, tnList=times[times <= t_end])
        if hot:
            opts.hotStart, opts.hotStartTime, opts.hotStartMode = True, 2.0, hot
        ns, m = solid_deck.run(p, n, 'confined_compression', opts)
        return {"dof": [m.u[ci].dof.copy() for ci in range(3)], "strain": m.q['strain'].copy(),
                "plastic": m.q['plasticStrain'].copy()}
    finally:
        os.chdir(cwd)


def _worst(a, b):
    return max(np.abs(a[k] - b[k]).max() if k != "dof" else max(np.abs(x - y).max() for x, y in zip(a[k], b[k]))
               for k in ("dof", "strain", "plastic"))


@pytest.fixture
def legs(tmp_path, opts):
    from proteus import runtime
    (tmp_path / "full").mkdir()
    full = _leg(tmp_path / "full", runtime.RunOptions(), 3.0)
    (tmp_path / "stop").mkdir()
    _leg(tmp_path / "stop", runtime.RunOptions(), 2.0)
    out = {"full": full}
    for mode in ("continue", "restart"):
        shutil.copytree(tmp_path / "stop", tmp_path / mode)
        out[mode] = _leg(tmp_path / mode, runtime.RunOptions(), 3.0, hot=mode)
    return out


def test_continue_reproduces_the_plastic_history(legs):
    assert _worst(legs["full"], legs["continue"]) == 0.0, _worst(legs["full"], legs["continue"])


def test_restart_loses_the_plastic_strain(legs):
    """The control: the history rebuilt from the solution has no plastic strain."""
    assert _worst(legs["full"], legs["restart"]) > 1e-4, _worst(legs["full"], legs["restart"])
