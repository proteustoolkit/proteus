"""C14 round 6: a hot start of the strength-reduction path of ElastoPlastic (gravity steps, then SRF += 0.05 per step).

``ElastoPlastic.state()`` carries ``SRF``, ``gravityStep``, ``lastStepWasGravityStep``, the material properties the
reduction scaled in place and the strain history; until this round only the load-stepping history was measured
(test_hotstart_solid.py), the rest was read from the code. The deck is the K0 column of a Drucker-Prager soil under
its own weight (a 2 x 2 x 1 tetrahedral slab, rollers on the sides, fixed base): two elastic gravity steps (t = 1, 2),
then one step per output time at SRF = 1.0, 1.05, ... With cohesion 20 the base yields at the step of SRF = 1.2
(plastic strain 4.6e-6 at t = 6, 3.1e-5 at t = 7). The run to t = 8 is compared with the run stopped at t = 5 (SRF 1.1
solved, 1.15 next, before any yield) and hot started (continue); `restart` is the control.
"""
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("h5py")
from . import slab_mesh, solid_deck

E, NU, RHO, H, G = 2.0e5, 0.3, 20.0, 1.0, 9.81
COHESION, PHI = 20.0, 0.3
T_STOP, T_END = 5, 8


def _leg(directory, opts, t_end, hot=None):
    cwd = os.getcwd()
    os.chdir(directory)
    try:
        bf = slab_mesh.boundaryFlags
        slab_mesh.rectangle('srf_mesh', 2, 2, 1.0, H)
        p = solid_deck.physics('srf_p', 'srf_mesh', bf, solid_deck.material(E, NU, cohesion=COHESION, model=solid_deck.MCDP,
                                                                         phi=PHI, density=RHO), g=(0.0, -G, 0.0))
        zero = solid_deck.zero
        solid_deck.boundary_conditions(p, {0: {bf['left']: zero, bf['right']: zero}, 1: {bf['bottom']: zero},
                                           2: {bf['back']: zero, bf['front']: zero}})
        n = solid_deck.numerics('srf_n', 1, tnList=[float(t) for t in range(t_end + 1)])
        if hot:
            opts.hotStart, opts.hotStartTime, opts.hotStartMode = True, float(T_STOP), hot
        ns, m = solid_deck.run(p, n, 'srf', opts)
        c = m.coefficients
        return {"dof": np.concatenate([m.u[ci].dof for ci in range(3)]), "plastic": m.q['plasticStrain'].copy(),
                "strain_last": m.q['strain_last'].copy(), "properties": c.materialProperties.copy(),
                "SRF": c.SRF, "gravityStep": c.gravityStep}
    finally:
        os.chdir(cwd)


@pytest.fixture
def legs(tmp_path):
    from proteus import runtime
    (tmp_path / "full").mkdir()
    full = _leg(tmp_path / "full", runtime.RunOptions(), T_END)
    (tmp_path / "stop").mkdir()
    _leg(tmp_path / "stop", runtime.RunOptions(), T_STOP)
    out = {"full": full}
    for mode in ("continue", "restart"):
        shutil.copytree(tmp_path / "stop", tmp_path / mode)
        out[mode] = _leg(tmp_path / mode, runtime.RunOptions(), T_END, hot=mode)
    return out


def test_the_run_reduces_the_strength_and_yields(legs):
    full = legs["full"]
    assert full["gravityStep"] == 0
    assert abs(full["SRF"] - 1.3) < 1.0e-12
    assert np.abs(full["plastic"]).max() > 1.0e-5
    # c / SRF and atan(tan(phi) / SRF) of the last reduction
    assert abs(full["properties"][0, 6] - COHESION/1.3) < 1.0e-9


def test_continue_reproduces_the_strength_reduction_bitwise(legs):
    full, hot = legs["full"], legs["continue"]
    assert hot["SRF"] == full["SRF"] and hot["gravityStep"] == full["gravityStep"]
    for k in ("properties", "dof", "plastic", "strain_last"):
        assert np.array_equal(full[k], hot[k]), (k, np.abs(full[k] - hot[k]).max())


def test_restart_loses_the_reduction(legs):
    """The control: a restart rebuilds the history from the solution (SRF at its initial 1.0, no plastic strain: the
    measured run ends at SRF 1.05 with none, against 1.3 and 5.2e-5)."""
    full, hot = legs["full"], legs["restart"]
    assert hot["SRF"] < full["SRF"] - 0.1
    assert np.abs(hot["plastic"]).max() < 0.5*np.abs(full["plastic"]).max()
