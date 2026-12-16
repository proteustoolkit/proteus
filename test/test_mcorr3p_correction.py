"""The MCorr3P level solvers other than Newton (ElementNewton, ElementConstantNewton, GlobalConstantNewton, DummyNewton) on the 2D rising bubble.

MCorr.py has a deck switch for them (``correctionType`` of the vortex2D deck, test/levelset/vortex2D/test_mcorr_correction_types.py);
MCorr3P.py carries the same four classes and no deck selected any. mcorr3p_correction_mpi.py runs the rising-bubble deck
(RANS3PF, VOF3P, NCLS3P, RDLS, MCorr3P; t = 0.004) with MCorr3P on the solver named by CORRECTION. What is checked:

- 'none', 'dg' and 'dgp0' run: the model used the named class, its dofs are finite;
- 'none' leaves the level set uncorrected (every dof 0);
- Newton (the deck's own) conserves the VOF mass to roundoff (3e-17), as the reference the others are read against.

Fixed in the C0 kernel-bugs round: 'global' (GlobalConstantNewton) failed in MCorr3P.globalConstantRJ with
``R = np.array(dtype=float)`` (TypeError) and then with four arguments shifted by one (q_vos = offset, stride_u = the
residual, ...); it now conserves the mass as Newton does (5e-17 against 3e-17).
C0 round 27: 'dg' and 'dgp0' no longer diverge. An element whose Jacobian is singular (outside the smoothed Heaviside band: no local
root) keeps u = 0, and a step that does not decrease the residual is undone; max |q_u| is 0.19 ('dg') and 0.09 ('dgp0') against 8e14 and
4e7 before (Newton: 5e-5). Measured on this deck: the element imbalances sum_e |int r dV| go from 1.16e-2 to 7.0e-4 ('dg') and from
3.83e-2 to 9.4e-3 ('dgp0'; its 38 corrected elements reach 6e-11, the others have no root in reach); serial = 2 ranks
(test_mcorr_element_solves.py). The correction stays in q_u: the dofs are a CG P1 field, so they stay 0 and the model's mass error stays that of
'none' (0.0155). That is what is pinned here; a DG-valued correction state would be a new feature.
"""
import importlib.util
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_output", os.path.join(HERE, "launch_output.py"))
launch_output = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch_output)
HELPER = os.path.join(HERE, "mcorr3p_correction_mpi.py")


def _run(cwd, correction):
    env = dict(os.environ, OMP_NUM_THREADS="1", CORRECTION=correction, MCORR_MODEL="MCorr3P")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [HERE, env.get("PYTHONPATH", "")]).strip(os.pathsep)
    launch_output.run([sys.executable, HELPER], cwd=cwd, env=env, timeout=900)
    return json.load(open(os.path.join(str(cwd), "mcorr3p.json")))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = {}
    for correction in ("newton", "none", "global", "dg", "dgp0"):
        d = tmp_path_factory.mktemp(correction)
        out[correction] = _run(d, correction)
    return out


def test_newton_conserves_the_mass(runs):
    assert runs["newton"]["solver"] == "Newton"
    assert runs["newton"]["mass_error"] < 1e-12


@pytest.mark.parametrize("correction, solver", [("none", "DummyNewton"), ("global", "GlobalConstantNewton"), ("dg", "ElementNewton"), ("dgp0", "ElementConstantNewton")])
def test_the_named_level_solver_runs(runs, correction, solver):
    assert runs[correction]["solver"] == solver
    assert runs[correction]["finite"]


def test_none_leaves_the_level_set_uncorrected(runs):
    assert runs["none"]["distinct"] == 1


def test_global_correction_conserves_the_mass(runs):
    assert runs["global"]["distinct"] == 1, "the global correction is one constant for every dof"
    assert runs["global"]["mass_error"] < 1e-12


def test_dg_and_dgp0_correct_the_quadrature_values_only(runs):
    for correction in ("dg", "dgp0"):
        r = runs[correction]
        assert r["distinct"] == 1, "a CG dof cannot hold the element-wise correction"
        assert r["mass_error"] == pytest.approx(runs["none"]["mass_error"], rel=1e-6)
        assert r["qu_max"] < 1.0, "the element Newton diverges again (8e14 and 4e7 before the round 27 fix)"
        assert r["n_moved"] > 0
        assert r["sum_abs_residual"] < 0.3 * r["sum_abs_before"], r   # 0.06 ('dg'), 0.245 ('dgp0')
    # the constant per element converges wherever it moves: 6e-11
    assert runs["dgp0"]["max_moved_residual"] < 1e-9
