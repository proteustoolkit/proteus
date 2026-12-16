"""The Jacobian oracle (C0 round 22): every mprans model of a few small decks has the Jacobian of its residual.

``jacobian_oracle.check_model`` compares a LevelModel's assembled Jacobian with central finite differences of its residual
(``jacobian_oracle_decks.py`` has the decks, ``jacobian_oracle_table.py`` prints the table for all of them). A kernel whose Jacobian is
the derivative gives 1e-7 or less (the finite-difference noise of the large RANS2P/RANS3PF blocks is the floor); this test fails when a
model that was exact stops being exact, with the faces weak (the decks as they are), declared open (``JAC_KINDS=none``) or declared strong.

The models that are approximate on purpose are listed here by name, with what they leave out, and the test checks that they are
still approximate in the way they were (a bound from above, so that a change that makes one exact is noticed and the list shortened):

* ``RDLS``: the SUPG term differentiates the residual of the eikonal equation inside the stabilization (the adjoint ``Lstar`` and ``tau``
  are lagged); error 2e-2 .. 5e-1 on every deck.
* ``VOS3P``: explicit lumped-mass solver, there is no Newton Jacobian to compare.
* ``RANS2P_IB``: the SGE stabilization drops the cross-component terms.
* the ``fullNewtonFlag=False`` decks (VOF3P, NCLS3P in the TwoStageNewton rising bubble) are exact here because the oracle assembles the
  full Jacobian: the solver's reduced one is not what is checked.
"""
import os

import pytest

from jacobian_oracle_decks import DECKS
from jacobian_oracle_table import run as run_deck

EXACT = 1.0e-5
APPROXIMATE = {"RDLS": 1.0, "RANS2P_IB": 1.0}
EXPLICIT = {"VOS3P"}


@pytest.fixture(scope="module")
def scratch(tmp_path_factory):
    return str(tmp_path_factory.mktemp("jacobian_oracle"))


def check(name, scratch, kinds=""):
    import os
    if kinds:
        os.environ["JAC_KINDS"] = kinds
    try:
        recs = run_deck(name, os.path.join(scratch, name + kinds))
    finally:
        os.environ.pop("JAC_KINDS", None)
    assert recs and "error" not in recs[0], recs
    return recs


def assert_models(recs):
    for r in recs:
        if "skipped" in r or r["model"] in EXPLICIT:
            continue
        if r["model"] in APPROXIMATE:
            assert r["maxErr"] < APPROXIMATE[r["model"]], r
            continue
        assert r["maxErr"] < EXACT, (r["model"], r["name"], r["maxErr"], r["worstBlock"])


@pytest.mark.parametrize("deck", ["damBreak-clsvof", "rising_bubble", "richards-1d"])
def test_models_have_the_jacobian_of_their_residual(deck, scratch):
    assert_models(check(deck, scratch))


@pytest.mark.parametrize("kinds", ["none", "strong"])
def test_open_and_strong_faces_have_the_jacobian_of_their_residual(kinds, scratch):
    assert_models(check("damBreak-turbulence", scratch, kinds))


def test_rdls_is_approximate_on_purpose(scratch):
    rdls = [r for r in check("damBreak", scratch) if r["model"] == "RDLS"]
    assert rdls and 1e-4 < rdls[0]["maxErr"] < 1.0


@pytest.mark.parametrize("kinds", ["none", "mixed"])
def test_rans3pf_open_faces_on_a_porous_deck(kinds, scratch):
    """C0 round 23: the 2D RANS3PF kernel's open-face (inflow) advective term had the porosity twice in the Jacobian (the residual passes
    rho*porosity*phi_s_effect as the flux scale, the Jacobian passed porosity_ext times that): on the bed_sediment deck (vos > 0 near the
    bed) J was 2.3e-3 (open faces; 2.6e-3 mixed) off the finite differences, the error a boundary mass matrix times rho*|u_star.n|
    on the u-u and v-v blocks. After the fix: 3.6e-7 (the p-u block's finite-difference noise; the largest absolute error over the
    whole matrix 5e-13). rising_bubble (porosity 1) was exact before."""
    recs = check("bed_sediment", scratch, kinds)
    rans3pf = [r for r in recs if r["model"] == "RANS3PF"]
    assert rans3pf and "maxErr" in rans3pf[0], recs
    r = rans3pf[0]
    assert sum(r["faces"]["isOpenBoundary"].values()) > 0
    assert r["maxErr"] < 1.0e-6, r
    assert r["maxErrAll"] < 1.0e-8, r
    assert_models(recs)


@pytest.mark.parametrize("deck", ["adr_sgs", "elastoplastic", "elastoplastic-mcdp"])
def test_adr_and_elastoplastic_have_the_jacobian_of_their_residual(deck, scratch):
    """C0 round 24: the kernels that had no deck. ADR (variable diffusion, subgrid error: 3.3e-11), ElastoPlastic (von Mises past yield with
    load stepping 4.7e-6 of its block, 3.2e-11 of the whole matrix; Mohr-Coulomb / Drucker-Prager with dilation 5.9e-8). Tresca is pinned
    apart, in ``test_tresca_block_error_is_the_vertex_of_its_yield_function``."""
    recs = check(deck, scratch)
    assert recs and "maxErr" in recs[0], recs
    assert recs[0]["maxErrAll"] < 1.0e-8, recs[0]
    assert_models(recs)


def test_use_exact_set_after_the_model_was_built_is_refused(scratch):
    """C0 round 24: RANS2P's cut-cell sparsity pattern is built with the model, so ``useExact`` set afterwards would give a Jacobian 8.5e-2
    off (whole matrix; 3e+2 of its worst block) with nothing said: the model refuses at the first Jacobian (the residual alone may change the flag: test_rans2p_cut_cells.py does)."""
    exact = check("cylinder_cutcell", scratch)
    assert exact[0]["maxErrAll"] < 1.0e-10, exact[0]
    late = run_deck("cylinder_cutcell_late", os.path.join(scratch, "late"))
    assert "error" in late[0] and "useExact is True and was False when the model was built" in late[0]["error"], late


def test_vof_cut_cells_have_the_jacobian_of_their_residual_and_a_late_flag_is_refused(scratch):
    """C0 round 27: the VOF cut-cell oracle deck (round 25 had the unit test only). damBreakLevelSet (RANS2P, VOF, NCLS, RDLS, MCorr)
    with a ball of RANS2P (centre (1.1, 0.55), radius 0.25: it cuts the interface at the corner (1.2, 0.6) of the water column),
    RANS2P ``useExact`` and VOF ``useExact_s`` from construction on: VOF's Jacobian is the derivative of its residual (1.3e-10, measured on
    ceds-model), RANS2P's 3.4e-8 (the finite-difference floor of its pressure block). ``useExact_s`` set after the models
    were built is refused at the first Jacobian; with the refusal off (``vof_cutcell_late_noguard``) the Jacobian is 1.6e-1 off its
    residual (ADR's late flag costs 8e-12 / 8e-11 on its decks: for VOF the guard prevents a measured error, 6 orders of magnitude)."""
    recs = check("vof_cutcell", scratch)
    vof = [r for r in recs if r["model"] == "VOF"]
    assert vof and vof[0]["maxErr"] < 1.0e-8, vof
    assert_models(recs)
    late = run_deck("vof_cutcell_late", os.path.join(scratch, "vof_late"))
    assert "error" in late[0] and "useExact_s is True and was False when the model was built" in late[0]["error"], late
    noguard = [r for r in run_deck("vof_cutcell_late_noguard", os.path.join(scratch, "vof_noguard")) if r["model"] == "VOF"]
    assert noguard and noguard[0]["maxErr"] > 1.0e-2, noguard


def test_tresca_block_error_is_the_vertex_of_its_yield_function(scratch):
    """C0 round 25: the Tresca block that is 4.3e-1 off a finite difference (round 24) is not a missing term in the tangent.

    The deck's stress is the confined-compression state, sigma_x = sigma_y, the vertex of the Tresca hexagon seen in the Lode angle: the
    second derivative of the plastic potential, dr/dsigma, has entries ~ 1/(sigma_x - sigma_y) there (the kernel smooths the vertex
    by 1e-8 inside ``targ``). A probe of ``tresca.h`` alone (``tresca(phi, psi, c, sigma, f, df, g, r, dr)`` against central differences
    of ``df``, ``r`` and ``g``, 3 steps h = 1e-4, 1e-5, 1e-6): ``df`` and ``r = dg/dsigma`` agree with the differences to 1e-9
    wherever the differences are not themselves across the vertex; ``dr`` at sigma_x - sigma_y = 1e-1 has error 2.0e-5, 2.0e-7, 2.0e-9
    (= h^2 times the curvature, the order of a differentiated function), at 1e-2 2.0e-2 .. 2.0e-6, and at 1e-4 and 0 the differences
    stay 1.5e+0 .. 1.6e+4 of entries 9e+3 .. 2e+4 (a difference across a conical point). So the tangent is the derivative where
    it exists and the oracle's central difference cannot follow it at this state: the whole matrix agrees (5.9e-8, the block is small:
    its entries are 1/delta-large only where the stress is at the vertex), the one block that touches the vertex is 4.3e-1 on the Mac and
    1.7e-6 on x86_64 Linux: most likely which side of the vertex the platform's rounding puts the stress on (not isolated)."""
    recs = check("elastoplastic-tresca", scratch)
    assert recs and "maxErr" in recs[0], recs
    # the block's own error is a rounding-level accident of where the deck's stress falls against the vertex: 4.3e-1 on the Mac (arm64,
    # round 24 and 25), 1.7e-6 on ceds-model (x86_64 Linux, the same deck, round 25). Only the whole matrix is platform independent.
    assert recs[0]["maxErrAll"] < 1.0e-6, recs[0]
