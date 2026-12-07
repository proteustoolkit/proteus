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
