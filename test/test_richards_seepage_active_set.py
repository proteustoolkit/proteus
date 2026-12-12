"""Richards seepage face: the open/closed set decided once per step (C0 round 26), `Coefficients(seepage_active_set=...)`.

The edge-based schemes (STABILIZATION_TYPE > 0) apply a weakly imposed boundary row as an IIPG block inside the clipped, upwinded
transport matrix plus a penalty term, so the row is not a pointwise function of psi: deciding open/closed at every Newton iterate
(``newton``, the behaviour before round 26) makes it jump where the face switches, and Newton 2-cycles there. ``lagged`` decides from
the last accepted state (`Richards.updateSeepageFace`), the same at every iterate, FCT phase and retry of a step, so the residual is
smooth in psi within the step and the Jacobian is exact on both sides of the switch. ``auto`` (default) is lagged for the
edge-based schemes and newton for STABILIZATION_TYPE 0, whose full consistent flux max(0, v.n + penalty psi) is continuous.

Deck: richards_kinds_mms_mpi.py (STAB, FCT, SEEPAGE_SET, STRADDLE). Gravity toward -x puts the outflow on the left wall.
"""
import pytest

from kinds_harness import runner_fixture

run = runner_fixture("richards_kinds_mms_mpi.py")
SEEP = dict(ANGLE=90, SEEPAGE="left", NN=11)
WEAK = "top=weak"
STRONG_WEAK = "bottom=strong,top=weak"


@pytest.mark.parametrize("stab", [0, 2])
def test_jacobian_is_exact_on_both_sides_of_the_switch_when_lagged(run, stab):
    r = run(1, STAB=stab, STRADDLE=1, NSTEPS=2, KINDS=WEAK, **SEEP)["straddle"]
    assert r["lagged_open"]["flag"] == 1 and r["lagged_closed"]["flag"] == 0       # the same state, the point open and closed
    assert r["lagged_open"]["maxErr"] < 1e-8 and r["lagged_closed"]["maxErr"] < 1e-8
    assert r["newton"]["maxErr"] > 1e-3                                           # measured 0.073 (stab 0), 1.0 (stab 2)


@pytest.mark.parametrize("fct", [0, 1])
def test_edge_based_newton_converges_lagged_and_cycles_when_not(run, fct):
    lagged = run(1, STAB=2, FCT=fct, SEEPAGE_SET="lagged", NSTEPS=6, KINDS=STRONG_WEAK, **SEEP)
    assert lagged["jacobianEvals"] <= 40 and lagged["seepageOnPts"] > 0               # measured 17 (fct 0), 30 (fct 1)
    newton = run(1, STAB=2, FCT=fct, SEEPAGE_SET="newton", NSTEPS=6, KINDS=STRONG_WEAK, **SEEP)
    assert newton["jacobianEvals"] > 5 * lagged["jacobianEvals"]                   # step cuts and maxits: measured > 300


def test_auto_is_lagged_for_edge_based_and_newton_for_galerkin(run):
    kw = dict(NSTEPS=3, KINDS=STRONG_WEAK, **SEEP)
    for stab, same, other in ((0, "newton", "lagged"), (2, "lagged", "newton")):
        a = run(1, STAB=stab, **kw)
        s = run(1, STAB=stab, SEEPAGE_SET=same, **kw)
        assert a["rms"] == s["rms"] and a["norm2"] == s["norm2"] and a["jacobianEvals"] == s["jacobianEvals"]
        assert a["rms"] != run(1, STAB=stab, SEEPAGE_SET=other, **kw)["rms"]


@pytest.mark.parametrize("fct", [0, 1])
@pytest.mark.parametrize("ranks", [2, 3])
def test_lagged_ranks_equal_serial(run, fct, ranks):
    kw = dict(STAB=2, FCT=fct, SEEPAGE_SET="lagged", NSTEPS=6, KINDS=STRONG_WEAK, PART_TYPE="node", **SEEP)
    s, r = run(1, **kw), run(ranks, **kw)
    assert abs(s["rms"] - r["rms"]) <= 1e-12 * s["rms"] and abs(s["norm2"] - r["norm2"]) <= 1e-12 * s["norm2"]
    assert s["jacobianEvals"] == r["jacobianEvals"] and r["seepageOnPts"] == s["seepageOnPts"] > 0
