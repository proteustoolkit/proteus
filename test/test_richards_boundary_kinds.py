"""Per-face strong | weak | none boundary kinds (C12) in Richards, on a steady Gardner solution (an exact nonlinear one).

`richards_kinds_mms_mpi.py`: K = Ks exp(alpha psi) makes hbar = exp(alpha psi) = C + D exp(-alpha s) (s the coordinate against gravity)
an exact steady solution, with K varying 6x over the unit square. The data is exact on every Dirichlet wall, so every kind has to
give the answer of the scheme:

* the declared problem converges at the all-weak (legacy) rate and is as accurate as it;
* a strong face gets no weak term from the flux class (no face point is both), its dofs hold the data to round-off, and the
  kernel (the residual, the Jacobian, and the two diagnostics that read ``isDOFBoundary``: the FCT bound report and the boundary mass
  balance) sees the weak and the strong faces: ``kernelIsDOFBoundary``;
* a bare function in a declared setter is weak, bit for bit the undeclared run; nothing changes without a declaration;
* all strong, declared == the legacy coefficients' ``forceStrongConditions`` bit for bit;
* serial = 2 and 3 ranks (node and element partitions).
"""
import math

import pytest

from kinds_harness import runner_fixture

SCRIPT = "richards_kinds_mms_mpi.py"
run = runner_fixture(SCRIPT)
BARE = "bottom=bare,top=bare"
BAREOPEN = BARE + ",left=none,right=none"
MIXED = "bottom=strong,top=weak,left=none,right=none"
SWAPPED = "bottom=weak,top=strong,left=none,right=none"
STRONG = "bottom=strong,top=strong,left=none,right=none"
TILT = dict(ANGLE=20)
TILT_MIXED = "left=strong,bottom=weak,right=weak,top=strong"
TILT_BARE = "left=bare,bottom=bare,right=bare,top=bare"


def _rate(a, b):
    return math.log(a / b) / math.log(2.0)


def test_mixed_rates_match_all_weak(run):
    e = {nn: run(NN=nn, KINDS=MIXED)["rms"] for nn in (11, 21, 41)}
    w = {nn: run(NN=nn, DECLARE=0, KINDS=BARE)["rms"] for nn in (11, 21, 41)}
    assert _rate(e[21], e[41]) > 1.8 and _rate(e[11], e[21]) > 1.6
    for nn in e:
        assert e[nn] <= w[nn] * 1.2
    assert abs(_rate(e[21], e[41]) - _rate(w[21], w[41])) < 0.2


def test_tilted_gravity_mixed_on_all_four_walls_converges(run):
    e = {nn: run(NN=nn, KINDS=TILT_MIXED, **TILT)["rms"] for nn in (11, 21, 41)}
    w = {nn: run(NN=nn, DECLARE=0, KINDS=TILT_BARE, **TILT)["rms"] for nn in (11, 21, 41)}
    assert _rate(e[21], e[41]) > 1.8 and _rate(e[11], e[21]) > 1.6
    for nn in e:
        assert e[nn] <= w[nn] * 1.2


def test_strong_faces_hold_data_and_are_not_also_weak(run):
    r = run(NN=21, KINDS=MIXED)
    assert r["bothPts"] == 0 and r["strongPts"] > 0 and r["weakPts"] > 0 and r["openPts"] > 0
    assert r["forcedDofs"] == 21 and r["heldErr"] == 0.0
    assert r["kernelPts"] == r["weakPts"] + r["strongPts"]   # the kernel sees weak + strong; open faces neither
    s = run(NN=21, KINDS=STRONG)
    assert s["weakPts"] == 0 and s["forcedDofs"] == 42 and s["heldErr"] == 0.0


def test_boundary_mass_balance_diagnostic_counts_weak_and_strong_faces(run):
    r = run(NN=21, KINDS=MIXED, DIAG=1)
    assert r["diagPts"] == r["weakPts"] + r["strongPts"] == 120      # the diagnostic reads the kernel's array, not the flux's
    assert run(NN=21, DECLARE=0, KINDS=BARE, DIAG=1)["diagPts"] == 120


def test_bare_function_in_declared_setter_is_the_undeclared_run(run):
    a = run(NN=21, DECLARE=0, KINDS=BARE)
    b = run(NN=21, DECLARE=1, KINDS=BAREOPEN)
    assert a["rms"] == b["rms"] and a["linf"] == b["linf"] and b["forcedDofs"] == 0


def test_all_strong_declared_is_the_legacy_force_strong_run(run):
    a = run(NN=21, DECLARE=0, ALL="strong", KINDS=BARE)
    b = run(NN=21, DECLARE=1, KINDS=STRONG)
    assert a["forceStrongConditions"] and a["forcedDofs"] == b["forcedDofs"] == 42
    assert a["rms"] == b["rms"] and a["linf"] == b["linf"]


def test_wall_swap_converges_too(run):
    e = {nn: run(NN=nn, KINDS=SWAPPED)["rms"] for nn in (11, 21, 41)}
    assert _rate(e[21], e[41]) > 1.8 and _rate(e[11], e[21]) > 1.6


@pytest.mark.parametrize("part", ["node", "element"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_equal_serial(run, part, ranks):
    s = run(1, NN=21, KINDS=MIXED, PART_TYPE=part)
    r = run(ranks, NN=21, KINDS=MIXED, PART_TYPE=part)
    assert abs(s["rms"] - r["rms"]) <= 1e-10 * s["rms"]
    assert abs(s["linf"] - r["linf"]) <= 1e-10 * s["linf"]
    assert r["heldErr"] == 0.0


# A seepage face next to a declared strong face (C0 round 22). The kernel decides a seepage face at every residual evaluation and records
# it by writing isDOFBoundary in place; with a strong face the array it gets is a cached union (BoundaryKinds.kernelIsDOFBoundary), so the
# flip stayed in the cache and the Jacobian, which starts from the flux class's array again, saw the seepage faces closed while the
# residual had them holding psi = 0. NOHANDBACK=1 is the behaviour before the fix. Gravity toward -x (ANGLE=90) puts the outflow on the
# left wall; the exact solution does not hold on a seepage face, so only the Jacobian, the Newton iterations and the ranks are compared.
SEEP = dict(ANGLE=90, SEEPAGE="left", NN=11, NSTEPS=2)
SEEP_STRONG = "bottom=strong,top=weak"
SEEP_WEAK = "top=weak"


def test_seepage_flip_reaches_the_flux_class_next_to_a_strong_face(run):
    fixed = run(1, KINDS=SEEP_STRONG, **SEEP)
    assert fixed["strongPts"] > 0 and fixed["seepageOnPts"] > 0
    before = run(1, KINDS=SEEP_STRONG, NOHANDBACK=1, **SEEP)
    assert before["seepageOnPts"] == 0


def test_seepage_next_to_a_strong_face_has_the_exact_jacobian_and_newton_converges(run):
    fixed = run(1, KINDS=SEEP_STRONG, ORACLE=1, **SEEP)
    assert fixed["oracle"]["maxErr"] < 1e-8
    assert fixed["jacobianEvals"] <= 10
    before = run(1, KINDS=SEEP_STRONG, ORACLE=1, NOHANDBACK=1, **SEEP)
    assert before["oracle"]["maxErr"] > 1e-2           # measured 0.123
    assert before["jacobianEvals"] > 10 * fixed["jacobianEvals"] or before["linf"] > 1e3 * fixed["linf"]


def test_seepage_without_a_strong_face_is_unchanged_by_the_hand_back(run):
    a = run(1, KINDS=SEEP_WEAK, ORACLE=1, **SEEP)
    b = run(1, KINDS=SEEP_WEAK, ORACLE=1, NOHANDBACK=1, **SEEP)      # the kernel wrote the flux class's own array already
    assert a["rms"] == b["rms"] and a["jacobianEvals"] == b["jacobianEvals"]
    assert a["oracle"]["maxErr"] < 1e-8


@pytest.mark.parametrize("part", ["node", "element"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_seepage_next_to_a_strong_face_ranks_equal_serial(run, part, ranks):
    s = run(1, KINDS=SEEP_STRONG, PART_TYPE=part, **SEEP)
    r = run(ranks, KINDS=SEEP_STRONG, PART_TYPE=part, **SEEP)
    assert abs(s["rms"] - r["rms"]) <= 1e-10 * s["rms"]
    assert abs(s["norm2"] - r["norm2"]) <= 1e-10 * s["norm2"]
    assert s["jacobianEvals"] == r["jacobianEvals"] and r["seepageOnPts"] > 0
