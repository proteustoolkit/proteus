"""Per-face strong | weak | none boundary kinds (C12) in VOF and NCLS, on a transported smooth profile.

`transport_kinds_mms_mpi.py` advects u0(x - t, y - t) (constant velocity (1, 1), BDF2, dt = h/2, P1) on the unit square: the
left and the bottom wall are inflow, with exact data; the right and the top are outflow, declared open ('none') or not
declared. The kinds change how the inflow data is imposed, not what it is, so every kind gives the answer of the scheme:

* the declared problem converges at the all-weak (legacy) rates and is as accurate as it;
* a strong face gets no weak term from the flux class (no face point is both), its dofs hold the data to round-off (the
  rows are replaced, they stay unknowns), and the kernel sees the weak and the strong faces (``kernelIsDOFBoundary``);
* a bare function in a declared setter is weak, bit for bit the undeclared run; nothing changes without a declaration;
* serial = 2 and 3 ranks (node and element partitions).

The kernels have no force-strong flag: they read ``isDOFBoundary_u`` per face point. (The coefficients' ``forceStrongConditions``
has been ignored in these models, so there is no legacy all-strong run to compare with.)
"""
import math

import pytest

from kinds_harness import runner_fixture

SCRIPT = "transport_kinds_mms_mpi.py"
run = runner_fixture(SCRIPT)
BARE = "left=bare,bottom=bare"
BAREOPEN = BARE + ",right=none,top=none"
MIXED = "left=strong,bottom=weak,right=none,top=none"
SWAPPED = "left=weak,bottom=strong,right=none,top=none"
STRONG = "left=strong,bottom=strong,right=none,top=none"
MODELS = ["vof", "ncls"]


def _rate(a, b):
    return math.log(a / b) / math.log(2.0)


@pytest.mark.parametrize("model", MODELS)
def test_mixed_rates_match_all_weak(run, model):
    e = {nn: run(MODEL=model, NN=nn, KINDS=MIXED)["rms"] for nn in (11, 21, 41)}
    w = {nn: run(MODEL=model, NN=nn, DECLARE=0, KINDS=BARE)["rms"] for nn in (11, 21, 41)}
    assert _rate(e[21], e[41]) > 1.7 and _rate(e[11], e[21]) > 1.3
    for nn in e:
        assert e[nn] <= w[nn] * 1.01
    assert abs(_rate(e[21], e[41]) - _rate(w[21], w[41])) < 0.1


@pytest.mark.parametrize("model", MODELS)
def test_strong_faces_hold_data_and_are_not_also_weak(run, model):
    r = run(MODEL=model, NN=21, KINDS=MIXED)
    assert r["bothPts"] == 0 and r["strongPts"] > 0 and r["weakPts"] > 0 and r["openPts"] > 0
    assert r["forcedDofs"] == 21 and r["heldErr"] == 0.0
    assert r["kernelPts"] == r["weakPts"] + r["strongPts"]   # the kernel sees weak + strong; open faces neither
    s = run(MODEL=model, NN=21, KINDS=STRONG)
    assert s["weakPts"] == 0 and s["forcedDofs"] == 41 and s["heldErr"] == 0.0


@pytest.mark.parametrize("model", MODELS)
def test_bare_function_in_declared_setter_is_the_undeclared_run(run, model):
    a = run(MODEL=model, NN=21, DECLARE=0, KINDS=BARE)
    b = run(MODEL=model, NN=21, DECLARE=1, KINDS=BAREOPEN)
    assert a["rms"] == b["rms"] and a["linf"] == b["linf"] and b["forcedDofs"] == 0


@pytest.mark.parametrize("model", MODELS)
def test_wall_swap_is_symmetric(run, model):
    a = run(MODEL=model, NN=21, KINDS=MIXED)
    b = run(MODEL=model, NN=21, KINDS=SWAPPED)
    assert abs(a["rms"] - b["rms"]) <= 1e-12 * a["rms"]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("part", ["node", "element"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_equal_serial(run, model, part, ranks):
    s = run(1, MODEL=model, NN=21, KINDS=MIXED, PART_TYPE=part)
    r = run(ranks, MODEL=model, NN=21, KINDS=MIXED, PART_TYPE=part)
    assert abs(s["rms"] - r["rms"]) <= 1e-12 * s["rms"]
    assert abs(s["linf"] - r["linf"]) <= 1e-12 * s["linf"]
    assert r["heldErr"] == 0.0
