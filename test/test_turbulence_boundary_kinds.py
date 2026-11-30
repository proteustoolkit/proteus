"""Per-face strong | weak | none boundary kinds (C12) in Dissipation and Kappa, on the stand-in flow of the partition drivers
(`turbulence_kinds_mpi.py`: constant velocity (1, 1), advection + eddy diffusion + the closure's sources for a Gaussian on the unit
square, datum 0.05 on the walls that carry a condition, P1, 4 backward Euler steps).

There is no analytical solution of the closure on a stand-in flow, so this is a measured before/after:

* nothing changes without a declaration: a bare function in a declared setter (and an all-weak declared setter) == the undeclared
  run bit for bit, and the undeclared run == the run on cekees/main a1358c29 bit for bit (values in the commit messages);
* a strong face moves the answer by what its kind changes and no more: the integral of u of the mixed run lies between the all-weak
  and the all-strong runs, which differ by 1.5% (dissipation) / 0.5% (kappa) (the datum is the same);
* a strong face gets no weak term (no face point is both), its dofs hold the datum to 0.0, the kernel's isDOFBoundary is the weak +
  strong faces; a declared 'none' face has neither;
* serial = 2 and 3 ranks (node and element partitions), to 1e-12.

The kernels have no force-strong flag: they read isDOFBoundary_u per face point.
"""
import pytest

from kinds_harness import runner_fixture

SCRIPT = "turbulence_kinds_mpi.py"
run = runner_fixture(SCRIPT)
BARE = "left=bare,bottom=bare"
BAREOPEN = BARE + ",right=none,top=none"
WEAK = "left=weak,bottom=weak,right=none,top=none"
MIXED = "left=strong,bottom=weak,right=none,top=none"
STRONG = "left=strong,bottom=strong,right=none,top=none"
MODELS = ["dissipation", "kappa"]


@pytest.mark.parametrize("model", MODELS)
def test_declared_bare_and_all_weak_are_the_undeclared_run(run, model):
    a = run(MODEL=model, DECLARE=0, KINDS=BARE)
    for kinds in (BAREOPEN, WEAK):
        b = run(MODEL=model, DECLARE=1, KINDS=kinds)
        assert a["sum"] == b["sum"] and a["sum2"] == b["sum2"] and b["forcedDofs"] == 0 and b["strongPts"] == 0


@pytest.mark.parametrize("model", MODELS)
def test_mixed_lies_between_all_weak_and_all_strong(run, model):
    w, m, s = (run(MODEL=model, KINDS=k)["sum"] for k in (WEAK, MIXED, STRONG))
    assert min(w, s) < m < max(w, s) and abs(w - s) > 1e-3 * abs(w)


@pytest.mark.parametrize("model", MODELS)
def test_strong_faces_hold_the_datum_and_are_not_also_weak(run, model):
    r = run(MODEL=model, KINDS=MIXED)
    assert r["bothPts"] == 0 and r["strongPts"] > 0 and r["weakPts"] > 0 and r["openPts"] > 0
    assert r["forcedDofs"] == 21 and r["heldErr"] == 0.0
    assert r["kernelPts"] == r["weakPts"] + r["strongPts"]
    s = run(MODEL=model, KINDS=STRONG)
    assert s["weakPts"] == 0 and s["forcedDofs"] == 41 and s["heldErr"] == 0.0


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("part", ["node", "element"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_equal_serial(run, model, part, ranks):
    s = run(1, MODEL=model, KINDS=MIXED, PART_TYPE=part)
    r = run(ranks, MODEL=model, KINDS=MIXED, PART_TYPE=part)
    assert abs(s["sum"] - r["sum"]) <= 1e-12 * abs(s["sum"])
    assert abs(s["sum2"] - r["sum2"]) <= 1e-12 * abs(s["sum2"])
    assert r["heldErr"] == 0.0
