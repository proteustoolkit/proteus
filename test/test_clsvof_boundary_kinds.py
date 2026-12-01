"""Per-face strong | weak | none boundary kinds (C12) in CLSVOF, on the deck of test/CLSVOF/pure_level_set (Zalesak disk, solid rotation,
P1 Bernstein, a few steps; `clsvof_kinds_mpi.py`).

The deck's own Dirichlet datum is u = 0 on every wall. The driver gives each wall the kind named in KINDS, with u = 0 (the deck's
datum) or the deck's exact solution (the level set the disk carries; far from the walls over these steps):

* the kinds are read per face: a strong face gets no weak term (no face point is both), its dofs hold the datum to round-off (the
  rows are replaced), the kernel's isDOFBoundary is the weak + strong faces; a declared 'none' face has neither;
* nothing changes without a declaration: a bare function in a declared setter == the undeclared run, bit for bit;
* every wall strong with the exact level set stays within 4% of the deck's weak u = 0 run in the integral of u, and the faces named
  strong move it measurably (left only vs left + bottom);
* serial = 2 and 3 ranks (node partition; element partition with one layer of overlap), with an exact (LU) solve. (The bit-for-bit comparisons use the deck's own solver options: an LU through MUMPS differs from run to run in the last bit.)

CLSVOF's weak faces with the exact level set as the datum diverge (|u| ~ 1e13 after 3 steps) in the undeclared run as well, on
cekees/main: found, not fixed (a weak datum that is the level set itself); the weak runs here use the deck's u = 0.
"""
import pytest

from kinds_harness import runner_fixture

SCRIPT = "clsvof_kinds_mpi.py"
run = runner_fixture(SCRIPT)
ALLBARE = "left=bare,bottom=bare,right=bare,top=bare"
LB = "left=strong,bottom=strong,right=none,top=none"
LEFT = "left=strong,bottom=none,right=none,top=none"
ALLSTRONG = "left=strong,bottom=strong,right=strong,top=strong"


def test_bare_function_in_declared_setter_is_the_undeclared_run(run):
    a = run(DECLARE=0, KINDS=ALLBARE, DATUM="zero", NSTEPS=5, EXACTSOLVE=0)
    b = run(DECLARE=1, KINDS=ALLBARE, DATUM="zero", NSTEPS=5, EXACTSOLVE=0)
    d = run(DECK_SETTER=1, NSTEPS=5, EXACTSOLVE=0)
    assert a["sum"] == b["sum"] == d["sum"] and a["sum2"] == b["sum2"] == d["sum2"]
    assert b["forcedDofs"] == 0 and b["strongPts"] == 0


def test_strong_faces_hold_the_datum_and_are_not_also_weak(run):
    r = run(KINDS=LB, NSTEPS=5)
    assert r["bothPts"] == 0 and r["strongPts"] > 0 and r["openPts"] > 0 and r["weakPts"] == 0
    assert r["heldErr"] == 0.0 and r["forcedDofs"] == 41
    assert r["kernelPts"] == r["strongPts"]
    m = run(KINDS="left=strong,bottom=weak,right=none,top=weak", DATUM="zero", NSTEPS=5)
    assert m["bothPts"] == 0 and m["weakPts"] > 0 and m["strongPts"] > 0 and m["kernelPts"] == m["weakPts"] + m["strongPts"]
    assert m["heldErr"] == 0.0 and m["forcedDofs"] == 21


def test_the_kinds_are_read_per_face(run):
    deck = run(DECK_SETTER=1, NSTEPS=5)["sum"]
    s = run(KINDS=ALLSTRONG, NSTEPS=5)
    assert abs(s["sum"] - deck) < 0.04 * abs(deck) and s["forcedDofs"] == 80
    a, b = run(KINDS=LEFT, NSTEPS=5)["sum"], run(KINDS=LB, NSTEPS=5)["sum"]
    assert abs(a - b) > 0.05 * abs(b)


@pytest.mark.parametrize("part,layers", [("node", 0), ("element", 1)])
@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_equal_serial(run, part, layers, ranks):
    s = run(1, KINDS=LB, PART_TYPE=part, NLAYERS=layers, NSTEPS=5)
    r = run(ranks, KINDS=LB, PART_TYPE=part, NLAYERS=layers, NSTEPS=5)
    assert abs(s["sum"] - r["sum"]) <= 1e-10 * abs(s["sum"])
    assert abs(s["sum2"] - r["sum2"]) <= 1e-10 * abs(s["sum2"])
    assert r["heldErr"] == 0.0
