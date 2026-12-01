"""Per-face strong | weak | none boundary kinds (C12) in RANS3PF, on the manufactured Navier-Stokes case of test/ProjScheme_with_EV
(`rans3pf_kinds_mpi.py`: velocity P2, projection scheme with the pressure increment, pressure and initial pressure models, u.n = 0
walls, u = (sin(pi x) cos(pi y) sin t, -cos(pi x) sin(pi y) sin t), T = 0.3, dt scaled with 1/REF**2).

The data of every wall is the exact solution, so the kinds change how it is imposed, not what it is:

* mixed (velocity strong left and top, weak bottom and right) converges at the P2 rate (> 3 in h from REF 2 to REF 4, both
  components) and its error is that of the deck's all-weak run to 1e-3 relative; so is the all-strong run;
* a strong face gets no weak term (no face point is both), its dofs hold the data to round-off (the rows are replaced), the kernel's
  isDOFBoundary is the weak + strong faces (both components, 2D copies of the flags included);
* nothing changes without a declaration: the deck's undeclared run == a declared bare/all-weak run, bit for bit;
* 2 and 3 ranks: the same answer as the deck's undeclared run on the same ranks to 1e-3 relative (the deck itself is not partition
  independent at this size: its error against the exact solution moves 10-30% between 1, 2 and 3 ranks, with or without a direct
  solve, before this change; 1e-5 of the velocity amplitude).
"""
import pytest

from kinds_harness import runner_fixture

SCRIPT = "rans3pf_kinds_mpi.py"
run = runner_fixture(SCRIPT)
MIXED = "left=strong,bottom=weak,right=weak,top=strong"
WEAK = "left=weak,bottom=weak,right=weak,top=weak"
STRONG = "left=strong,bottom=strong,right=strong,top=strong"
BARE = "left=bare,bottom=bare,right=bare,top=bare"
REFS = {2: dict(REF=2, DT=0.05, NSTEPS=6), 4: dict(REF=4, DT=0.0125, NSTEPS=24)}


def _close(a, b, rtol):
    return abs(a - b) <= rtol * abs(b)


def test_declared_bare_and_all_weak_are_the_undeclared_run(run):
    d = run(DECK_SETTER=1, **REFS[2])
    for kinds in (BARE, WEAK):
        b = run(KINDS=kinds, **REFS[2])
        assert b["errU"] == d["errU"] and b["errV"] == d["errV"] and b["forcedDofs"] == 0 and b["strongPts"] == 0


def test_mixed_converges_at_the_p2_rate_of_the_all_weak_run(run):
    import math
    e = {r: run(KINDS=MIXED, **REFS[r]) for r in REFS}
    d = {r: run(DECK_SETTER=1, **REFS[r]) for r in REFS}
    hr = 15.0 / 7.0       # the mesh size ratio of REF 2 and REF 4: h = 1/(4 REF - 1)/4
    for k in ("errU", "errV"):
        assert math.log(e[2][k] / e[4][k]) / math.log(hr) > 3.0
        for r in REFS:
            assert _close(e[r][k], d[r][k], 1e-3)
    s = run(KINDS=STRONG, **REFS[4])
    assert _close(s["errU"], d[4]["errU"], 1e-3) and _close(s["errV"], d[4]["errV"], 1e-3)


def test_strong_faces_hold_the_data_and_are_not_also_weak(run):
    r = run(KINDS=MIXED, **REFS[2])
    assert r["bothPts"] == 0 and r["strongPts"] > 0 and r["weakPts"] > 0 and r["openPts"] == 0
    assert r["kernelPts"] == r["weakPts"] + r["strongPts"] and r["kernelPtsV"] == r["weakPtsV"] + r["strongPtsV"]
    assert r["forcedDofs"] > 0 and r["heldErr"] == 0.0
    s = run(KINDS=STRONG, **REFS[2])
    assert s["weakPts"] == 0 and s["heldErr"] == 0.0 and s["forcedDofs"] > r["forcedDofs"]


@pytest.mark.parametrize("part", ["node", "element"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_give_the_deck_answer_on_the_same_ranks(run, part, ranks):
    m = run(ranks, KINDS=MIXED, PART_TYPE=part, **REFS[2])
    d = run(ranks, DECK_SETTER=1, PART_TYPE=part, **REFS[2])
    assert _close(m["errU"], d["errU"], 1e-3) and _close(m["errV"], d["errV"], 1e-3)
    assert m["heldErr"] == 0.0 and m["bothPts"] == 0
