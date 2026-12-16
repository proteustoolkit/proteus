"""C0 round 28: the edge-based schemes (entropy viscosity, implicit FCT) are partition independent: serial = 2 = 3 ranks, node and
element partitions, no seepage face.

The bio2d FCT deck (richards/bio2d_FCT) differs between serial and 2 ranks as shipped (max |du| 6e-2 at 2 ranks, 1.5e-2 at 3, node
partition, and 4e-2 / 7e-2 with STABILIZATION_TYPE=0 and no FCT at all). That is the deck's linear solve, not a kernel term: a
partition-dependent block ILU/ASM preconditioner at linTolFac 1e-3 changes the Newton iteration counts, and its heuristic step
controller reacts to them. With a direct solve (LU, superlu_dist) the same deck agrees to 1.5e-12 at 2 and 3 ranks, node and element
partitions. The Gardner MMS driver solves directly, so it pins the kernel: any term that depends on the partition shows here.
"""
import pytest

from kinds_harness import runner_fixture

run = runner_fixture("richards_kinds_mms_mpi.py")
CASE = dict(NN=21, NSTEPS=3, KINDS="bottom=strong,top=weak,left=none,right=none")


def test_the_edge_based_branches_execute(run):
    base = run(1, STAB=0, FCT=0, PART_TYPE="node", **CASE)["norm2"]
    ev = run(1, STAB=2, FCT=0, PART_TYPE="node", **CASE)["norm2"]
    fct = run(1, STAB=2, FCT=1, PART_TYPE="node", **CASE)["norm2"]
    assert len({round(base, 6), round(ev, 6), round(fct, 6)}) == 3      # measured 85.1 (ev), 85.8 (fct): three different schemes


@pytest.mark.parametrize("part", ["node", "element"])
@pytest.mark.parametrize("fct", [0, 1])
@pytest.mark.parametrize("ranks", [2, 3])
def test_edge_based_ranks_equal_serial(run, part, fct, ranks):
    s = run(1, STAB=2, FCT=fct, PART_TYPE=part, **CASE)
    r = run(ranks, STAB=2, FCT=fct, PART_TYPE=part, **CASE)
    for key in ("rms", "linf", "norm2"):
        assert abs(s[key] - r[key]) <= 1e-10 * abs(s[key])
    assert s["jacobianEvals"] == r["jacobianEvals"]                     # measured 4 (fct 0), 10 (fct 1)
