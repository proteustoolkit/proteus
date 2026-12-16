"""C0 round 28: the bio2d decks set up their mesh on 2 and 3 ranks. Before, the n files (element, 0 layers) disagreed with the domain
MeshOptions (node, 1) and every rank wrote the poly; and with a rank-0-only write and no `domain.polyfile` on the other ranks, rank 1
died in generateMesh while rank 0 waited in partitionNodes (the 3-rank hang). Only the model setup is built, no time stepping.
C0 round 32: the same for WRR_draft/3d_bioswale (20178 nodes at 1, 2, 3, 4 and 8 ranks; without the polyfile line 3 ranks hang, timeout 60 s)."""
import pytest

from kinds_harness import runner_fixture

run = runner_fixture("richards_bio_mesh_setup_mpi.py")


@pytest.mark.parametrize("deck", ["bio2d_FCT", "WRR_draft:2d_bioswale", "WRR_draft:seepage:input:2d", "WRR_draft:3d_bioswale"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_mesh_setup_completes_with_the_serial_node_count(run, deck, ranks):
    s = run(1, DECK=deck)
    r = run(ranks, DECK=deck)
    assert r["nodes"] == s["nodes"] and r["ranks"] == ranks


@pytest.mark.parametrize("ranks", [2, 3])
def test_seepage_deck_direct_solve_serial_equals_ranks(tmp_path_factory, ranks):
    """seepage/input/2d (Galerkin, face off, T = 1e-3). With the deck's ILU/ASM solve serial goes to inf (a NaN in the linear solve after
    a failed step) while 2 and 3 ranks finish; with a direct solve serial = 2 = 3 ranks (norm2 9720.65267, 489 Jacobian evaluations)."""
    from kinds_harness import run_driver
    kw = dict(DECK="WRR_draft:seepage:input:2d")
    s = run_driver(tmp_path_factory, "richards_bio_run_mpi.py", 1, **kw)
    r = run_driver(tmp_path_factory, "richards_bio_run_mpi.py", ranks, **kw)
    assert s["umax"] < 1e3 and s["norm2"] == pytest.approx(9720.652671837, rel=1e-9)
    assert r["norm2"] == pytest.approx(s["norm2"], rel=1e-10) and r["evals"] == s["evals"]
