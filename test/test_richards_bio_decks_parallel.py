"""C0 round 28: the bio2d decks set up their mesh on 2 and 3 ranks. Before, the n files (element, 0 layers) disagreed with the domain
MeshOptions (node, 1) and every rank wrote the poly; and with a rank-0-only write and no `domain.polyfile` on the other ranks, rank 1
died in generateMesh while rank 0 waited in partitionNodes (the 3-rank hang). Only the model setup is built, no time stepping."""
import pytest

from kinds_harness import runner_fixture

run = runner_fixture("richards_bio_mesh_setup_mpi.py")


@pytest.mark.parametrize("deck", ["bio2d_FCT", "WRR_draft:2d_bioswale", "WRR_draft:seepage:input:2d"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_mesh_setup_completes_with_the_serial_node_count(run, deck, ranks):
    s = run(1, DECK=deck)
    r = run(ranks, DECK=deck)
    assert r["nodes"] == s["nodes"] and r["ranks"] == ranks
