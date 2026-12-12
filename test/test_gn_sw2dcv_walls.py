"""GN_SW2DCV reads the deck's ``boundaryConditions['walls']`` (C0 round 26).

``SW2DCV`` took the channel walls a deck declares as ``boundaryConditions['walls']`` (a function of [x, y]); ``GN_SW2DCV`` did not
read them, so the same deck ran the GN model with open side boundaries: ``wall_dof`` was 0 on every wall node and the bore of
``sw2dcv_weak_inflow_mpi.py`` (the handoff's "GN under a strong face at he <= 0.25") blew up at t ~ 0.07-0.185 (dt -> 1e-8, speeds
of 3e7 at a node next to a wall) with the strong face, the weak face and any bore height alike; the no-flow case was never affected.

* the wall nodes of the deck are the wall nodes of the model, in GN as in SW;
* the GN bore at he = 0.25 runs to the end (it asserted dt > 1e-8 at t = 0.185 before) and stays bounded.
"""
import numpy
import pytest

from kinds_harness import runner_fixture

SCRIPT = "sw2dcv_weak_inflow_mpi.py"
run = runner_fixture(SCRIPT)


def test_the_decks_walls_are_the_walls_of_the_gn_model(run):
    sw = run(MODEL="sw", KIND="strong", HE=0.5, TF=0.2)
    gn = run(MODEL="gn", KIND="strong", HE=0.5, TF=0.2)
    assert sw["nWall"] > 0
    assert gn["nWall"] == sw["nWall"]


def test_the_gn_bore_runs_at_he_025_under_a_strong_face(run):
    gn = run(MODEL="gn", KIND="strong", HE=0.25, TF=0.5)
    assert gn["nStrong"] > 0 and gn["nWall"] > 0
    assert numpy.isfinite(gn["errH"]) and gn["errH"] < 0.1
    assert 0.9 < gn["hmin"] and gn["hmax"] < 1.6
