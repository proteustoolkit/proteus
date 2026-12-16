"""GN_SW2DCV open (natural) boundary rows against the relaxation-equilibrium ghost state (C0 round 29).

The bore deck of ``sw2dcv_weak_inflow_mpi.py`` at he = 0.125 (still water ahead of the bore, open right end at x = 20): the relaxed
sources send a fast precursor (speed ~ 14 against sqrt(g h) = 3.1) ahead of the bore. It is bounded in a domain twice as long (hw within
+-0.12 at t = 2, nothing grows), but at the open end of the 20 m channel the natural row reflects it and a mode grows in the last metres
(hw to -1.05, h down to 0.857 ahead of the bore, e-fold ~12 ms, the same in physical time at CFL 0.25/0.1/0.05). Switching the heta source
or the hw source off removes it (the three relaxation sources were ablated one at a time: hbeta does nothing on a flat bed); the term is the
heta-hw relaxation oscillator reaching a boundary row whose flux does not damp it. ``open_equilibrium`` (default) adds the Rusanov flux
against the equilibrium ghost state (h, hu, hv, h^2, 0, 0) to every open row, as for a weak Dirichlet row.

* with it: the still water ahead of the bore stays at 1 within 1e-2 and errH drops; without it (OPEN_EQ=0) the mode is there;
* a state in relaxation equilibrium sees no change: he = 0.25 agrees with and without it to 1e-2 (4e-6 to 5e-5 measured).
"""
import pytest

from kinds_harness import runner_fixture

SCRIPT = "sw2dcv_weak_inflow_mpi.py"
run = runner_fixture(SCRIPT)


def test_the_precursor_mode_at_the_open_end_is_damped_at_he_0125(run):
    off = run(MODEL="gn", KIND="strong", HE=0.125, TF=2.0, OPEN_EQ=0)
    on = run(MODEL="gn", KIND="strong", HE=0.125, TF=2.0, OPEN_EQ=1)
    assert off["hmin"] < 0.9              # measured 0.857
    assert on["hmin"] > 0.97              # measured 0.991
    assert on["errH"] < 0.033 < off["errH"]   # measured 0.0313 against 0.0345


def test_a_coarser_mesh_is_not_changed(run):
    off = run(MODEL="gn", KIND="strong", HE=0.25, TF=2.0, OPEN_EQ=0)
    on = run(MODEL="gn", KIND="strong", HE=0.25, TF=2.0, OPEN_EQ=1)
    # The he = 0.25 bore's errH itself differs by 0.7% between platforms (0.028967 on linux-64, 0.028759 on macOS arm64), and so does
    # the size of the change: |on - off| measured 4e-6 on linux-64 (0.028971 against 0.028967) and 4.7e-5 on macOS arm64. 1e-2 relative
    # still separates "not changed" from the he = 0.125 case above, where the term moves errH by 10% (0.0313 against 0.0345).
    assert abs(on["errH"] - off["errH"]) < 1.0e-2 * off["errH"]


def test_two_ranks_give_the_serial_answer_with_the_ghost_state_rows(run):
    one = run(MODEL="gn", KIND="strong", HE=0.25, TF=2.0)
    two = run(ranks=2, MODEL="gn", KIND="strong", HE=0.25, TF=2.0)
    for key in ("errH", "errHu", "gain", "hmin", "hmax"):
        assert abs(one[key] - two[key]) < 1.0e-9 * (1.0 + abs(one[key])), key   # measured 1.6e-16 on errH
