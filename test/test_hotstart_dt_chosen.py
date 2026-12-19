"""C14 close-out (b): the step size the controller chose (``dt_chosen``) is solver state.

``HeuristicNL_dt_controller`` keeps the size it chose for a step (``dt_chosen``); a step the system step controller
shortened to land on an output time, by more than ``dtNLtrimRatio`` (1e-3), goes on from ``dt_chosen`` and not from the
sliver (``choose_dt_model``, C17 round 7). A hot start used to derive it again from the restart interval
(``initialize_dt_model``), so a run stopped at an output time and continued, whose next step is a sliver, went on from a
different size than the uninterrupted run.

The Celia sand column of test/richards/test_1 (``test_hotstart_predictor.py``'s deck) gets an output time 3e-8 d after
t = 0.1 d (``TNLIST``): the step after t = 0.1 is a sliver. The run is stopped at t = 0.1 and hot started (continue), with
the predictor on and off (off, the controller carried no state at all).
"""
import numpy as np
import pytest

import test_hotstart_predictor as P

#: output times every 0.002 d to t = 0.1 d, a sliver 3e-8 d after it, then one at 0.2 d; the system step is the smallest
#: model step (Sequential_MinModelStep), so the controller's own growth sets the steps (Sequential_tnList steps once per
#: output interval, and its step after the sliver is the whole interval)
SLIVER = {"TNLIST": ",".join([repr(i * 0.002) for i in range(51)] + ["0.10000003", "0.2"]),
          "SYSTEMCONTROLLER": "Sequential_MinModelStep"}


def _steps_after(directory):
    return P._steps(directory, float(P.T0))


@pytest.mark.parametrize("predictor", [True, False], ids=["predictor", "no_predictor"])
def test_a_hot_start_continues_the_step_controller_bit_for_bit(tmp_path, predictor):
    extra = dict(SLIVER, **({} if predictor else {"NOPREDICTOR": "1"}))
    full = P._run(tmp_path, "full", extra=extra)
    hot = P._hot(tmp_path, "hot", 1, 1, extra)
    a, b = _steps_after(full), _steps_after(hot)
    # the sliver is there: a step of 3e-8 d or so after t = 0.1 in both runs
    assert a[0, 0] - float(P.T0) < 1.0e-6 and a[0, 1] < 1.0e-6 and a[1, 1] > 1.0e-3
    assert np.array_equal(a, b), (a[:4], b[:4])
    assert np.array_equal(P._u(full), P._u(hot))


@P.needs_mpi
def test_a_hot_start_on_two_ranks_continues_the_step_controller(tmp_path):
    """The size is a scalar of the state, the same on every rank: stopped and continued on 2 ranks, the steps are the
    uninterrupted 2-rank run's (the dofs are compared to the Krylov tolerance, not bitwise: the parallel solve is)."""
    full = P._run(tmp_path, "full", 2, SLIVER)
    hot = P._hot(tmp_path, "hot", 2, 2, SLIVER)
    a, b = _steps_after(full), _steps_after(hot)
    assert a[0, 1] < 1.0e-6 and a[1, 1] > 1.0e-3
    assert np.array_equal(a, b), (a[:4], b[:4])
    assert P._rel(P._u(full), P._u(hot)) < 1.0e-12
