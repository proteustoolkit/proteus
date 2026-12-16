"""C17/C14 round 7: ``HeuristicNL_dt_controller`` does not let a shortened step become the step size.

The bio3d Richards deck (Mike, hot start at t = 0.157258) takes its first step at dt = 1.36e-8: the system step controller
landed it on the next output time, which was that close (``SplitOperator.stepExact_system`` sets ``dt_model``). The state
takes 6 Newton iterations per step, inside the no-growth band [6, 12] of the deck's n file, so dt stayed at 1.36e-8
(99 steps to T = 0.25 once the floor was raised to 7). The controller now keeps the size it chose (``dt_chosen``) and
goes on from it after a step that the caller shortened by orders of magnitude (``dtNLrestoreAfterTrim``,
``dtNLtrimRatio``). These tests drive the controller with a stub model: no solver, only the iteration counts, the
shortened steps and the failures the test scripts, so they run in milliseconds and pin the rule itself.
"""
import types

import numpy as np
import pytest

from proteus.StepControl import HeuristicNL_dt_controller


class _TI:
    nStages = 1

    def setFromOptions(self, n):
        pass

    def set_dt(self, dt):
        pass

    def updateTimeHistory(self, resetFromDOF=False):
        pass


class _LevelModel:
    def __init__(self):
        self.timeIntegration = _TI()

    def updateTimeHistory(self, resetFromDOF=False):
        pass


def _controller(**opts):
    solver = types.SimpleNamespace(its=0)
    model = types.SimpleNamespace(levelModelList=[_LevelModel()],
                                  uList=[np.zeros(3)], rList=[np.zeros(3)],
                                  solver=types.SimpleNamespace(solverList=[solver]), name="stub")
    n = types.SimpleNamespace(maxSolverFailures=100, maxErrorFailures=100, **opts)
    sc = HeuristicNL_dt_controller(model, n)
    sc.initialize_dt_model(0.157258, 0.157258 + 7.0e-4)
    return sc, solver


def _step(sc, solver, its, taken=None, fails=0):
    """One model step: the caller shortens it to ``taken`` (the system controller landing it on an output time), ``fails``
    failed attempts cut it, then it succeeds with ``its`` iterations. Returns the dt that was taken."""
    if taken is not None:
        sc.dt_model = taken
        sc.set_dt_allLevels()
    for _ in range(fails):
        assert sc.retryStep_solverFailure()
    solver.its = its
    dt = sc.dt_model
    sc.updateTimeHistory()
    sc.choose_dt_model()
    return dt


def test_a_step_shortened_by_orders_of_magnitude_does_not_become_the_step_size():
    """The bio3d stall: 7e-4 chosen, 1.36e-8 taken (the output time was that close), 6 iterations in [6, 12]."""
    sc, solver = _controller(nonlinearIterationsFloor=6, nonlinearIterationsCeil=12)
    assert _step(sc, solver, its=6, taken=1.36409e-8) == pytest.approx(1.36409e-8)
    assert sc.dt_model == pytest.approx(7.0e-4)
    assert _step(sc, solver, its=6) == pytest.approx(7.0e-4)
    assert sc.dt_model == pytest.approx(7.0e-4)


def test_without_the_rule_the_sliver_is_the_step_size_for_good():
    sc, solver = _controller(nonlinearIterationsFloor=6, nonlinearIterationsCeil=12, dtNLrestoreAfterTrim=False)
    _step(sc, solver, its=6, taken=1.36409e-8)
    assert all(_step(sc, solver, its=6) == pytest.approx(1.36409e-8) for _ in range(20))


def test_the_restored_size_still_grows_below_the_floor_and_is_not_restored_above_the_ceil():
    sc, solver = _controller(nonlinearIterationsFloor=4, nonlinearIterationsCeil=8)
    _step(sc, solver, its=3, taken=1.0e-8)
    assert sc.dt_model == pytest.approx(2 * 7.0e-4)
    sc, solver = _controller(nonlinearIterationsFloor=4, nonlinearIterationsCeil=8)
    _step(sc, solver, its=9, taken=1.0e-8)       # a hard sliver step: cut from the sliver, as before
    assert sc.dt_model == pytest.approx(0.5e-8)


@pytest.mark.parametrize("taken", [3.5e-4, 7.0e-5, 7.0e-6, 7.0e-7 * 1.01])
def test_a_step_shortened_by_less_than_the_ratio_is_decided_as_before(taken):
    """Landing on an output time shortens most steps, by a half or a tenth: the classic decision (hold in the band)."""
    sc, solver = _controller(nonlinearIterationsFloor=6, nonlinearIterationsCeil=12)
    assert _step(sc, solver, its=6, taken=taken) == pytest.approx(taken)
    assert sc.dt_model == pytest.approx(taken)


def test_a_step_that_failed_is_decided_as_before():
    """A shortened step that also failed an attempt: dt_model was cut by the failures, and the classic decision stands."""
    sc, solver = _controller(nonlinearIterationsFloor=6, nonlinearIterationsCeil=12)
    dt = _step(sc, solver, its=6, taken=1.0e-8, fails=1)
    assert dt == pytest.approx(0.5e-8)
    assert sc.dt_model == pytest.approx(0.5e-8)
    # the flag was cleared: the next shortened step is restored, from the size chosen after the failed one
    _step(sc, solver, its=6, taken=0.5e-8 * 1.0e-4)
    assert sc.dt_model == pytest.approx(0.5e-8)


def test_no_shortening_no_change():
    """Without a shortened step the controller takes the classic decisions: hold in the band, grow below the floor, cut above the ceil."""
    sc, solver = _controller(nonlinearIterationsFloor=4, nonlinearIterationsCeil=8)
    d0 = sc.dt_model
    assert _step(sc, solver, its=6) == d0 and sc.dt_model == d0
    _step(sc, solver, its=3)
    assert sc.dt_model == 2 * d0
    _step(sc, solver, its=9)
    assert sc.dt_model == d0


def test_the_ratio_is_the_decks_to_set():
    sc, solver = _controller(nonlinearIterationsFloor=6, nonlinearIterationsCeil=12, dtNLtrimRatio=0.5)
    _step(sc, solver, its=6, taken=3.0e-4)
    assert sc.dt_model == pytest.approx(7.0e-4)
