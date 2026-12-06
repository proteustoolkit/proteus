"""The stage counter of every kernel's SSP integrator is part of its state() (C0 round 21).

``lstage`` counts the stages a step has taken; only an accepted step puts it back to 0, so a step that is retried
(NumericalSolution.restoreSystemStepState) has to. The decks that retry a step are in test_kernel_retry_state.py;
Richards.RKEV and m_comp_co2.RKEV have none, so every class is checked here without a run: the counter goes through
state()/set_state(), an archive written before it was part of the state (no ``lstage``) reads as a step boundary, and
the base class's state (the mass history) still goes with it.
"""
import importlib

import numpy as np
import pytest

KERNELS = ["VOS3P", "VOF", "VOF3P", "NCLS", "TADR", "Richards", "m_comp_co2"]


def _rkev(kernel):
    cls = importlib.import_module("proteus.kernels." + kernel).RKEV
    ti = object.__new__(cls)
    ti.nc = 1
    ti.integrateInterpolationPoints = False
    ti.m_last = {0: np.arange(4.0)}
    ti.m_ip_last = {}
    ti.dtLast = 0.5
    ti.lstage = 0
    return ti


@pytest.mark.parametrize("kernel", KERNELS)
def test_stage_counter_goes_through_state(kernel):
    ti = _rkev(kernel)
    ti.lstage = 2
    state = ti.state()
    assert state["lstage"] == 2 and "m_last_0" in state
    ti.lstage = 3          # the stages of the failed attempt
    ti.m_last[0][:] = -1.0
    ti.set_state(state)
    assert ti.lstage == 2
    np.testing.assert_array_equal(ti.m_last[0], np.arange(4.0))


@pytest.mark.parametrize("kernel", KERNELS)
def test_an_archive_without_the_counter_is_a_step_boundary(kernel):
    ti = _rkev(kernel)
    state = ti.state()
    del state["lstage"]
    ti.lstage = 3
    ti.set_state(state)
    assert ti.lstage == 0
