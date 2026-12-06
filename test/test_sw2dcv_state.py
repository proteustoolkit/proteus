"""SW2DCV RKEV carries the dry-state tolerance hEps through a hot start (C14 note 3.5 letter j; measured with the
state-difference oracle on circular_damBreak: hEps is eps * max(h) of the initial condition, a hot start builds it
from the archive's depth, which moved every dry-state decision of the limiter, 1e-4 after one output interval)."""
import types

import numpy as np

from proteus.kernels import SW2DCV


def _rkev(hEps):
    ti = object.__new__(SW2DCV.RKEV)
    ti.nc = 3
    ti.lstage = 0
    ti.u_dof_last = {ci: np.zeros(4) for ci in range(3)}
    ti.u_dof_lstage = {ci: np.zeros(4) for ci in range(3)}
    ti.transport = types.SimpleNamespace(hEps=hEps, dLow=None, h_dof_old=np.zeros(4))
    return ti


def test_heps_round_trips():
    a, b = _rkev(1.0e-5 * 2.0), _rkev(1.0e-5 * 1.5)
    b.set_state(a.state())
    assert b.transport.hEps == a.transport.hEps


def test_no_heps_before_the_data_structures_exist():
    a = _rkev(None)
    assert "transport_hEps" not in a.state()
    b = _rkev(3.0)
    b.set_state(a.state())
    assert b.transport.hEps == 3.0


def test_dlow_is_recomputed_not_carried():
    """dLow is one value per nonzero of the rank's matrix: not state a hot start on another partition can move. It is the
    low-order dissipation of the step's initial solution, so set_state recomputes it from the restored u_dof_last and hEps
    (measured: bit for bit the one choose_dt computed, same partition; 1.5e-4 -> 6e-13 on another number of ranks)."""
    a = _rkev(2.0e-5)
    a.transport.dLow = np.ones(7)
    assert not any("dLow" in key for key in a.state())
    for ci in range(3):
        a.u_dof_last[ci][:] = ci + 1
    b = _rkev(1.0e-5)
    b.transport.dLow = np.zeros(7)
    calls = []
    b.calculateEdgeBasedCFL = lambda h, hu, hv: calls.append((h.copy(), hu.copy(), hv.copy(), b.transport.hEps))
    b.set_state(a.state())
    assert len(calls) == 1
    h, hu, hv, hEps = calls[0]
    assert (h == 1).all() and (hu == 2).all() and (hv == 3).all() and hEps == 2.0e-5
