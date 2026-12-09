"""``RDLS.SubgridError(lag=True)``: tau's dH is the previous accepted step's (C0 round 24; the class used to pin ``lag=False``).

The kernel reads ``q_dH_last`` (= ``q[('dH_sge', 0, 0)]``) when ``lag_subgridError`` > 0. Unlagged, ``dH_sge`` is ``dH`` itself; lagged it
is its own array, copied from ``dH`` at initialization and by ``updateSubgridErrorHistory`` (once per accepted step; and by the two
evaluations ``Coefficients.preStep`` makes after it resets the level set)."""
import types

import numpy as np

from proteus.kernels import RDLS


def _coefficients():
    return types.SimpleNamespace(nc=1, sd=True)


def _q(seed=1):
    rng = np.random.RandomState(seed)
    return {("dH", 0, 0): rng.rand(5, 3, 2)}


def test_the_default_is_unlagged_and_aliases_dH():
    sge = RDLS.SubgridError(_coefficients(), 2)
    q = _q()
    sge.initializeElementQuadrature(None, 0.0, q)
    assert not sge.lag and q[("dH_sge", 0, 0)] is q[("dH", 0, 0)]
    q[("dH", 0, 0)][:] = 7.0
    sge.updateSubgridErrorHistory()
    assert (q[("dH_sge", 0, 0)] == 7.0).all() and sge.state() is None          # still the same array


def test_lagged_dH_is_its_own_array_refreshed_once_per_accepted_step():
    sge = RDLS.SubgridError(_coefficients(), 2, lag=True)
    q = _q()
    first = q[("dH", 0, 0)].copy()
    sge.initializeElementQuadrature(None, 0.0, q)
    assert sge.lag and sge.lagRequested and q[("dH_sge", 0, 0)] is not q[("dH", 0, 0)]
    np.testing.assert_array_equal(q[("dH_sge", 0, 0)], first)
    q[("dH", 0, 0)][:] = 7.0                                                      # the next iterates move dH, not dH_sge
    np.testing.assert_array_equal(q[("dH_sge", 0, 0)], first)
    sge.updateSubgridErrorHistory()                                               # the step is accepted
    assert (q[("dH_sge", 0, 0)] == 7.0).all()


def test_the_lagged_dH_is_state():
    a = RDLS.SubgridError(_coefficients(), 2, lag=True)
    qa = _q(1)
    a.initializeElementQuadrature(None, 0.0, qa)
    state = a.state()
    assert set(state) == {"dH_sge_0", "dH_0"}
    assert state["dH_sge_0"] is not qa[("dH_sge", 0, 0)]                          # a copy
    b = RDLS.SubgridError(_coefficients(), 2, lag=True)
    qb = _q(2)
    b.initializeElementQuadrature(None, 0.0, qb)
    b.set_state(state)
    np.testing.assert_array_equal(qb[("dH_sge", 0, 0)], qa[("dH_sge", 0, 0)])
    assert state["dH_sge_0"] is not qb[("dH_sge", 0, 0)]


def test_dH_is_state_too_it_is_what_the_next_step_lags():
    """RDLS's calculateCoefficients/calculateElementResidual do nothing, so the step's start copies whatever dH the last residual left into
    dH_sge: a retried step must find the dH of its start, not of the failed attempt's last iterate."""
    sge = RDLS.SubgridError(_coefficients(), 2, lag=True)
    q = _q(1)
    sge.initializeElementQuadrature(None, 0.0, q)
    q[("dH", 0, 0)][:] = 3.0
    start = sge.state()
    q[("dH", 0, 0)][:] = 9.0                                                      # the failed attempt's solve
    sge.updateSubgridErrorHistory()
    sge.set_state(start)                                                           # the retry
    assert (q[("dH", 0, 0)] == 3.0).all()
    sge.updateSubgridErrorHistory()                                                # the retried step's start
    assert (q[("dH_sge", 0, 0)] == 3.0).all()
    sge.set_state({"dH_sge_0": start["dH_sge_0"]})                                 # an older archive: the lagged copy alone
    np.testing.assert_array_equal(q[("dH_sge", 0, 0)], start["dH_sge_0"])
