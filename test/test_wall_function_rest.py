"""WallFunctions.tangentialVelocity at rest (C0 round 29): the tangential direction of a zero velocity was 0/0 = NaN in every wall value
(sediment_erosion with a ramped inflow: 912 NaN boundary values, NaN residual of RANS3PF at the first Newton iteration). It is now the
direction of the stream velocity U0, or the zero vector when U0 has no tangential part either."""
import numpy as np
import pytest

from proteus import BoundaryConditions as bc


def _wall(U0):
    k = bc.kWall(Y=0.01, Yplus=30.0, nu=1e-6)
    return bc.WallFunctions(turbModel='ke', kWall=k, Y=0.01, Yplus=30.0, U0=U0, nu=1e-6)


def test_no_tangential_part_anywhere_gives_zeros_not_nan():
    w = _wall([0.0, 0.3, 0.0])
    w.tangentialVelocity(np.zeros(3), 1.0, np.array([0.0, 1.0]), uInit=True)   # U0 normal to the wall
    assert np.all(np.isfinite(w.tV)) and np.all(w.tV == 0.0)


def test_a_tangential_velocity_keeps_its_unit_direction():
    w = _wall([0.3, 0.4, 0.0])
    w.tangentialVelocity(np.zeros(3), 1.0, np.array([0.0, 1.0]), uInit=True)
    assert np.allclose(w.tV, [1.0, 0.0, 0.0])


def test_rest_with_a_stream_direction_uses_u0():
    w = _wall([0.3, 0.0, 0.0])
    w.model = object()                    # attached: the velocity comes from the model ...
    w.extractVelocity = lambda x, t, n: (0.0, 0.0, 0.0)   # ... and the flow is at rest
    w.tangentialVelocity(np.zeros(3), 1.0, np.array([0.0, 1.0]), uInit=False)
    assert np.allclose(w.tV, [1.0, 0.0, 0.0])
