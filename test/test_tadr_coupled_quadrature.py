"""``TADR.checkCoupledQuadrature``: two coupled models must share one quadrature rule, point for point.

C0 round 24 item 4. The Goswami deck (flow on Lobatto(nd, 1) = 3 points per triangle, transport on Gauss(nd, 3) = 4)
died in ``TADR.preStep`` with a broadcast error, and the check was thought not to see the quadrature at attach time.
It does: ``OneLevelTransport.__init__`` sets ``elementQuadraturePoints`` before ``NumericalSolution`` calls
``attachModels``, and the stock ``TADR.Coefficients.attachModels`` raises there (the deck, with the coupling and the
two rules as they were: ``ValueError: Coupled models TADR and flow model do not share an element quadrature rule
(4 vs 3 points per element)`` from ``attachModels``). The deck's own ``MyCoefficients.attachModels`` override did not
chain to the check, which is what let it through; that override is gone (C52). These tests pin the check itself, and
that the stock ``attachModels`` calls it before it aliases a single coupled array.
"""
import types

import numpy as np
import pytest

from proteus import Quadrature
from proteus.kernels import TADR


def _model(rule, boundary_rule=None, elements=11):
    points, _, _ = Quadrature.buildUnion({("u", 0): rule})
    boundary = boundary_rule if boundary_rule is not None else Quadrature.SimplexGaussQuadrature(1, 1)
    bpoints, _, _ = Quadrature.buildUnion({("u", 0): boundary})
    return types.SimpleNamespace(
        mesh=types.SimpleNamespace(nElements_global=elements),
        elementQuadraturePoints=points, elementBoundaryQuadraturePoints=bpoints,
        ebqe={("u", 0): np.zeros((elements, 3, 1))}, q={("u", 0): np.zeros((elements, len(points)))})


def test_gauss_and_lobatto_rules_are_refused():
    gauss = _model(Quadrature.SimplexGaussQuadrature(2, 3))
    lobatto = _model(Quadrature.SimplexLobattoQuadrature(2, 1))
    assert gauss.elementQuadraturePoints.shape[0] == 4 and lobatto.elementQuadraturePoints.shape[0] == 3
    with pytest.raises(ValueError, match=r"do not share an element quadrature rule \(4 vs 3 points per element\)"):
        TADR.checkCoupledQuadrature(gauss, "TADR", lobatto, "flow model")


def test_one_rule_passes_and_the_same_points_in_another_order_do_not():
    a = _model(Quadrature.SimplexGaussQuadrature(2, 3))
    TADR.checkCoupledQuadrature(a, "TADR", _model(Quadrature.SimplexGaussQuadrature(2, 3)), "flow model")
    b = _model(Quadrature.SimplexGaussQuadrature(2, 3))
    b.elementQuadraturePoints = b.elementQuadraturePoints[::-1].copy()      # the order scrambles coupled fields
    with pytest.raises(ValueError, match="do not share an element quadrature rule"):
        TADR.checkCoupledQuadrature(a, "TADR", b, "flow model")


def test_the_element_boundary_rule_is_checked_too():
    a = _model(Quadrature.SimplexLobattoQuadrature(2, 1), Quadrature.SimplexGaussQuadrature(1, 1))
    b = _model(Quadrature.SimplexLobattoQuadrature(2, 1), Quadrature.SimplexGaussQuadrature(1, 3))
    with pytest.raises(ValueError, match="do not share an element boundary quadrature rule"):
        TADR.checkCoupledQuadrature(a, "TADR", b, "flow model")


def test_the_stock_attachModels_refuses_a_mismatch_before_it_aliases_anything():
    """TADR is model 1 and the flow model 0 (the defaults); the transport is given Gauss(2, 3), the flow Lobatto(2, 1)."""
    flow = _model(Quadrature.SimplexLobattoQuadrature(2, 1))
    transport = _model(Quadrature.SimplexGaussQuadrature(2, 3))
    coefficients = TADR.Coefficients(aOfX={0: lambda x: 1.0}, V_model=0, ME_model=1, specified_velocity=False,
                                     STABILIZATION_TYPE="Galerkin", FCT=False)
    with pytest.raises(ValueError, match=r"Coupled models TADR and flow model do not share"):
        coefficients.attachModels([flow, transport])
    assert not hasattr(coefficients, "q_v")             # nothing was aliased from the flow model first


def test_a_different_mesh_is_refused():
    with pytest.raises(ValueError, match="different meshes"):
        TADR.checkCoupledQuadrature(_model(Quadrature.SimplexGaussQuadrature(2, 3), elements=3), "TADR",
                                    _model(Quadrature.SimplexGaussQuadrature(2, 3), elements=4), "flow model")
