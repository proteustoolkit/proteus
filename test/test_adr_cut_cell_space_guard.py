"""ADR's cut-cell features refuse a trial space that is not nodal Lagrange P1/P2 on simplices (C0 round 30, item d).

ADR.h reads the polynomial order from the dof count (``pOrder``) rather than from the space, so a space with a P1 or P2 dof
count that is not nodal Lagrange would run the cut-cell terms on the wrong nodal values without an error. The check is
in ADR.py (``_requireNodalLagrangeSimplex``) and asks for the two FemTools classes the kernel is written for."""
import types

import pytest

from proteus import FemTools
from proteus.kernels import ADR


def coefficients(embedded=False, immersed=False):
    return types.SimpleNamespace(embeddedBoundary=embedded, immersedBoundary=immersed)


def space(cls):
    return object.__new__(cls)


@pytest.mark.parametrize("cls", [FemTools.C0_AffineLinearOnSimplexWithNodalBasis,
                                 FemTools.C0_AffineQuadraticOnSimplexWithNodalBasis])
@pytest.mark.parametrize("flags", [(True, False), (False, True), (True, True)])
def test_nodal_lagrange_simplex_spaces_pass(cls, flags):
    ADR._requireNodalLagrangeSimplex(coefficients(*flags), space(cls))


@pytest.mark.parametrize("cls", [FemTools.NC_AffineLinearOnSimplexWithNodalBasis,
                                 FemTools.DG_AffineLinearOnSimplexWithNodalBasis])
@pytest.mark.parametrize("flags", [(True, False), (False, True)])
def test_a_space_with_the_p1_dof_count_that_is_not_nodal_lagrange_is_refused(cls, flags):
    with pytest.raises(NotImplementedError, match="nodal Lagrange P1 or P2"):
        ADR._requireNodalLagrangeSimplex(coefficients(*flags), space(cls))


def test_the_plain_terms_are_not_restricted():
    ADR._requireNodalLagrangeSimplex(coefficients(), space(FemTools.NC_AffineLinearOnSimplexWithNodalBasis))
