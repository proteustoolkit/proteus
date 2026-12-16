"""The coefficients' ``forceStrongConditions`` of the level-set family (C0 round 27, item (d)).

VOF, VOF3P and CLSVOF took ``forceStrongConditions`` in their ``Coefficients``; their ``LevelModel`` set the attribute ``False`` unconditionally (the
force-strong path was switched off), so ``True`` ran the weak model, silently. NCLS, Dissipation and Kappa never had the argument. The
model attribute stays (it switches the row replacement of ``getResidual``/``getJacobian``, ``True`` only when a declared setter has strong
faces: test_transport_boundary_kinds.py, test_clsvof_boundary_kinds.py, test_turbulence_boundary_kinds.py); the argument is what was dead:
a truthy value is refused now, with the way to strong rows that works (``BoundaryKinds.strong``), and ``False``/``0``/``None`` still pass. VOF3P and
NCLS3P carried the dead branches of the same path (a flag set ``False`` on the line before ``if self.forceStrongConditions:``): removed.
"""
import inspect

import pytest

from proteus import BoundaryKinds
from proteus.kernels import CLSVOF, Dissipation, Kappa, NCLS, NCLS3P, VOF, VOF3P

WITH_ARGUMENT = [VOF, VOF3P, CLSVOF]


@pytest.mark.parametrize("module", WITH_ARGUMENT, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
@pytest.mark.parametrize("value", [True, 1, 2.0])
def test_a_truthy_flag_is_refused_with_the_way_to_strong_faces(module, value):
    with pytest.raises(ValueError, match="no effect.*BoundaryKinds.strong"):
        module.Coefficients(forceStrongConditions=value)


@pytest.mark.parametrize("module", WITH_ARGUMENT, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
@pytest.mark.parametrize("value", [False, 0, None])
def test_a_false_flag_is_what_every_deck_that_named_it_got(module, value):
    c = module.Coefficients(forceStrongConditions=value)
    assert not hasattr(c, "forceStrongConditions"), "the coefficients carry no flag any more"


@pytest.mark.parametrize("module", [NCLS, Dissipation, Kappa, NCLS3P], ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_the_other_coefficients_never_had_the_argument(module):
    assert "forceStrongConditions" not in inspect.signature(module.Coefficients.__init__).parameters


@pytest.mark.parametrize("module", [VOF3P, NCLS3P], ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_the_3p_models_keep_no_dead_force_strong_branch(module):
    src = inspect.getsource(module.LevelModel)
    assert "dirichletConditionsForceDOF" not in src
    assert src.count("if self.forceStrongConditions") == 0


def test_the_helper_names_the_declared_setter():
    with pytest.raises(ValueError, match="proteus.BoundaryKinds.declare"):
        BoundaryKinds.refuseForceStrongFlag("X", True)
    BoundaryKinds.refuseForceStrongFlag("X", False)
