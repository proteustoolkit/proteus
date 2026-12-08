"""RANS2P refuses a ``useExact`` that changed after the model was built (C0 round 24).

``useExact`` decides the Jacobian's sparsity pattern when the model is built (the ghost-penalty couplings of the cut cells,
``hasCutCells``); set afterwards, the residual runs the cut-cell code and the Jacobian has no slot for those couplings."""
import types

import pytest

from proteus.kernels import RANS2P


def _model(at_construction, now):
    return types.SimpleNamespace(coefficients=types.SimpleNamespace(useExact=now), _useExactAtConstruction=at_construction)


@pytest.mark.parametrize("built, now", [(False, False), (True, True), (False, 0), (True, 1.0)])
def test_an_unchanged_use_exact_passes(built, now):
    RANS2P.LevelModel._checkUseExactUnchanged(_model(built, now))


@pytest.mark.parametrize("built, now", [(False, True), (True, False)])
def test_a_changed_use_exact_is_refused(built, now):
    with pytest.raises(RuntimeError, match="useExact is %s and was %s when the model was built" % (now, built)):
        RANS2P.LevelModel._checkUseExactUnchanged(_model(built, now))


def test_a_model_that_never_recorded_it_is_not_refused():
    """A LevelModel subclass or a test double built without RANS2P.LevelModel.__init__ has no record to compare with."""
    RANS2P.LevelModel._checkUseExactUnchanged(types.SimpleNamespace(coefficients=types.SimpleNamespace(useExact=True)))
