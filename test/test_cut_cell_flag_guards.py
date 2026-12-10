"""VOF and ADR refuse a cut-cell flag that changed after the model was built (C0 round 25; RANS2P's guard of round 24).

The flags (VOF ``useExact_s``, ADR ``embeddedBoundary`` / ``immersedBoundary``) decide the Jacobian's sparsity pattern when the model
is built (the ghost-penalty couplings of the cut cells, ``hasCutCells``); set afterwards, the residual runs the cut-cell code and the
Jacobian has no slot for those couplings. ``getJacobian`` refuses; the residual alone is harmless."""
import re
import types

import pytest

from proteus.kernels import ADR, VOF


def _vof(built, now):
    return types.SimpleNamespace(coefficients=types.SimpleNamespace(useExact_s=now), _useExactAtConstruction=built)


def _adr(built, now):
    return types.SimpleNamespace(coefficients=types.SimpleNamespace(embeddedBoundary=now[0], immersedBoundary=now[1]),
                                 _cutCellsAtConstruction=built)


@pytest.mark.parametrize("built, now", [(False, False), (True, True), (False, 0), (True, 1.0)])
def test_vof_unchanged_passes(built, now):
    VOF.LevelModel._checkUseExactUnchanged(_vof(built, now))


@pytest.mark.parametrize("built, now", [(False, True), (True, False)])
def test_vof_changed_is_refused(built, now):
    with pytest.raises(RuntimeError, match="useExact_s is %s and was %s when the model was built" % (now, built)):
        VOF.LevelModel._checkUseExactUnchanged(_vof(built, now))


@pytest.mark.parametrize("built, now", [((False, False), (False, False)), ((True, False), (True, False)), ((False, True), (False, True)),
                                        ((True, True), (1, 1))])
def test_adr_unchanged_passes(built, now):
    ADR.LevelModel._checkCutCellsUnchanged(_adr(built, now))


@pytest.mark.parametrize("built, now", [((False, False), (True, False)), ((False, False), (False, True)), ((True, False), (False, False)),
                                        ((True, True), (True, False))])
def test_adr_changed_is_refused(built, now):
    with pytest.raises(RuntimeError, match=re.escape("was %s when the model was built" % (built,))):
        ADR.LevelModel._checkCutCellsUnchanged(_adr(built, now))


def test_a_model_that_never_recorded_it_is_not_refused():
    VOF.LevelModel._checkUseExactUnchanged(types.SimpleNamespace(coefficients=types.SimpleNamespace(useExact_s=True)))
    ADR.LevelModel._checkCutCellsUnchanged(types.SimpleNamespace(coefficients=types.SimpleNamespace(embeddedBoundary=True,
                                                                                                    immersedBoundary=True)))
