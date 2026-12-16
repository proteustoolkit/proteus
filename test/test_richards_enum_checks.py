"""C0 round 28: Richards PSK_type / STABILIZATION_TYPE accept a name or its integer code (numpy integers too), reject the rest with a
ValueError that names the value."""
import numpy as np
import pytest

from proteus.kernels import Richards


def _coef(**kw):
    return Richards.Coefficients(1, np.array([1.0]), np.array([2.0]), np.array([1.0]), np.array([0.0]), np.array([1.0]), np.array([-9.8]), 1.0, 0.0, **kw)


@pytest.mark.parametrize("psk,code", [("VG", 0), (1, 1), (np.int64(3), 3), (np.int32(4), 4), ("BC_MUALEM", 2)])
def test_psk_name_or_code(psk, code):
    assert _coef(PSK_type=psk).PSK_type == code


@pytest.mark.parametrize("bad", [True, 7, -1, 1.0, None, "vg", np.bool_(True)])
def test_psk_rejected(bad):
    with pytest.raises(ValueError, match="PSK_type"):
        _coef(PSK_type=bad)


@pytest.mark.parametrize("stab,code", [("Galerkin", 0), (2, 2), (np.int64(3), 3)])
def test_stabilization_name_or_code(stab, code):
    assert _coef(STABILIZATION_TYPE=stab).STABILIZATION_TYPE == code


@pytest.mark.parametrize("bad", [None, 9, 2.0, "EV"])
def test_stabilization_rejected_with_a_value_error(bad):          # None used to raise TypeError out of the message itself
    with pytest.raises(ValueError, match="STABILIZATION_TYPE"):
        _coef(STABILIZATION_TYPE=bad)
