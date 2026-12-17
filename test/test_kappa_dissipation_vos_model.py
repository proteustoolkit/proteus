"""Kappa and Dissipation attachModels: the solid-fraction (VOS) model.

Before, VOS_model crashed attachModels (``model[...]`` is not defined: NameError), and a deck that passed SED_model
without VOS_model got the model's own kappa (dissipation) as the solid fraction, its (nE,nQ) array read as a
(nE,nQ,nSpace) gradient. sediment_erosion, serial against 2 ranks: step-1 kappa gap 5e-13 -> 1.7e-21 with the wiring
fixed. Now VOS_model attaches the vos model's arrays, and SED_model without VOS_model is refused by name.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.kernels import Dissipation, Kappa

NE, NQ, NB, ND = 3, 4, 2, 2


class _Arrays(dict):
    """q / ebqe / ebq: an array of the right shape for any key asked for."""
    def __init__(self, nq):
        super().__init__()
        self.nq = nq

    def __missing__(self, key):
        shape = (NE, self.nq, ND) if key[0] == 'grad(u)' or key[0] in ('velocity', 'f') else (NE, self.nq)
        if key == 'n':
            shape = (NE, self.nq, ND)
        self[key] = np.full(shape, float(len(self)) + 1.0)
        return self[key]


def _model(tag, nu=1):
    m = SimpleNamespace(
        q=_Arrays(NQ), ebqe=_Arrays(NB), ebq={},
        u={i: SimpleNamespace(dof=np.zeros(5)) for i in range(4)},
        coefficients=SimpleNamespace(rho_s=2650.0, q_porosity=np.ones((NE, NQ)), ebqe_porosity=np.ones((NE, NB))), tag=tag)
    return m


def _models():
    # 0 flow, 1 vos, 2 sediment, 3 kappa, 4 dissipation
    ml = [_model(t) for t in ("flow", "vos", "sed", "kappa", "dissipation")]
    return ml


def _kappa(**kw):
    return Kappa.Coefficients(V_model=0, ME_model=3, dissipation_model=4, nd=ND, initialize=False, **kw)


def _dissipation(**kw):
    return Dissipation.Coefficients(V_model=0, ME_model=4, kappa_model=3, nd=ND, initialize=False, **kw)


FACTORIES = [pytest.param(_kappa, 3, id="Kappa"), pytest.param(_dissipation, 4, id="Dissipation")]


@pytest.mark.parametrize("make,me", FACTORIES)
def test_vos_model_attaches_the_vos_models_arrays(make, me):
    ml = _models()
    c = make(VOS_model=1)
    c.attachModels(ml)
    assert c.vosModel is ml[1]
    assert c.q_vos is ml[1].q[('u', 0)]
    assert c.grad_vos is ml[1].q[('grad(u)', 0)]
    assert c.grad_vos.shape == (NE, NQ, ND)
    assert c.ebqe_vos is ml[1].ebqe[('u', 0)]
    assert c.ebqe_grad_vos is ml[1].ebqe[('grad(u)', 0)]


@pytest.mark.parametrize("make,me", FACTORIES)
def test_sediment_model_with_vos_model_attaches(make, me):
    ml = _models()
    c = make(VOS_model=1, SED_model=2)
    c.attachModels(ml)
    assert c.q_vos is ml[1].q[('u', 0)]
    assert c.rho_s == 2650.0
    assert c.vs is ml[2].q[('u', 0)]


@pytest.mark.parametrize("make,me", FACTORIES)
def test_sediment_model_without_vos_model_is_refused(make, me):
    ml = _models()
    c = make(SED_model=2)
    with pytest.raises(ValueError) as e:
        c.attachModels(ml)
    msg = str(e.value)
    assert "VOS_model" in msg and "solid fraction" in msg and "SED_model=2" in msg


@pytest.mark.parametrize("make,me", FACTORIES)
def test_no_sediment_models_still_attaches_without_vos(make, me):
    ml = _models()
    c = make()
    c.attachModels(ml)
    assert c.q_vos is ml[me].q[('u', 0)]
