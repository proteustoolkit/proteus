"""The level set family refuses coupled models on different quadrature rules before it aliases a coupled array (C0 round 25).

``TADR.checkCoupledQuadrature`` (round 24) is called from ``attachModels`` by TADR and Richards. The level set family exchanges the
same kind of field (the flow's velocity, the level set's phi and grad(phi), the VOF's H, the redistanced distance) as bare quadrature
arrays indexed ``eN*nQuadraturePoints_element + k``, so a mismatch of rule (point count, or the same points in another order) reads
the wrong entries or past the end. Each pair that reads another model's quadrature array checks its partner:

* NCLS: the flow model, the redistancing model;  RDLS: the level set model;  VOF: the level set model, the flow model;
* MCorr: the level set model, the VOF model;  CLSVOF: the flow model, the VOS model.
The mismatch is Gauss(2, 3) = 4 points against Lobatto(2, 1) = 3 points per triangle, as in the Goswami deck of round 24."""
import types

import numpy as np
import pytest

from proteus import Quadrature
from proteus.kernels import CLSVOF, MCorr, NCLS, RDLS, VOF


def _model(rule, elements=7):
    points, _, _ = Quadrature.buildUnion({("u", 0): rule})
    bpoints, _, _ = Quadrature.buildUnion({("u", 0): Quadrature.SimplexGaussQuadrature(1, 1)})
    return types.SimpleNamespace(mesh=types.SimpleNamespace(nElements_global=elements),
                                 elementQuadraturePoints=points, elementBoundaryQuadraturePoints=bpoints, ebq={}, ebqe={}, q={})


GAUSS, LOBATTO = Quadrature.SimplexGaussQuadrature(2, 3), Quadrature.SimplexLobattoQuadrature(2, 1)
MATCH = r"Coupled models %s and %s do not share an element quadrature rule \(4 vs 3 points per element\)"

# (attachModels, a stand-in coefficients, the model list, the pair named in the refusal)
CASES = {
    "ncls-flow": (NCLS.Coefficients.attachModels, dict(modelIndex=0, flowModelIndex=1, RD_modelIndex=None),
                  [GAUSS, LOBATTO], ("NCLS", "flow model")),
    "ncls-rd": (NCLS.Coefficients.attachModels, dict(modelIndex=0, flowModelIndex=-1, RD_modelIndex=1),
                [GAUSS, LOBATTO], ("NCLS", "redistancing model")),
    "rdls-ls": (RDLS.Coefficients.attachModels, dict(nModelId=1, rdModelId=0), [GAUSS, LOBATTO], ("RDLS", "level set model")),
    "vof-ls": (VOF.Coefficients.attachModels, dict(modelIndex=0, RD_modelIndex=None, LS_modelIndex=1, V_model=None),
               [GAUSS, LOBATTO], ("VOF", "level set model")),
    "vof-flow": (VOF.Coefficients.attachModels, dict(modelIndex=0, RD_modelIndex=None, LS_modelIndex=None, V_model=1),
                 [GAUSS, LOBATTO], ("VOF", "flow model")),
    "mcorr-ls": (MCorr.Coefficients.attachModels, dict(me_model=0, levelSetModelIndex=1, VOFModelIndex=2),
                 [GAUSS, LOBATTO, GAUSS], ("MCorr", "level set model")),
    "mcorr-vof": (MCorr.Coefficients.attachModels, dict(me_model=0, levelSetModelIndex=1, VOFModelIndex=2),
                  [GAUSS, GAUSS, LOBATTO], ("MCorr", "VOF model")),
    "clsvof-flow": (CLSVOF.Coefficients.attachModels, dict(modelIndex=0, flowModelIndex=1, VOS_model=None),
                    [GAUSS, LOBATTO], ("CLSVOF", "flow model")),
    "clsvof-vos": (CLSVOF.Coefficients.attachModels, dict(modelIndex=0, flowModelIndex=None, VOS_model=1),
                   [GAUSS, LOBATTO], ("CLSVOF", "VOS model")),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_mismatched_rule_is_refused_before_anything_is_aliased(case):
    attach, attrs, rules, (a, b) = CASES[case]
    me = types.SimpleNamespace(**attrs)
    with pytest.raises(ValueError, match=MATCH % (a, b)):
        attach(me, [_model(r) for r in rules])
    assert not any(hasattr(me, name) for name in ("q_v", "q_phi", "q_u0", "q_u_ls", "q_H_vof", "q_vos", "ebqe_rd_u"))


@pytest.mark.parametrize("case", sorted(CASES))
def test_one_shared_rule_passes_the_check(case):
    """With the same rule the check passes and attachModels goes on (to the first array of a stand-in model that has none: a KeyError or
    AttributeError, never the quadrature refusal)."""
    attach, attrs, rules, _ = CASES[case]
    with pytest.raises((KeyError, AttributeError, TypeError)) as e:
        attach(types.SimpleNamespace(**attrs), [_model(GAUSS) for _ in rules])
    assert "quadrature rule" not in str(e.value)
