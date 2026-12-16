"""C0 round 28: m_comp_co2 refuses a seepage face (its exteriorNumericalFlux2 is the pre-round-26 one; no deck uses one)."""
import numpy as np
import pytest

from proteus.kernels import m_comp_co2


class _Mesh:
    nExteriorElementBoundaries_global = 3
    exteriorElementBoundariesArray = np.arange(3)
    elementBoundaryMaterialTypes = np.array([1, 2, 2])


def test_m_comp_co2_refuses_seepage(monkeypatch):
    import proteus.SubsurfaceTransportCoefficients as S

    class _B:
        def __init__(self, mesh): pass
        def initializeMaterialTypes(self): return None, None, None
    monkeypatch.setattr(S, "BlockHeterogeneousCoefficients", _B)
    c = object.__new__(m_comp_co2.Coefficients)
    c.getSeepageFace = lambda t: int(t == 2)
    with pytest.raises(NotImplementedError, match="seepage"):
        c.initializeMesh(_Mesh())
    c.getSeepageFace = lambda t: 0
    c.initializeMesh(_Mesh())
    c.getSeepageFace = None
    c.initializeMesh(_Mesh())
