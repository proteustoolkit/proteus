"""A Dirichlet value function that raises is reported with its face and model (C0 r35, found in r29).

``..._exterior.setDirichletValues`` used to wrap the evaluation in a bare ``except:`` that retried ``g(x, t)``
without the normal, so a failure inside ``g`` (a deck helper) surfaced as the retry's unrelated TypeError.
"""
import types

import numpy
import pytest

from proteus import NumericalFlux


def _flux(cls, g):
    nf = object.__new__(cls)
    nf.nc = 1
    vt = types.SimpleNamespace(
        name="twp_navier_stokes", movingDomain=False, timeIntegration=types.SimpleNamespace(t=0.5),
        ebqe={'n': numpy.array([[[1.0, 0.0]]])},
        mesh=types.SimpleNamespace(elementBoundaryMaterialTypes=numpy.array([0, 0, 7]),
                                   exteriorElementBoundariesArray=numpy.array([2])))
    nf.vt = vt
    nf.ebqe = {('u', 0): numpy.zeros((1, 1))}
    nf.DOFBoundaryConditionsDictList = [{(0, 0): g}]
    nf.DOFBoundaryPointDictList = [{(0, 0): numpy.array([0.25, 0.75, 0.0])}]
    nf.periodicBoundaryConditionsDictList = [{}]
    return nf


CLASSES = [NumericalFlux.NavierStokes_Advection_DiagonalUpwind_Diffusion_IIPG_exterior,
           NumericalFlux.Advection_DiagonalUpwind_Diffusion_IIPG_exterior]


@pytest.mark.parametrize("cls", CLASSES)
def test_values_with_and_without_the_normal(cls):
    with_n = _flux(cls, lambda x, t, n: x[0] + t + n[0])
    with_n.setDirichletValues({('u', 0): numpy.zeros((1, 1))})
    assert with_n.ebqe[('u', 0)][0, 0] == 0.25 + 0.5 + 1.0
    plain = _flux(cls, lambda x, t: x[1] * t)
    plain.setDirichletValues({('u', 0): numpy.zeros((1, 1))})
    assert plain.ebqe[('u', 0)][0, 0] == 0.375


@pytest.mark.parametrize("cls", CLASSES)
def test_a_failing_function_is_reported_with_the_face_and_the_model(cls):
    def g(x, t, n=None):
        raise KeyError("wall function exchange not attached")
    nf = _flux(cls, g)
    with pytest.raises(NumericalFlux.DirichletValueError) as err:
        nf.setDirichletValues({('u', 0): numpy.zeros((1, 1))})
    msg = str(err.value)
    assert "twp_navier_stokes" in msg and "exterior face 0" in msg and "component 0" in msg and "flag 7" in msg
    assert "wall function exchange not attached" in msg
    assert isinstance(err.value.__cause__, KeyError)          # the first error, not the retry's
