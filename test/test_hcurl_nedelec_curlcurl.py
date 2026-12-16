"""
Curl-curl + mass manufactured solution on the Nedelec spaces above order 0 (C8 round 11), randomly perturbed triangle and
tetrahedron meshes: curl curl u + u = f, u x n = 0 on the boundary of the unit square / cube (the dofs on boundary edges and
faces are zero), assembled in ``hcurl_nedelec_common.element_system`` from the global-frame basis and curls, solved by
scipy (serial; ``test_hcurl_nedelec_parallel.py`` solves it through PETSc on 2 and 4 ranks and compares).

L2 rates of u and of curl u (n0, round 9: 1 and 1):  n1: 2, 2;  n2_1: 2, 1;  n2_2: 3, 2.
A solution that is a gradient (curl curl u = 0, u = grad p with p in P_{k+1}) is reproduced to solver precision.
"""
import numpy as np
import pytest

sparse = pytest.importorskip("scipy.sparse")
splinalg = pytest.importorskip("scipy.sparse.linalg")
pytest.importorskip("sympy")

from proteus import Comm
Comm.init()
from proteus import FemTools

import hcurl_nedelec_common as common


def solve(nd, family, n, perturb=0.2):
    u_ex, f_ex, c_ex = common.manufactured(nd)
    m = common.make_mesh(nd, n, perturb=perturb)
    sub = m.subdomainMesh
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, family)
    dm = space.dofMap
    Ae, be = common.element_system(space, f_ex)
    l2g = dm.l2g
    nD = dm.nDOF
    A = sparse.coo_matrix((Ae.ravel(), (np.repeat(l2g, l2g.shape[1], axis=1).ravel(), np.tile(l2g, (1, l2g.shape[1])).ravel())),
                          shape=(nD, nD)).tocsr()
    b = np.zeros(nD)
    np.add.at(b, l2g, be)
    boundary = common.boundary_mask(dm, nd)
    free = np.where(~boundary)[0]
    dof = np.zeros(nD)
    dof[free] = splinalg.spsolve(A[free][:, free].tocsc(), b[free])
    eu, ec = common.errors(space, dof, u_ex, c_ex)
    return eu ** 0.5, ec ** 0.5, nD


SIZES = {(2, "n1"): (5, 9, 17, 33), (2, "n2_1"): (5, 9, 17, 33), (2, "n2_2"): (5, 9, 17, 33),
         (3, "n1"): (3, 5, 9, 13), (3, "n2_1"): (3, 5, 9, 13), (3, "n2_2"): (3, 5, 7, 9)}
IDEAL = {"n1": (2.0, 2.0), "n2_1": (2.0, 1.0), "n2_2": (3.0, 2.0)}


@pytest.mark.parametrize("nd,family", sorted(SIZES))
def test_curl_curl_mms_rates_on_perturbed_meshes(nd, family):
    sizes = SIZES[nd, family]
    res = [solve(nd, family, n) for n in sizes]
    h = [1.0 / (n - 1) for n in sizes]
    ru = [np.log(a[0] / b[0]) / np.log(ha / hb) for a, b, ha, hb in zip(res[:-1], res[1:], h[:-1], h[1:])]
    rc = [np.log(a[1] / b[1]) / np.log(ha / hb) for a, b, ha, hb in zip(res[:-1], res[1:], h[:-1], h[1:])]
    print("curl-curl MMS", nd, family, "dofs", [r[2] for r in res], "u", np.round(ru, 2), "curl", np.round(rc, 2),
          "errors u", ["%.2e" % r[0] for r in res], "curl", ["%.2e" % r[1] for r in res])
    iu, ic = IDEAL[family]
    assert abs(ru[-1] - iu) < 0.25, (ru, rc)
    assert abs(rc[-1] - ic) < 0.25, (ru, rc)


@pytest.mark.parametrize("nd,family", [(2, "n1"), (2, "n2_2"), (3, "n1"), (3, "n2_1"), (3, "n2_2")])
def test_a_gradient_solution_is_reproduced_exactly(nd, family):
    """f = grad p with p in P_{k+1}... u = grad p solves curl curl u + u = f with f = u: the Galerkin solution with the
    boundary dofs of grad p equals it (grad P_{k+1} is in the space and curl grad = 0)."""
    from test_hcurl_nedelec import _poly_gradient
    m = common.make_mesh(nd, 4 if nd == 3 else 6, perturb=0.2)
    sub = m.subdomainMesh
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, family)
    dm = space.dofMap
    k = space.referenceFiniteElement.localFunctionSpace.space.degree
    _, g = _poly_gradient(nd, k + 1, seed=4)
    Ae, be = common.element_system(space, lambda x: g(x))
    l2g = dm.l2g
    nD = dm.nDOF
    A = sparse.coo_matrix((Ae.ravel(), (np.repeat(l2g, l2g.shape[1], axis=1).ravel(), np.tile(l2g, (1, l2g.shape[1])).ravel())),
                          shape=(nD, nD)).tocsr()
    b = np.zeros(nD)
    np.add.at(b, l2g, be)
    exact = space.interpolate(g)
    boundary = common.boundary_mask(dm, nd)
    free = np.where(~boundary)[0]
    dof = exact.copy()
    rhs = b[free] - A[free][:, np.where(boundary)[0]] @ exact[boundary]
    dof[free] = splinalg.spsolve(A[free][:, free].tocsc(), rhs)
    assert np.abs(dof - exact).max() < 1.0e-9
