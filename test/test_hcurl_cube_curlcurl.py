"""
A curl-curl + mass manufactured solution on the Nedelec space ``n0`` of quadrilaterals and hexahedra (C8 round 10),
assembled here from the space's basis, curls and dof map with a tensor Gauss rule:
curl curl u + u = f in the unit square / cube, u x n = 0 on the boundary (the dofs of the boundary edges are zero), f
from the exact u by sympy (the solution of `test_hcurl_curlcurl.py`).

Meshes: the rectangular grid, a smoothly warped grid (cells asymptotically parallelograms, the boundary fixed) and a grid
whose interior nodes are displaced at random (cells are general multilinear quadrilaterals / hexahedra). Lowest order: the
L2 error of u converges at rate 1 on every mesh; the error of curl u at rate 1 on the grid and the warped grid, not on the
randomly perturbed one (the curl space is {c / det J} per cell on a quadrilateral, the limit round 8 found for the
divergence of RT0). A problem whose solution is the gradient of a trilinear function is reproduced to solver precision on
the distorted mesh (the exact sequence Q1 -> N0).
"""
import numpy as np
import pytest

sympy = pytest.importorskip("sympy")
sparse = pytest.importorskip("scipy.sparse")
splinalg = pytest.importorskip("scipy.sparse.linalg")

from proteus import Comm, FemTools, MeshTools
from test_hcurl_curlcurl import _manufactured

Comm.init()


def _tensor_gauss(nd, n=4):
    import itertools
    g, w = np.polynomial.legendre.leggauss(n)
    return (np.array(list(itertools.product(g, repeat=nd))),
            np.prod(np.array(list(itertools.product(w, repeat=nd))), axis=1))


def _mesh(nd, n, perturb, warp):
    if nd == 2:
        m = MeshTools.QuadrilateralMesh()
        m.generateQuadrilateralMeshFromRectangularGrid(n, n, 1.0, 1.0)
    else:
        m = MeshTools.HexahedralMesh()
        m.generateHexahedralMeshFromRectangularGrid(n, n, n, 1.0, 1.0, 1.0)
    X = m.nodeArray
    h = 1.0 / (n - 1)
    if perturb > 0.0:
        inside = np.all((X[:, :nd] > 1.0e-9) & (X[:, :nd] < 1.0 - 1.0e-9), axis=1)
        disp = np.random.RandomState(7).uniform(-1.0, 1.0, size=(X.shape[0], nd)) * perturb * h
        X[inside, :nd] += disp[inside]
    if warp > 0.0:
        X[:, :nd] += warp * np.prod(np.sin(np.pi * X[:, :nd]), axis=1)[:, None]
    m.partitionMesh(nLayersOfOverlap=0)
    return m.subdomainMesh


def _assemble(space, nd, f_ex):
    dm = space.dofMap
    xi, w = _tensor_gauss(nd)
    x, J = space.mapAt(xi)
    wdet = w[None, :] * np.abs(np.linalg.det(J))
    phi = space.getVectorBasisValues(xi)                       # (nE, nQ, dim, nd)
    curls = space.getBasisCurls(xi)                            # (nE, nQ, dim) or (nE, nQ, dim, 3)
    M = np.einsum("eq,eqid,eqjd->eij", wdet, phi, phi)
    K = np.einsum("eq,eqi,eqj->eij", wdet, curls, curls) if nd == 2 else np.einsum("eq,eqik,eqjk->eij", wdet, curls, curls)
    b = np.einsum("eq,eqid,eqd->ei", wdet, phi, f_ex(x[..., :nd] if False else x))
    l2g, nD = dm.l2g, dm.nDOF
    A = sparse.coo_matrix(((K + M).ravel(), (np.repeat(l2g, l2g.shape[1], axis=1).ravel(), np.tile(l2g, (1, l2g.shape[1])).ravel())),
                          shape=(nD, nD)).tocsr()
    rhs = np.zeros(nD)
    np.add.at(rhs, l2g, b)
    mid = dm.dofPoints[:, :nd]
    boundary = ((np.abs(mid) < 1.0e-12) | (np.abs(mid - 1.0) < 1.0e-12)).any(axis=1)
    return A, rhs, boundary, xi, wdet, x


def solve(nd, n, perturb=0.0, warp=0.0):
    u_ex, f_ex, c_ex = _manufactured(nd)
    sub = _mesh(nd, n, perturb, warp)
    space = FemTools.Hcurl_MultilinearOnCube(sub, nd, "n0")
    A, rhs, boundary, xi, wdet, x = _assemble(space, nd, f_ex)
    nD = space.dofMap.nDOF
    free = np.where(~boundary)[0]
    dof = np.zeros(nD)
    dof[free] = splinalg.spsolve(A[free][:, free].tocsc(), rhs[free])
    err_u = np.einsum("eq,eqd->", wdet, (space.evaluate(dof, xi) - u_ex(x)) ** 2) ** 0.5
    ch = space.curl(dof, xi)
    if nd == 2:
        err_c = np.einsum("eq,eq->", wdet, (ch - c_ex(x)) ** 2) ** 0.5
    else:
        err_c = np.einsum("eq,eq->", wdet, ((ch - c_ex(x)) ** 2).sum(axis=-1)) ** 0.5
    return float(err_u), float(err_c), int(nD), int(boundary.sum())


SIZES = {2: (5, 9, 17, 33), 3: (3, 5, 9, 17)}


@pytest.mark.parametrize("nd,perturb,warp", [(2, 0.0, 0.0), (2, 0.0, 0.08), (2, 0.3, 0.0),
                                             (3, 0.0, 0.0), (3, 0.0, 0.08), (3, 0.15, 0.0)])
def test_curl_curl_mms_rates(nd, perturb, warp):
    res = [solve(nd, n, perturb, warp) for n in SIZES[nd]]
    rates = [(np.log2(a[0] / b[0]), np.log2(a[1] / b[1])) for a, b in zip(res[:-1], res[1:])]
    print("curl-curl cube MMS", nd, perturb, warp, res, rates)
    ru = [r[0] for r in rates]
    if perturb == 0.0:       # affine or warped: u approaches rate 1 from above, curl u is at 1 throughout
        assert ru[-1] < ru[-2] and 0.95 < ru[-1] < 1.35, rates
        for _, rc in rates[-2:]:
            assert abs(rc - 1.0) < 0.1, rates
    else:                    # a randomly perturbed mesh: u converges (the meshes are not self-similar, the rate is noisy),
        assert all(res[k + 1][0] < res[k][0] for k in range(len(res) - 1)), res     # curl u is not approximated
        assert np.log2(res[0][0] / res[-1][0]) / (len(res) - 1) > 0.6, rates
        assert rates[-1][1] < 0.7 and res[-1][1] > 0.5 * res[-2][1], rates
    assert res[-1][3] > 0 and res[-1][0] < res[0][0]


@pytest.mark.parametrize("nd,perturb", [(2, 0.0), (2, 0.3), (3, 0.15)])
def test_a_gradient_solution_is_reproduced_exactly(nd, perturb):
    """curl curl u + u = f with f = grad p, p linear: u = grad p lies in the space (it is the gradient of the isoparametric
    Q1 interpolant of p, exact for a linear p on any cell) and has curl 0, so the Galerkin solution with the boundary dofs
    of grad p equals it to solver precision, on a distorted mesh as well."""
    sub = _mesh(nd, 5 if nd == 2 else 4, perturb, 0.0)
    space = FemTools.Hcurl_MultilinearOnCube(sub, nd, "n0")
    X = np.asarray(sub.nodeArray)
    p = 0.7 * X[:, 0] - 0.3 * X[:, 1] + (1.1 * X[:, 2] if nd == 3 else 0.0)
    g = space.gradientDOFs(p)
    grad = np.array([0.7, -0.3, 1.1])[:nd]
    xi, _ = _tensor_gauss(nd)
    assert np.abs(space.curl(g, xi)).max() < 1.0e-12
    A, rhs, boundary, xi, wdet, x = _assemble(space, nd, lambda y: np.broadcast_to(grad, y.shape[:-1] + (nd,)).copy())
    free = np.where(~boundary)[0]
    dof = g.copy()
    b = rhs[free] - A[free][:, np.where(boundary)[0]] @ g[boundary]
    dof[free] = splinalg.spsolve(A[free][:, free].tocsc(), b)
    assert np.abs(dof - g).max() < 1.0e-10
    assert np.abs(space.evaluate(dof, xi) - grad).max() < 1.0e-10
