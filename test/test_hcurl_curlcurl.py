"""
A curl-curl + mass manufactured solution on the Nedelec space ``n0`` (C8 round 9), assembled here from the space's
basis, curls and dof map:  curl curl u + u = f in the unit square / cube, u x n = 0 on the boundary (the dofs of the
boundary edges are zero: the exact tangential trace is zero), f from the exact u by sympy.

Lowest order: the error of u in L2 and of curl u in L2 both converge at rate 1. Also checked: the discrete solution of
a problem whose solution is a gradient (curl curl u = 0): reproduced to solver precision.
"""
import numpy as np
import pytest

sympy = pytest.importorskip("sympy")
sparse = pytest.importorskip("scipy.sparse")
splinalg = pytest.importorskip("scipy.sparse.linalg")

from proteus import Comm, FemTools, MeshTools, Quadrature

Comm.init()


def _manufactured(nd):
    x, y, z = sympy.symbols("x y z")
    pi = sympy.pi
    if nd == 2:
        u = sympy.Matrix([sympy.sin(pi * y) * (1 + x ** 2), sympy.sin(pi * x) * (1 + y * x)])
        curl = lambda v: sympy.diff(v[1], x) - sympy.diff(v[0], y)
        rot = lambda s: sympy.Matrix([sympy.diff(s, y), -sympy.diff(s, x)])
        f = rot(curl(u)) + u
        fu = sympy.lambdify((x, y), list(u), "numpy")
        ff = sympy.lambdify((x, y), list(f), "numpy")
        fc = sympy.lambdify((x, y), curl(u), "numpy")
        return (lambda p: np.stack(np.broadcast_arrays(*fu(p[..., 0], p[..., 1])), axis=-1),
                lambda p: np.stack(np.broadcast_arrays(*ff(p[..., 0], p[..., 1])), axis=-1),
                lambda p: np.broadcast_to(fc(p[..., 0], p[..., 1]), p.shape[:-1]))
    u = sympy.Matrix([(1 + x ** 2) * sympy.sin(pi * y) * sympy.sin(pi * z),
                      (1 + y * z) * sympy.sin(pi * z) * sympy.sin(pi * x),
                      (2 + x * y) * sympy.sin(pi * x) * sympy.sin(pi * y)])
    cu = lambda v: sympy.Matrix([sympy.diff(v[2], y) - sympy.diff(v[1], z), sympy.diff(v[0], z) - sympy.diff(v[2], x),
                                 sympy.diff(v[1], x) - sympy.diff(v[0], y)])
    f = cu(cu(u)) + u
    fu = sympy.lambdify((x, y, z), list(u), "numpy")
    ff = sympy.lambdify((x, y, z), list(f), "numpy")
    fc = sympy.lambdify((x, y, z), list(cu(u)), "numpy")
    stack = lambda fn: (lambda p: np.stack(np.broadcast_arrays(*fn(p[..., 0], p[..., 1], p[..., 2])), axis=-1))
    return stack(fu), stack(ff), stack(fc)


def _mesh(nd, n):
    if nd == 2:
        m = MeshTools.TriangularMesh()
        m.generateTriangularMeshFromRectangularGrid(n, n, 1.0, 1.0)
    else:
        m = MeshTools.TetrahedralMesh()
        m.generateTetrahedralMeshFromRectangularGrid(n, n, n, 1.0, 1.0, 1.0)
    m.partitionMesh(nLayersOfOverlap=0)
    return m.subdomainMesh


def _assemble(space, nd, f_ex):
    """Matrix of curl curl + mass and the load vector of f (a function of the physical points (.., nd))."""
    dm = space.dofMap
    sub = space.mesh
    quad = Quadrature.SimplexGaussQuadrature(nd, 6)
    xi = np.array([q[:nd] for q in quad.points])
    w = np.array(quad.weights)
    J = space.elementJacobians()
    detJ = np.abs(np.linalg.det(J))
    phi = space.getVectorBasisValues(xi)                      # (nE, nQ, dim, nd)
    curls = space.getBasisCurls()                             # (nE, dim) or (nE, dim, 3)
    X = np.asarray(sub.nodeArray)
    en = np.asarray(sub.elementNodesArray)
    pts = X[en[:, 0]][:, None, :nd] + np.einsum("eIi,qi->eqI", J, xi)
    M = np.einsum("q,e,eqid,eqjd->eij", w, detJ, phi, phi)
    K = np.einsum("e,ei,ej->eij", detJ * w.sum(), curls, curls) if nd == 2 else np.einsum("e,eik,ejk->eij", detJ * w.sum(), curls, curls)
    b = np.einsum("q,e,eqid,eqd->ei", w, detJ, phi, f_ex(pts))
    l2g = dm.l2g
    nD = dm.nDOF
    A = sparse.coo_matrix(((K + M).ravel(), (np.repeat(l2g, l2g.shape[1], axis=1).ravel(), np.tile(l2g, (1, l2g.shape[1])).ravel())),
                          shape=(nD, nD)).tocsr()
    rhs = np.zeros(nD)
    np.add.at(rhs, l2g, b)
    mid = dm.dofPoints[:, :nd]
    boundary = ((np.abs(mid) < 1.0e-12) | (np.abs(mid - 1.0) < 1.0e-12)).any(axis=1)
    return A, rhs, boundary, xi, w, detJ, pts


def solve(nd, n):
    """Returns the L2 errors of u and of curl u, the number of dofs and of boundary dofs."""
    u_ex, f_ex, c_ex = _manufactured(nd)
    sub = _mesh(nd, n)
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, "n0")
    A, rhs, boundary, xi, w, detJ, pts = _assemble(space, nd, f_ex)
    nD = space.dofMap.nDOF
    free = np.where(~boundary)[0]
    dof = np.zeros(nD)
    dof[free] = splinalg.spsolve(A[free][:, free].tocsc(), rhs[free])
    uh = space.evaluate(dof, xi)
    err_u = np.einsum("q,e,eqd->", w, detJ, (uh - u_ex(pts)) ** 2) ** 0.5
    ch = space.curl(dof)
    if nd == 2:
        err_c = np.einsum("q,e,eq->", w, detJ, (ch[:, None] - c_ex(pts)) ** 2) ** 0.5
    else:
        err_c = np.einsum("q,e,eq->", w, detJ, ((ch[:, None, :] - c_ex(pts)) ** 2).sum(axis=-1)) ** 0.5
    return float(err_u), float(err_c), int(nD), int(boundary.sum())


@pytest.mark.parametrize("nd,sizes", [(2, (5, 9, 17, 33)), (3, (3, 5, 9, 17))])
def test_curl_curl_mms_rates(nd, sizes):
    res = [solve(nd, n) for n in sizes]
    rates = [(np.log2(a[0] / b[0]), np.log2(a[1] / b[1])) for a, b in zip(res[:-1], res[1:])]
    for ru, rc in rates[-2:]:                                  # the asymptotic range: the last two refinements
        assert abs(ru - 1.0) < 0.1, rates
        assert abs(rc - 1.0) < 0.1, rates
    assert res[-1][3] > 0 and res[-1][0] < res[0][0]
    print("curl-curl MMS", nd, res)


@pytest.mark.parametrize("nd", [2, 3])
def test_a_gradient_solution_is_reproduced_exactly(nd):
    """curl curl u + u = f with f = grad p, p linear: u = grad p lies in the space and has curl 0, so the
    Galerkin solution with the boundary dofs of grad p equals it to solver precision (and is the P1 gradient: exact
    sequence)."""
    sub = _mesh(nd, 5 if nd == 2 else 4)
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, "n0")
    X = np.asarray(sub.nodeArray)
    grad = np.array([0.7, -0.3, 1.1])[:nd]
    p = X[:, :nd] @ grad
    g = space.gradientDOFs(p)
    assert np.abs(space.curl(g)).max() < 1.0e-13
    A, rhs, boundary, xi, w, detJ, pts = _assemble(space, nd, lambda x: grad + 0.0 * x)
    free = np.where(~boundary)[0]
    dof = g.copy()
    # boundary dofs fixed to the gradient's: A_ff u_f = b_f - A_fb g_b
    b = rhs[free] - A[free][:, np.where(boundary)[0]] @ g[boundary]
    dof[free] = splinalg.spsolve(A[free][:, free].tocsc(), b)
    assert np.abs(dof - g).max() < 1.0e-10
    assert np.abs(space.evaluate(dof, xi) - grad).max() < 1.0e-10
