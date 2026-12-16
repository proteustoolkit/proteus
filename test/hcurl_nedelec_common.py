"""Shared pieces of the Nedelec-above-order-0 tests (C8 round 11): meshes (optionally randomly perturbed), manufactured
fields, the curl-curl + mass element system, boundary dofs and error norms. Imported by pytest modules and by the
MPI helper scripts (which run with this directory on ``sys.path``)."""
import numpy as np

from proteus import FemTools, MeshTools, Quadrature

FAMILIES = ("n1", "n2_1", "n2_2")
# (L2 rate of the interpolant, L2 rate of its curl, matching H(div) space of the curl in 3D)
IDEAL = {"n1": (2.0, 2.0, "rt1m"), "n2_1": (2.0, 1.0, "rt0"), "n2_2": (3.0, 2.0, "bdm1")}


def make_mesh(nd, n, perturb=0.0, seed=3, layers=0, part=None, partition=True):
    """The unit square (n x n nodes) or cube (n^3), interior nodes moved by ``perturb`` times the grid size in a random
    direction (deterministic: the same on every rank), partitioned (``layers`` of overlap); returns the global mesh."""
    if nd == 2:
        m = MeshTools.TriangularMesh()
        m.generateTriangularMeshFromRectangularGrid(n, n, 1.0, 1.0)
    else:
        m = MeshTools.TetrahedralMesh()
        m.generateTetrahedralMeshFromRectangularGrid(n, n, n, 1.0, 1.0, 1.0)
    if perturb > 0.0:
        X = m.nodeArray
        h = 1.0 / (n - 1)
        interior = ((X[:, :nd] > 1.0e-12) & (X[:, :nd] < 1.0 - 1.0e-12)).all(axis=1)
        rs = np.random.RandomState(seed)
        shift = (2.0 * rs.rand(X.shape[0], nd) - 1.0) * perturb * h
        X[interior, :nd] += shift[interior]
    if partition:
        kw = {} if part is None else dict(parallelPartitioningType=part)
        m.partitionMesh(nLayersOfOverlap=layers, **kw)
    return m


def manufactured(nd):
    """u, f = curl curl u + u and curl u as functions of points (.., 3); u x n = 0 on the unit box."""
    import sympy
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


def reference_rule(nd, degree=8):
    quad = Quadrature.SimplexGaussQuadrature(nd, degree)
    return np.array([q[:nd] for q in quad.points]), np.array(quad.weights)


def physical_points(space, xi):
    """(nE, nQ, 3) physical points of the reference points xi (nQ, nd) on every element."""
    nd = space.nSpace_global
    X = np.asarray(space.mesh.nodeArray)
    en = np.asarray(space.mesh.elementNodesArray)
    J = space.elementJacobians()
    x = np.zeros((J.shape[0], len(xi), 3))
    x[:, :, :nd] = X[en[:, 0]][:, None, :nd] + np.einsum("eIi,qi->eqI", J, xi)
    return x


def element_system(space, f_ex, qdegree=8):
    """Element matrices of curl curl + mass (nE, dim, dim) and element load vectors (nE, dim) of f (global-frame basis)."""
    nd = space.nSpace_global
    xi, w = reference_rule(nd, qdegree)
    detJ = np.abs(np.linalg.det(space.elementJacobians()))
    phi = space.getVectorBasisValues(xi)                       # (nE, nQ, dim, nd)
    curls = space.getBasisCurls(xi)                            # (nE, nQ, dim) | (nE, nQ, dim, 3)
    M = np.einsum("q,e,eqid,eqjd->eij", w, detJ, phi, phi)
    K = (np.einsum("q,e,eqi,eqj->eij", w, detJ, curls, curls) if nd == 2
         else np.einsum("q,e,eqik,eqjk->eij", w, detJ, curls, curls))
    b = np.einsum("q,e,eqid,eqd->ei", w, detJ, phi, f_ex(physical_points(space, xi))[..., :nd])
    return K + M, b


def boundary_mask(dofMap, nd, tol=1.0e-12):
    """The dofs of the entities (edges, faces) on the boundary of the unit box: the entity centroid lies on a side."""
    mid = dofMap.dofPoints[:, :nd]
    return ((np.abs(mid) < tol) | (np.abs(mid - 1.0) < tol)).any(axis=1)


def errors(space, dof, u_ex, c_ex, owned_elements=None, qdegree=8):
    """Squared L2 errors of u and of curl u summed over the elements (all, or ``owned_elements``)."""
    nd = space.nSpace_global
    xi, w = reference_rule(nd, qdegree)
    detJ = np.abs(np.linalg.det(space.elementJacobians()))
    pts = physical_points(space, xi)
    uh = space.evaluate(dof, xi)
    ch = space.curl(dof, xi)
    eu = np.einsum("q,e,eqd->e", w, detJ, (uh - u_ex(pts)[..., :nd]) ** 2)
    ec = (np.einsum("q,e,eq->e", w, detJ, (ch - c_ex(pts)) ** 2) if nd == 2
          else np.einsum("q,e,eqk->e", w, detJ, (ch - c_ex(pts)) ** 2))
    if owned_elements is not None:
        eu, ec = eu[:owned_elements], ec[:owned_elements]
    return float(eu.sum()), float(ec.sum())


def jumps(space, dof, nd, ntry=4):
    """Largest jumps of the tangential and of the normal component across the interior faces, at random face points."""
    sub = space.mesh
    X = np.asarray(sub.nodeArray)
    en = np.asarray(sub.elementNodesArray)
    ebe = np.asarray(sub.elementBoundaryElementsArray)
    ebl = np.asarray(sub.elementBoundaryLocalElementBoundariesArray)
    fnodes = np.asarray(sub.elementBoundaryNodesArray).reshape(len(ebe), -1)[:, :nd]
    eb = np.asarray(sub.elementBoundariesArray)
    faces = np.where(ebe[:, 1] >= 0)[0]
    if nd == 2:
        t = X[fnodes[:, 1], :2] - X[fnodes[:, 0], :2]
        normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
    else:
        normal = np.cross(X[fnodes[:, 1]] - X[fnodes[:, 0]], X[fnodes[:, 2]] - X[fnodes[:, 0]])
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    wt = wn = 0.0
    for wk in np.random.RandomState(2).dirichlet(np.ones(nd), size=ntry):
        xf = np.einsum("k,fkc->fc", wk, X[fnodes])                       # a point on every face
        xs = np.zeros((en.shape[0], nd + 1, 3))
        xs[:] = xf[eb]                                                   # element e, local face l: the point of that face
        vals = space.evaluateAtPoints(dof, xs)                           # (nE, nd+1, nd)
        v0 = vals[ebe[faces, 0], ebl[faces, 0]]
        v1 = vals[ebe[faces, 1], ebl[faces, 1]]
        jump = v0 - v1
        jn = np.einsum("fd,fd->f", jump, normal[faces])
        wn = max(wn, float(np.abs(jn).max()))
        wt = max(wt, float(np.abs(jump - jn[:, None] * normal[faces]).max()))
    return wt, wn


def generic_dofs(dm, seed=0):
    """Dof values that are a function of the dof's identity (centroid and slot) only."""
    x = dm.dofPoints
    return (np.cos(3.0 * x[:, 0] + 1.0 + 2.0 * x[:, 1]) + 0.7 * np.sin(1.7 * x[:, 2] - x[:, 1] + 0.4 * x[:, 0])
            + 0.3 * dm.dofSlot * np.sin(5.0 * x[:, 0] + x[:, 1]))


