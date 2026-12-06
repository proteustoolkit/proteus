"""
Driver of test_hcurl_cube.py: the lowest-order Nedelec space on general (multilinear) quadrilaterals and hexahedra,
`FemTools.Hcurl_MultilinearOnCube` / `EdgeDOFMap` (C8 round 10). Run serially or with ``mpiexec -n 2``.

Environment: SHAPE (quad|hex), PART_TYPE (node|element), PERTURB (the amplitude, in cell sizes, of the random
displacement of the interior nodes of the rectangular grid; 0 = the grid itself), WARP (smooth deformation of the grid),
SHEAR (1: an affine shear of the grid), OUT (directory), RATES (1: interpolation and projection errors on this mesh and
the meshes with 2x and 4x the intervals, serial only).

Per rank (JSON): the tangential and normal jumps of the field with generic dofs across the faces shared by two elements
(with the orientation rule and, as a negative control, without), the dof count, the exact-sequence residuals, the
dof table for the serial-vs-parallel comparison; serially the rates.
"""
import itertools
import json
import os

from proteus import Comm
comm = Comm.init()

import numpy as np
from proteus import CubeSpaces, FemTools, HdivSpaces, MeshTools

shape = os.environ.get("SHAPE", "quad")
part = {"element": MeshTools.MeshParallelPartitioningTypes.element,
        "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
amp = float(os.environ.get("PERTURB", "0.3"))
warp = float(os.environ.get("WARP", "0"))
shear = os.environ.get("SHEAR", "0") == "1"
out = os.environ.get("OUT", ".")
rank = comm.rank()
nd = {"quad": 2, "hex": 3}[shape]
SHEAR = np.array([[1.0, 0.3, 0.1], [0.2, 0.9, 0.15], [0.05, 0.1, 1.1]])[:nd, :nd]
corners = 2.0 * np.array(CubeSpaces.CORNERS[nd], dtype=float) - 1.0


def make_mesh(refine=1):
    if shape == "hex":
        n, L = (3 * refine + 1,) * 3, (1.0, 0.8, 1.2)
        m = MeshTools.HexahedralMesh()
        m.generateHexahedralMeshFromRectangularGrid(*n, *L)
    else:
        n, L = (6 * refine + 1, 5 * refine + 1), (1.0, 0.8)
        m = MeshTools.QuadrilateralMesh()
        m.generateQuadrilateralMeshFromRectangularGrid(*n, *L)
    X = m.nodeArray
    if amp > 0.0:
        h = np.array(L) / (np.array(n) - 1)
        inside = np.all((X[:, :nd] > 1.0e-9) & (X[:, :nd] < np.array(L) - 1.0e-9), axis=1)
        disp = np.random.RandomState(7).uniform(-1.0, 1.0, size=(X.shape[0], nd)) * amp * h
        X[inside, :nd] += disp[inside]
    if warp > 0.0:
        bump = np.prod(np.sin(np.pi * X[:, :nd] / np.array(L)), axis=1)
        X[:, :nd] += warp * bump[:, None] * np.array(L)
    if shear:
        X[:, :nd] = X[:, :nd] @ SHEAR.T
    m.partitionMesh(nLayersOfOverlap=1, parallelPartitioningType=part)
    return m


def pointwise_map(P, xi):
    """x (n, 3) and J (n, nd, nd) of element k at its own reference point xi[k] (P (n, 2^nd, 3))."""
    line = 0.5 * (1.0 + corners[None, :, :] * xi[:, None, :])
    N = np.prod(line, axis=2)
    dN = np.stack([0.5 * corners[None, :, i] * (np.prod(np.delete(line, i, axis=2), axis=2) if nd > 1 else 1.0)
                   for i in range(nd)], axis=2)
    return np.einsum("nv,nvc->nc", N, P), np.einsum("nvi,nvI->nIi", dN, P[:, :, :nd])


def invert(P, x):
    xi = np.zeros((P.shape[0], nd))
    for _ in range(30):
        xk, J = pointwise_map(P, xi)
        xi = xi + np.linalg.solve(J, (x[:, :nd] - xk[:, :nd])[:, :, None])[:, :, 0]
    assert np.abs(pointwise_map(P, xi)[0][:, :nd] - x[:, :nd]).max() < 1.0e-12
    return xi


def evaluate(space, dm, dof, elements, x, sub):
    """The field with dofs ``dof`` at physical points x (n, 3), one per element of ``elements`` (the covariant map)."""
    P = np.asarray(sub.nodeArray)[np.asarray(sub.elementNodesArray)[elements]]
    xi = invert(P, x)
    lfs = space.referenceFiniteElement.localFunctionSpace
    _, J = pointwise_map(P, xi)
    ref = np.array([lfs.tabulate(xi[k:k + 1]).values[0] for k in range(len(xi))])
    Jit = np.linalg.inv(J).transpose(0, 2, 1)
    phys = np.einsum("nIi,nki->nkI", Jit, ref)
    return np.einsum("nkI,nk->nI", phys, dm.sign[elements] * dof[dm.l2g[elements]])


def face_jumps(space, dm, dof, sub):
    """Largest jumps of the tangential and of the normal component of the field with dofs ``dof`` across the faces
    (edges in 2D) shared by two elements, at random points of the faces taken from the map of the first element."""
    ebe = np.asarray(sub.elementBoundaryElementsArray)
    faces = np.where(ebe[:, 1] >= 0)[0]
    e0 = ebe[faces, 0]
    face_of = np.zeros(len(faces), dtype=int)
    en = np.asarray(sub.elementNodesArray)
    ebn = np.asarray(sub.elementBoundaryNodesArray)
    for f, F in enumerate(CubeSpaces.FACES[nd]):
        match = np.all(np.sort(en[e0][:, list(F)], axis=1) == np.sort(ebn[faces][:, :len(F)], axis=1), axis=1)
        face_of[match] = f
    axis = np.array([CubeSpaces.FACE_PLANE[nd][f][0] for f in face_of])
    side = np.array([1.0 if CubeSpaces.FACE_PLANE[nd][f][1] == 1 else -1.0 for f in face_of])
    P0 = np.asarray(sub.nodeArray)[en[e0]]
    worst_n = worst_t = 0.0
    rs = np.random.RandomState(2)
    for _ in range(4):
        xi = rs.uniform(-0.95, 0.95, size=(len(faces), nd))
        xi[np.arange(len(faces)), axis] = side
        x, J = pointwise_map(P0, xi)
        nhat = np.zeros((len(faces), nd))
        nhat[np.arange(len(faces)), axis] = side
        normal = np.einsum("fIi,fi->fI", np.linalg.inv(J).transpose(0, 2, 1), nhat)
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        vals = [evaluate(space, dm, dof, ebe[faces, sd], x, sub) for sd in (0, 1)]
        jump = vals[0] - vals[1]
        jn = np.einsum("fd,fd->f", jump, normal)
        worst_n = max(worst_n, float(np.abs(jn).max()))
        worst_t = max(worst_t, float(np.abs(jump - jn[:, None] * normal).max()))
    return worst_t, worst_n, int(len(faces))


def smooth_field(x):
    k = 2.0
    return np.stack([np.sin(k * x[..., i] + 0.3 * i) * np.cos(k * x[..., (i + 1) % nd] - 0.2) for i in range(nd)], axis=-1)


def smooth_curl(x):
    k = 2.0
    D = np.zeros(x.shape[:-1] + (nd, nd))                  # D[..., i, j] = d_j v_i
    for i in range(nd):
        D[..., i, i] = k * np.cos(k * x[..., i] + 0.3 * i) * np.cos(k * x[..., (i + 1) % nd] - 0.2)
        D[..., i, (i + 1) % nd] = -k * np.sin(k * x[..., i] + 0.3 * i) * np.sin(k * x[..., (i + 1) % nd] - 0.2)
    if nd == 2:
        return D[..., 1, 0] - D[..., 0, 1]
    return np.stack([D[..., 2, 1] - D[..., 1, 2], D[..., 0, 2] - D[..., 2, 0], D[..., 1, 0] - D[..., 0, 1]], axis=-1)


def quadrature_rule():
    g, w = np.polynomial.legendre.leggauss(6)
    return (np.array(list(itertools.product(g, repeat=nd))), np.prod(np.array(list(itertools.product(w, repeat=nd))), axis=1))


def errors(m, field, curlfield):
    """L2 errors of the interpolant, of its curl and of the L2 projection (and its curl); serial."""
    import scipy.sparse as sparse
    import scipy.sparse.linalg as splinalg
    space = FemTools.Hcurl_MultilinearOnCube(m.subdomainMesh, nd, "n0")
    xi, w = quadrature_rule()
    x, J = space.mapAt(xi)
    wdet = w[None, :] * np.abs(np.linalg.det(J))
    dof = space.interpolate(field)
    e_i = np.einsum("eq,eqd->", wdet, (space.evaluate(dof, xi) - field(x)) ** 2) ** 0.5
    c_i = np.einsum("eq,eq->", wdet, (np.reshape(space.curl(dof, xi) - curlfield(x), wdet.shape + (-1,)) ** 2).sum(-1)) ** 0.5
    phi = space.getVectorBasisValues(xi)
    Me = np.einsum("eq,eqid,eqjd->eij", wdet, phi, phi)
    be = np.einsum("eq,eqid,eqd->ei", wdet, phi, field(x))
    l2g, n = space.dofMap.l2g, space.dofMap.nDOF
    M = sparse.coo_matrix((Me.ravel(), (np.repeat(l2g, l2g.shape[1], axis=1).ravel(), np.tile(l2g, (1, l2g.shape[1])).ravel())), shape=(n, n)).tocsc()
    b = np.zeros(n)
    np.add.at(b, l2g, be)
    pdof = splinalg.spsolve(M, b)
    e_p = np.einsum("eq,eqd->", wdet, (space.evaluate(pdof, xi) - field(x)) ** 2) ** 0.5
    c_p = np.einsum("eq,eq->", wdet, (np.reshape(space.curl(pdof, xi) - curlfield(x), wdet.shape + (-1,)) ** 2).sum(-1)) ** 0.5
    # the best approximation of curl f by the physical curl space of the cell (2D: c / det J) is a floor for the curl error
    floor = float("nan")
    if nd == 2:
        inv = 1.0 / np.linalg.det(J)
        g = curlfield(x)
        c = np.einsum("eq,eq->e", wdet, g * inv) / np.einsum("eq,eq->e", wdet, inv * inv)
        floor = float(np.einsum("eq,eq->", wdet, (g - c[:, None] * inv) ** 2) ** 0.5)
    return dict(L2=float(e_i), curl=float(c_i), proj_L2=float(e_p), proj_curl=float(c_p), curl_best=floor)


def sequence_residuals(sub, space, seed=3):
    """The exact sequence Q1 -> N0 -> (RT0 in 3D) -> (Q0 / the divergence) on this subdomain mesh, pairwise.

    * curl(grad u) = 0 pointwise, and the field of the dofs of grad u is the gradient of the isoparametric Q1 function
      J^{-T} grad_xi u(xi) at the same points;
    * the face fluxes of curl w (Stokes: the circulations around the face) are the dofs of an RT0 field of
      `Hdiv_MultilinearOnCube` that agrees from both sides of every face and whose pointwise values are the curl of
      w (3D); in 2D the integral of the curl over an element is the circulation around it;
    * the divergence of that RT0 field is zero (div curl = 0).
    """
    r = {}
    rs = np.random.RandomState(seed)
    en = np.asarray(sub.elementNodesArray)
    X = np.asarray(sub.nodeArray)
    xi = rs.uniform(-1, 1, size=(9, nd))
    # Q1 -> N0: curl grad = 0; and grad of the isoparametric function
    u = np.cos(1.3 * X[:, 0] + 0.2) + 0.5 * np.sin(2.1 * X[:, 1] - 0.4) + (0.3 * X[:, 2] ** 2 if nd == 3 else 0.0) + 0.1 * X[:, 0] * X[:, 1]
    gdof = space.gradientDOFs(u)
    r["curl_grad"] = float(np.abs(space.curl(gdof, xi)).max())
    _, dU = HdivSpaces.cube_map(u[en][:, :, None], xi)                 # (nE,nQ,1,nd): d u / d xi
    _, J = space.mapAt(xi)
    grad = np.einsum("eqiI,eqi->eqI", np.linalg.inv(J), dU[:, :, 0, :])
    r["grad_is_gradient"] = float(np.abs(space.evaluate(gdof, xi) - grad).max())
    r["grad_scale"] = float(np.abs(grad).max())
    # N0 -> RT0 by Stokes, from random dofs
    w = rs.standard_normal(space.dofMap.nDOF)
    dm = space.dofMap
    circ = dm.sign * w[dm.l2g]                                         # (nE, dim): along the local edges
    lfs = space.referenceFiniteElement.localFunctionSpace.space
    edgeIndex = {frozenset(e): k for k, e in enumerate(lfs.edges)}
    if nd == 2:
        _, Jc = HdivSpaces.cube_map(X[en], corners)
        orient = np.sign(np.linalg.det(Jc)[:, 0])                      # counter-clockwise in the physical plane
        loop = np.zeros(len(en))
        for k in range(4):
            a, b = CubeSpaces.EDGES[2][k]                              # the edges of the square run counter-clockwise
            loop += circ[:, k]
        # the unit-circulation of the local edges (a->b) around the square (counter-clockwise in the reference)
        quad = quadrature_rule()
        xq, wq = quad
        _, Jq = space.mapAt(xq)
        wdetsigned = wq[None, :] * np.linalg.det(Jq)
        integral = np.einsum("eq,eq->e", wdetsigned, space.curl(w, xq))
        r["stokes_2d"] = float(np.abs(integral - orient * orient * loop * 1.0).max()) if False else float(np.abs(integral - loop).max())
        return r
    hdiv = FemTools.Hdiv_MultilinearOnCube(sub, 3, "rt0")
    hm = hdiv.dofMap
    normals, _ = FemTools.cubeFaceCentreGeometry(X, en, 3, hdiv.referenceFiniteElement.localFunctionSpace.space)
    nF = hm.nDOF
    first = np.full(nF, np.nan)
    worst = 0.0
    G = np.zeros(nF)
    seen = np.zeros(nF, dtype=bool)
    for f, F in enumerate(CubeSpaces.FACES[3]):
        P = X[en[:, list(F)]]                                          # (nE,4,3): cyclic
        handed = np.sign(np.einsum("ec,ec->e", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), normals[:, f, :]))
        flux = np.zeros(len(en))
        for i in range(4):
            a, b = F[i], F[(i + 1) % 4]
            k = edgeIndex[frozenset((a, b))]
            along = 1.0 if tuple(CubeSpaces.EDGES[3][k]) == (a, b) else -1.0
            flux += along * circ[:, k]
        g = hm.sign[:, f] * handed * flux                              # the dof of the face along its global normal
        idx = hm.l2g[:, f]
        for e in range(len(en)):
            if seen[idx[e]]:
                worst = max(worst, abs(G[idx[e]] - g[e]))
            else:
                G[idx[e]], seen[idx[e]] = g[e], True
    r["stokes_face_agreement"] = float(worst)
    r["stokes_scale"] = float(np.abs(G).max())
    r["curl_is_rt0"] = float(np.abs(space.curl(w, xi) - hdiv.evaluate(G, xi)).max())
    r["div_curl"] = float(np.abs(hdiv.divergence(G, xi)).max())
    r["curl_scale"] = float(np.abs(space.curl(w, xi)).max())
    return r


mesh = make_mesh()
sub = mesh.subdomainMesh
tag = "%s_%g_%g_%d" % (shape, amp, warp, int(shear))
space = FemTools.Hcurl_MultilinearOnCube(sub, nd, "n0")
dm = space.dofMap
res = dict(rank=rank, shape=shape, perturb=amp, nDOF=int(dm.nDOF), nAll=int(dm.nDOF_all_processes),
           nOwned=int(dm.nDOF_subdomain_owned), defect=float(dm.conformityDefect), space_class=type(space).__name__,
           max_dof_neighbors=int(dm.max_dof_neighbors))
x, t = dm.dofPoints, dm.edgeTangents
generic = np.cos(3.0 * x[:, 0] + 1.0 + 2.0 * t[:, 1]) + 0.7 * np.sin(1.7 * t[:, nd - 1] - x[:, 1] + 0.4 * t[:, 0] + x[:, nd - 1])
res["tangential_jump"], res["normal_jump"], res["nFaces2"] = face_jumps(space, dm, generic, sub)
bad = FemTools.EdgeDOFMap(sub, space.referenceFiniteElement.localFunctionSpace, nd, orient=False)
x, t = bad.dofPoints, bad.edgeTangents
generic_bad = np.cos(3.0 * x[:, 0] + 1.0 + 2.0 * t[:, 1]) + 0.7 * np.sin(1.7 * t[:, nd - 1] - x[:, 1] + 0.4 * t[:, 0] + x[:, nd - 1])
res["tangential_jump_unoriented"] = face_jumps(space, bad, generic_bad, sub)[0]
res["negative_signs"] = int((dm.sign < 0).sum())
detc = np.linalg.det(space.mapAt(corners)[1])
res["min_detJ_over_max"] = float(np.abs(detc).min() / np.abs(detc).max())
dof = space.interpolate(smooth_field)
used = np.zeros(dm.nDOF, dtype=bool)
used[np.unique(dm.l2g)] = True
s2g = np.asarray(dm.subdomain2global)
key = np.hstack([dm.dofPoints, dm.edgeTangents, np.zeros((dm.nDOF, 1))])
np.savez(os.path.join(out, "table_%s_r%d.npz" % (tag, rank)), s2g=s2g[used], x=key[used], dof=dof[used], nOwned=dm.nDOF_subdomain_owned)
# a constant field is interpolated exactly on a parallelogram / parallelepiped (the affine case); measured otherwise
cst = lambda y: np.broadcast_to(np.array([0.4, -0.7, 0.9])[:nd], y.shape[:-1] + (nd,)).copy()
dc = space.interpolate(cst)
xi_s = np.random.RandomState(5).uniform(-1.0, 1.0, size=(8, nd))
xs, _ = space.mapAt(xi_s)
res["constant_field_error"] = float(np.abs(space.evaluate(dc, xi_s) - cst(xs)).max())
# the curl of the interpolant against a finite-difference curl of the physical function (any element)
res["curl_fd"] = None
h = 1.0e-5
xi_p = np.random.RandomState(8).uniform(-0.8, 0.8, size=(6, nd))
d_ = np.random.RandomState(9).standard_normal(dm.nDOF)
_, Jp = space.mapAt(xi_p)
xp, _ = space.mapAt(xi_p)
def phys_field(xphys):   # the field of the dofs d_ at physical points (one per element and point), via Newton inversion per element
    P = np.asarray(sub.nodeArray)[np.asarray(sub.elementNodesArray)]
    return np.stack([evaluate(space, dm, d_, np.arange(len(P)), xphys[:, q, :], sub) for q in range(xphys.shape[1])], axis=1)
fd = np.zeros(xp.shape[:2] + ((1,) if nd == 2 else (3,)))
Dm = np.zeros(xp.shape[:2] + (nd, nd))
for j in range(nd):
    e = np.zeros(3); e[j] = h
    Dm[..., :, j] = (phys_field(xp + e) - phys_field(xp - e)) / (2 * h)
if nd == 2:
    fd[..., 0] = Dm[..., 1, 0] - Dm[..., 0, 1]
else:
    fd = np.stack([Dm[..., 2, 1] - Dm[..., 1, 2], Dm[..., 0, 2] - Dm[..., 2, 0], Dm[..., 1, 0] - Dm[..., 0, 1]], axis=-1)
cu = space.curl(d_, xi_p)
res["curl_fd"] = float(np.abs(np.reshape(cu, fd.shape) - fd).max())
res["curl_scale_fd"] = float(np.abs(fd).max())
res.update(sequence_residuals(sub, space))
if amp == 0.0 and warp == 0.0:      # an affine mesh: constant J^{-T} (the simplex rule of the Piola map), same basis
    lfs = space.referenceFiniteElement.localFunctionSpace
    J, _c = FemTools.cubeElementJacobians(np.asarray(sub.nodeArray), np.asarray(sub.elementNodesArray), nd)
    const = np.einsum("eiI,qni->eqnI", np.linalg.inv(J), lfs.tabulate(xi_s).values) * dm.sign[:, None, :, None]
    res["affine_values"] = float(np.abs(const - space.getVectorBasisValues(xi_s)).max())
    cc = lfs.space.physical_curl(*[np.broadcast_to(J[:, None], (J.shape[0], len(xi_s), nd, nd)), lfs.tabulate(xi_s).grads])
    cc = (dm.sign[:, None, :, None] * cc) if nd == 3 else dm.sign[:, None, :] * cc[..., 0]
    res["affine_curls"] = float(np.abs(cc - space.getBasisCurls(xi_s)).max())
with open(os.path.join(out, "result_%s_r%d.json" % (tag, rank)), "w") as fh:
    json.dump(res, fh)
if os.environ.get("RATES") == "1" and comm.size() == 1:
    levels = [errors(mesh, smooth_field, smooth_curl), errors(make_mesh(2), smooth_field, smooth_curl),
              errors(make_mesh(4), smooth_field, smooth_curl)]
    keys = ("L2", "curl", "proj_L2", "proj_curl")
    rates = [{k: float(np.log2(a[k] / b[k])) for k in keys} for a, b in zip(levels[:-1], levels[1:])]
    print("RATES " + json.dumps(dict(shape=shape, perturb=amp, warp=warp, errors=levels, rates=rates)), flush=True)
