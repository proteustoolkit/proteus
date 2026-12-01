"""
Driver of test_hdiv_multilinear.py: RT0 on general (multilinear) quadrilaterals and hexahedra,
`FemTools.Hdiv_MultilinearOnCube` / `MultilinearCubeFaceDOFMap` (C8 round 8). Run serially or with ``mpiexec -n 2``.

Environment: SHAPE (quad|hex), PART_TYPE (node|element), PERTURB (the amplitude, in cell sizes, of the random
displacement of the interior nodes of the rectangular grid; 0 = the grid itself), SHEAR (1: apply an affine shear to
the grid, as `hdiv_dofmap_mpi.py`), OUT (directory), RATES (1: interpolation and projection errors on this mesh and
the mesh with twice the intervals, serial only).

Per rank (JSON): the normal and tangential jumps of the field with generic dofs across the faces shared by two
elements (with the sign rule and, as a negative control, without), the dof count, the dof table for the
serial-vs-parallel comparison; serially the rates.
"""
import itertools
import json
import os

from proteus import Comm
comm = Comm.init()

import numpy as np
from proteus import FemTools, HdivSpaces, MeshTools, Quadrature

shape = os.environ.get("SHAPE", "quad")
part = {"element": MeshTools.MeshParallelPartitioningTypes.element,
        "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
amp = float(os.environ.get("PERTURB", "0.3"))
warp = float(os.environ.get("WARP", "0"))          # smooth deformation of the grid (cells asymptotically parallelograms)
shear = os.environ.get("SHEAR", "0") == "1"
out = os.environ.get("OUT", ".")
rank = comm.rank()
nd = {"quad": 2, "hex": 3}[shape]
SHEAR = np.array([[1.0, 0.3, 0.1], [0.2, 0.9, 0.15], [0.05, 0.1, 1.1]])[:nd, :nd]
corners = 2.0 * np.array(__import__("proteus.CubeSpaces", fromlist=["CORNERS"]).CORNERS[nd], dtype=float) - 1.0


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
    if warp > 0.0:      # u = warp * prod_i sin(pi x_i / L_i) (1, 1, 1): zero on the boundary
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
    """xi with x(xi) = x for each element k (Newton)."""
    xi = np.zeros((P.shape[0], nd))
    for _ in range(30):
        xk, J = pointwise_map(P, xi)
        xi = xi + np.linalg.solve(J, (x[:, :nd] - xk[:, :nd])[:, :, None])[:, :, 0]
    assert np.abs(pointwise_map(P, xi)[0][:, :nd] - x[:, :nd]).max() < 1.0e-12
    return xi


def evaluate(space, dm, dof, elements, x, sub):
    """The field with dofs ``dof`` at physical points x (n, 3), one per element of ``elements``."""
    P = np.asarray(sub.nodeArray)[np.asarray(sub.elementNodesArray)[elements]]
    xi = invert(P, x)
    lfs = space.referenceFiniteElement.localFunctionSpace
    _, J = pointwise_map(P, xi)
    ref = np.array([lfs.tabulate(xi[k:k + 1]).values[0] for k in range(len(xi))])
    phys = np.einsum("nIi,nki->nkI", J, ref) / np.abs(np.linalg.det(J))[:, None, None]
    return np.einsum("nkI,nk->nI", phys, dm.sign[elements] * dof[dm.l2g[elements]])


def face_jumps(space, dm, dof, sub):
    """Largest jumps of the normal (along the unit normal at the point of the face) and of the tangential
    component of the field with dofs ``dof`` across the faces shared by two elements, at random points of the faces
    taken from the map of the first element."""
    ebe = np.asarray(sub.elementBoundaryElementsArray)
    faces = np.where(ebe[:, 1] >= 0)[0]
    e0 = ebe[faces, 0]
    f0 = np.argmax(dm.elementFaces[e0] == faces[:, None], axis=1)
    from proteus import CubeSpaces
    axis = np.array([CubeSpaces.FACE_PLANE[nd][f][0] for f in f0])
    side = np.array([1.0 if CubeSpaces.FACE_PLANE[nd][f][1] == 1 else -1.0 for f in f0])
    P0 = np.asarray(sub.nodeArray)[np.asarray(sub.elementNodesArray)[e0]]
    worst_n = worst_t = 0.0
    rs = np.random.RandomState(2)
    for _ in range(4):
        xi = rs.uniform(-0.95, 0.95, size=(len(faces), nd))
        xi[np.arange(len(faces)), axis] = side
        x, J = pointwise_map(P0, xi)
        nhat = np.zeros((len(faces), nd))
        nhat[np.arange(len(faces)), axis] = side
        normal = np.einsum("fIi,fi->fI", np.linalg.inv(J).transpose(0, 2, 1), nhat) * np.abs(np.linalg.det(J))[:, None]
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        vals = [evaluate(space, dm, dof, ebe[faces, sd], x, sub) for sd in (0, 1)]
        jump = vals[0] - vals[1]
        jn = np.einsum("fd,fd->f", jump, normal)
        worst_n = max(worst_n, float(np.abs(jn).max()))
        worst_t = max(worst_t, float(np.abs(jump - jn[:, None] * normal).max()))
    return worst_n, worst_t, int(len(faces))


def smooth_field(x):
    k = 2.0
    return np.stack([np.sin(k * x[..., i] + 0.3 * i) * np.cos(k * x[..., (i + 1) % nd] - 0.2) for i in range(nd)], axis=-1)


def smooth_div(x):
    k = 2.0
    return sum(k * np.cos(k * x[..., i] + 0.3 * i) * np.cos(k * x[..., (i + 1) % nd] - 0.2) for i in range(nd))


def quadrature_rule():
    g, w = np.polynomial.legendre.leggauss(6)
    return (np.array(list(itertools.product(g, repeat=nd))), np.prod(np.array(list(itertools.product(w, repeat=nd))), axis=1))


def errors(m, field, divfield):
    """L2 errors of the interpolant, of its divergence and of the L2 projection (and its divergence); serial."""
    import scipy.sparse as sparse
    import scipy.sparse.linalg as splinalg
    space = FemTools.Hdiv_MultilinearOnCube(m.subdomainMesh, nd, "rt0")
    xi, w = quadrature_rule()
    x, J = space.mapAt(xi)
    wdet = w[None, :] * np.abs(np.linalg.det(J))               # (nE, nQ)
    dof = space.interpolate(field)
    e_i = np.einsum("eq,eqd->", wdet, (space.evaluate(dof, xi) - field(x)) ** 2) ** 0.5
    d_i = np.einsum("eq,eq->", wdet, (space.divergence(dof, xi) - divfield(x)) ** 2) ** 0.5
    phi = space.getVectorBasisValues(xi)
    Me = np.einsum("eq,eqid,eqjd->eij", wdet, phi, phi)
    be = np.einsum("eq,eqid,eqd->ei", wdet, phi, field(x))
    l2g, n = space.dofMap.l2g, space.dofMap.nDOF
    M = sparse.coo_matrix((Me.ravel(), (np.repeat(l2g, l2g.shape[1], axis=1).ravel(), np.tile(l2g, (1, l2g.shape[1])).ravel())), shape=(n, n)).tocsc()
    b = np.zeros(n)
    np.add.at(b, l2g, be)
    pdof = splinalg.spsolve(M, b)
    e_p = np.einsum("eq,eqd->", wdet, (space.evaluate(pdof, xi) - field(x)) ** 2) ** 0.5
    d_p = np.einsum("eq,eq->", wdet, (space.divergence(pdof, xi) - divfield(x)) ** 2) ** 0.5
    # commuting: int_K div(I f) = int_K div f for every element, relative to int_K |div f|
    el = np.einsum("eq,eq->e", wdet, space.divergence(dof, xi) - divfield(x))
    scale = np.einsum("eq,eq->e", wdet, np.abs(divfield(x)))
    # the best approximation of div f by c / |det J| on every element (the divergence space is {c / |det J|}):
    # a floor for the divergence error that does not shrink unless det J is nearly constant on the elements
    inv = 1.0 / np.abs(np.linalg.det(J))
    g = divfield(x)
    c = np.einsum("eq,eq->e", wdet, g * inv) / np.einsum("eq,eq->e", wdet, inv * inv)
    floor = np.einsum("eq,eq->", wdet, (g - c[:, None] * inv) ** 2) ** 0.5
    return dict(L2=float(e_i), div=float(d_i), proj_L2=float(e_p), proj_div=float(d_p), div_best=float(floor),
                commute=float((np.abs(el) / scale).max()))


mesh = make_mesh()
sub = mesh.subdomainMesh
tag = "%s_%g_%g_%d" % (shape, amp, warp, int(shear))
space = FemTools.Hdiv_MultilinearOnCube(sub, nd, "rt0")
dm = space.dofMap
nodeNumbering = np.asarray(mesh.nodeNumbering_subdomain2global)
res = dict(rank=rank, shape=shape, perturb=amp, nDOF=int(dm.nDOF), nAll=int(dm.nDOF_all_processes),
           nOwned=int(dm.nDOF_subdomain_owned), defect=float(dm.conformityDefect), space_class=type(space).__name__)
x, c = dm.dofPoints, dm.dofFaceCentroids
generic = (np.cos(3.0 * x[:, 0] + 1.0 + 2.0 * c[:, 1]) + 0.7 * np.sin(1.7 * c[:, 2] - x[:, 1] + 0.4 * c[:, 0]))
res["normal_jump"], res["tangential_jump"], res["nFaces2"] = face_jumps(space, dm, generic, sub)
bad = FemTools.MultilinearCubeFaceDOFMap(sub, space.referenceFiniteElement.localFunctionSpace, nd, orient=False)
x, c = bad.dofPoints, bad.dofFaceCentroids
generic_bad = (np.cos(3.0 * x[:, 0] + 1.0 + 2.0 * c[:, 1]) + 0.7 * np.sin(1.7 * c[:, 2] - x[:, 1] + 0.4 * c[:, 0]))
res["normal_jump_unoriented"] = face_jumps(space, bad, generic_bad, sub)[0]
res["negative_signs"] = int((dm.sign < 0).sum())
res["min_detJ_over_max"] = float(np.abs(np.linalg.det(space.mapAt(corners)[1])).min() / np.abs(np.linalg.det(space.mapAt(corners)[1])).max())
dof = space.interpolate(smooth_field)
used = np.zeros(dm.nDOF, dtype=bool)
used[np.unique(dm.l2g)] = True
s2g = np.asarray(dm.subdomain2global)
key = np.hstack([dm.dofPoints, dm.dofFaceCentroids, np.zeros((dm.nDOF, 1))])
np.savez(os.path.join(out, "table_%s_r%d.npz" % (tag, rank)), s2g=s2g[used], x=key[used], dof=dof[used], nOwned=dm.nDOF_subdomain_owned)
# constant field: interpolated exactly on a quadrilateral (RT0 on quads contains the constants); measured on a hexahedron
cst = lambda y: np.broadcast_to(np.array([0.4, -0.7, 0.9])[:nd], y.shape[:-1] + (nd,)).copy()
dc = space.interpolate(cst)
xi_s = np.random.RandomState(5).uniform(-1.0, 1.0, size=(8, nd))
xs, _ = space.mapAt(xi_s)
res["constant_field_error"] = float(np.abs(space.evaluate(dc, xi_s) - cst(xs)).max())
# the element fluxes of the interpolant add up to int_K div(I f)
xi, w = quadrature_rule()
xq, J = space.mapAt(xi)
integral = np.einsum("eq,eq->e", w[None, :] * np.abs(np.linalg.det(J)), space.divergence(dof, xi))
res["flux_balance"] = float(np.abs(space.elementFluxes(dof).sum(axis=1) - integral).max())
if amp == 0.0 and warp == 0.0:      # an affine mesh: the same space as Hdiv_AffineOnCube (constant J), same dofs and values
    aff = FemTools.Hdiv_AffineOnCube(sub, nd, "rt0")
    xi_s = np.random.RandomState(6).uniform(-1.0, 1.0, size=(7, nd))
    res["affine_class_dofs"] = float(np.abs(aff.interpolate(smooth_field) - dof).max())
    lfs = aff.referenceFiniteElement.localFunctionSpace      # the constant-J Piola map of round 7, independent of mapAt
    const_J = lfs.space.piola(aff.elementJacobians(), lfs.tabulate(xi_s).values) * aff.dofMap.sign[:, None, :, None]
    res["affine_class_values"] = float(np.abs(const_J - space.getVectorBasisValues(xi_s)).max())
    res["affine_class_divergence"] = float(np.abs(aff.getBasisDivergences() - space.getBasisDivergences(xi_s)[:, 0, :]).max())
    res["affine_class_same_map"] = bool(np.array_equal(aff.dofMap.l2g, dm.l2g) and np.abs(aff.dofMap.sign - dm.sign).max() == 0.0)
with open(os.path.join(out, "result_%s_r%d.json" % (tag, rank)), "w") as fh:
    json.dump(res, fh)
if os.environ.get("RATES") == "1" and comm.size() == 1:
    levels = [errors(mesh, smooth_field, smooth_div), errors(make_mesh(2), smooth_field, smooth_div),
              errors(make_mesh(4), smooth_field, smooth_div)]
    keys = ("L2", "div", "proj_L2", "proj_div", "div_best")
    rates = [{k: float(np.log2(a[k] / b[k])) for k in keys} for a, b in zip(levels[:-1], levels[1:])]
    print("RATES " + json.dumps(dict(shape=shape, perturb=amp, warp=warp, errors=levels, rates=rates)), flush=True)
