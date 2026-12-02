#!/usr/bin/env python
"""Checks of the Nedelec (H(curl)) edge dof map and space (``n0``) on one rank's subdomain; run by
test_hcurl_dofmap.py, serially and under mpiexec.

Environment: SHAPE (tri|tet), PART_TYPE (node|element), NLAYERS, OUT (directory for the per-rank tables),
RATES (1: also the interpolation errors on this mesh and on the mesh with twice the intervals, serial only).
Writes ``result_<tag>.json`` per rank and case to OUT.

Per case (local vertex orders as generated, or scrambled per rank):
* the dof map builds (its own check: elements agree on the midpoint and on the global tangent of a shared edge);
* dof counts against the edge count; owned + ghost layout; subdomain2global is a bijection onto its range;
* H(curl): for generic dof values the jump of the tangential component across every face with two elements in
  the subdomain (ghost elements included) is round-off, while the normal component does jump; negative control
  without the orientation rule;
* a field of the space (a + b x x, a + b (-y,x) in 2D) is interpolated exactly, with its curl, through the space
  class; the dofs of that interpolant with the midpoint and global tangent that identify each dof are written for
  the cross-rank and serial-vs-parallel comparison: equal values mean every rank chose the same direction for every edge;
* exact sequence: the dofs of the gradient of a P1 function give a field equal to the element gradient, whose curl is 0.
"""
import json
import os

from proteus import Comm
comm = Comm.init()

import numpy as np
from proteus import FemTools, HcurlSpaces, MeshTools, Quadrature

shape = os.environ.get("SHAPE", "tri")
part = {"element": MeshTools.MeshParallelPartitioningTypes.element,
        "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
layers = int(os.environ.get("NLAYERS", "1"))
out = os.environ.get("OUT", ".")
rank = comm.rank()
nd = {"tri": 2, "tet": 3}[shape]


def make_mesh(refine=1):
    if shape == "tet":
        m = MeshTools.TetrahedralMesh()
        m.generateTetrahedralMeshFromRectangularGrid(3 * refine + 1, 3 * refine + 1, 3 * refine + 1, 1.0, 1.0, 1.0)
    else:
        m = MeshTools.TriangularMesh()
        m.generateTriangularMeshFromRectangularGrid(6 * refine + 1, 5 * refine + 1, 1.0, 1.0)
    m.partitionMesh(nLayersOfOverlap=layers, parallelPartitioningType=part)
    return m


mesh = make_mesh()
sub = mesh.subdomainMesh
X = np.asarray(sub.nodeArray)
nodeNumbering = np.asarray(mesh.nodeNumbering_subdomain2global)
A0 = np.array([0.3, -0.8, 0.5])[:nd]
B0 = np.array([0.4, -0.7, 0.9]) if nd == 3 else 0.7


def in_space():
    """A field of the space and its curl, as functions of x (.., 3): a + b x x (3D), a + b (-y, x) (2D)."""
    if nd == 3:
        return ((lambda x: A0 + np.cross(B0, x[..., :3])), (lambda x: 2.0 * B0 + 0.0 * x))
    return ((lambda x: A0 + B0 * np.stack([-x[..., 1], x[..., 0]], axis=-1)), (lambda x: 2.0 * B0 + 0.0 * x[..., 0]))


def smooth(k=2.0):
    """A smooth field and its curl (3D: vector, 2D: scalar)."""
    a, b = 0.3, -0.2
    S, C = np.sin, np.cos
    if nd == 2:
        f = lambda x: np.stack([S(k * x[..., 1] + a) * C(k * x[..., 0] + b), S(k * x[..., 0] + a) * C(k * x[..., 1] + b)], axis=-1)
        c = lambda x: k * C(k * x[..., 0] + a) * C(k * x[..., 1] + b) - k * C(k * x[..., 1] + a) * C(k * x[..., 0] + b)
        return f, c
    f = lambda x: np.stack([S(k * x[..., 1] + a) * C(k * x[..., 2] + b), S(k * x[..., 2] + a) * C(k * x[..., 0] + b),
                            S(k * x[..., 0] + a) * C(k * x[..., 1] + b)], axis=-1)

    def c(x):
        return np.stack([-k * S(k * x[..., 0] + a) * S(k * x[..., 1] + b) - k * C(k * x[..., 2] + a) * C(k * x[..., 0] + b),
                         -k * S(k * x[..., 1] + a) * S(k * x[..., 2] + b) - k * C(k * x[..., 0] + a) * C(k * x[..., 1] + b),
                         -k * S(k * x[..., 2] + a) * S(k * x[..., 0] + b) - k * C(k * x[..., 1] + a) * C(k * x[..., 2] + b)], axis=-1)
    return f, c


def generic(dm):
    """Dof values that depend only on the dof's midpoint, so every rank assigns the same number."""
    x = dm.dofPoints
    return np.cos(3.0 * x[:, 0] + 1.0 + 2.0 * x[:, 1]) + 0.7 * np.sin(1.7 * x[:, 2] - x[:, 1] + 0.4 * x[:, 0])


def jacobians(mesh_=None):
    mesh_ = sub if mesh_ is None else mesh_
    en, Xm = np.asarray(mesh_.elementNodesArray), np.asarray(mesh_.nodeArray)
    return (Xm[en[:, 1:]] - Xm[en[:, :1]])[:, :, :nd].transpose(0, 2, 1), Xm[en[:, 0]][:, :nd]


def evaluate(dm, dof, elements, x):
    """The field with dofs ``dof`` at physical points x (n, 3), one per element of ``elements`` (n,)."""
    space = dm.localFunctionSpace.space
    J, origin = jacobians()
    J, origin = J[elements], origin[elements]
    xi = np.linalg.solve(J, (x[:, :nd] - origin)[:, :, None])[:, :, 0]
    ref = np.array([space.tabulate(xi[k:k + 1]).values[0] for k in range(len(xi))])   # (n, dim, nd)
    phys = np.einsum("nIi,nki->nkI", np.linalg.inv(J).transpose(0, 2, 1), ref)         # J^{-T} phihat
    return np.einsum("nkI,nk->nI", phys, dm.sign[elements] * dof[dm.l2g[elements]])


def ref_rule(order=6):
    quad = Quadrature.SimplexGaussQuadrature(nd, order)
    return np.array([q[:nd] for q in quad.points]), np.array(quad.weights)


def phys_points(xi, mesh_=None):
    J, origin = jacobians(mesh_)
    x = np.zeros((J.shape[0], len(xi), 3))
    x[:, :, :nd] = origin[:, None, :] + np.einsum("eIi,qi->eqI", J, xi)
    return x


def face_jumps(dm, dof):
    """Largest jumps of the tangential and of the normal component across the two-element faces."""
    ebe = np.asarray(sub.elementBoundaryElementsArray)
    faces = np.where(ebe[:, 1] >= 0)[0]
    if len(faces) == 0:
        return 0.0, 0.0, 0
    fn = np.asarray(sub.elementBoundaryNodesArray).reshape(len(ebe), -1)[faces][:, :nd]
    if nd == 2:
        t = X[fn[:, 1], :2] - X[fn[:, 0], :2]
        normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
    else:
        normal = np.cross(X[fn[:, 1]] - X[fn[:, 0]], X[fn[:, 2]] - X[fn[:, 0]])
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    worst_t = worst_n = 0.0
    for wk in np.random.RandomState(2).dirichlet(np.ones(nd), size=4):
        x = np.einsum("k,fkc->fc", wk, X[fn])
        v = [evaluate(dm, dof, ebe[faces, side], x) for side in (0, 1)]
        jump = v[0] - v[1]
        jn = np.einsum("fd,fd->f", jump, normal)
        worst_n = max(worst_n, float(np.abs(jn).max()))
        worst_t = max(worst_t, float(np.abs(jump - jn[:, None] * normal).max()))
    return worst_t, worst_n, int(len(faces))


def run_case(scrambled):
    lfs = FemTools.HcurlOnSimplex(nd, "n0")
    dm = FemTools.EdgeDOFMap(sub, lfs, nd)
    res = dict(rank=rank, shape=shape, scrambled=scrambled, nDOF=int(dm.nDOF), nOwned=int(dm.nDOF_subdomain_owned),
               nAll=int(dm.nDOF_all_processes), defect=dm.conformityDefect, offsets=[int(o) for o in dm.dof_offsets_subdomain_owned])
    res["nAll_expected"] = int(mesh.nElementBoundaries_global if nd == 2 else mesh.nEdges_global)
    res["dim"] = int(lfs.space.dim)
    s2g = np.asarray(dm.subdomain2global)
    res["s2g_injective"] = bool(len(np.unique(s2g)) == len(s2g) and s2g.min() >= 0 and s2g.max() < dm.nDOF_all_processes)
    off = dm.dof_offsets_subdomain_owned
    res["owned_first"] = bool((s2g[:dm.nDOF_subdomain_owned] == off[rank] + np.arange(dm.nDOF_subdomain_owned)).all()
                              and dm.nDOF_subdomain_owned == off[rank + 1] - off[rank])
    res["ghosts_not_owned"] = bool(((s2g[dm.nDOF_subdomain_owned:] < off[rank]) | (s2g[dm.nDOF_subdomain_owned:] >= off[rank + 1])).all())
    res["l2g_dtype_ok"] = bool(dm.l2g.dtype == FemTools.cmeshTools.INDEX_DTYPE and s2g.dtype == FemTools.cmeshTools.INDEX_DTYPE)
    res["unused_dofs"] = int(dm.nDOF - len(np.unique(dm.l2g)))
    res["tangential_jump"], res["normal_jump"], res["nFaces2"] = face_jumps(dm, generic(dm))
    bad = FemTools.EdgeDOFMap(sub, lfs, nd, orient=False)
    res["tangential_jump_unoriented"] = face_jumps(bad, generic(bad))[0]
    res["negative_signs"] = int((dm.sign < 0).sum())
    en = np.asarray(sub.elementNodesArray)
    differs = 0
    for a, b in lfs.space.edges:
        differs += int(((nodeNumbering[en[:, a]] < nodeNumbering[en[:, b]]) != (en[:, a] < en[:, b])).sum())
    res["edges_local_order_differs_from_global"] = differs
    field, curl = in_space()
    local = dm.sign * np.einsum("ekd,ekd->ek", dm.elementTangents[:, :, :nd], field(dm.elementDofPoints)[..., :nd])
    dof = np.zeros(dm.nDOF)
    dof[dm.l2g] = local
    res["field_dof_defect"] = float(np.abs(dof[dm.l2g] - local).max())
    xq = X[en].mean(axis=1)
    res["field_error"] = float(np.abs(evaluate(dm, dof, np.arange(en.shape[0]), xq) - field(xq)[..., :nd]).max())
    if not scrambled:   # AffineMaps wants the generated vertex order
        space = FemTools.Hcurl_AffineOnSimplex(sub, nd, "n0")
        d2, defect, known = space.interpolate(field, returnDefect=True)
        xi = np.random.RandomState(4).dirichlet(np.ones(nd + 1), size=6)[:, 1:]
        xs = phys_points(xi)
        res["space_class"] = type(space).__name__
        res["continuity"], res["family"], res["order"] = space.continuity, space.family, space.order
        res["space_nDOF"] = int(space.dim)
        res["interpolation_defect"] = defect
        res["interpolation_error"] = float(np.abs(space.evaluate(d2, xi) - field(xs)[..., :nd]).max())
        c = space.curl(d2)
        res["curl_error"] = float(np.abs(c - curl(xq)).max())
        res["all_known"] = bool(known.all())
        res["same_as_bare_map"] = bool(np.array_equal(space.dofMap.l2g, dm.l2g) and np.abs(d2 - dof).max() < 1.0e-13)
        u = FemTools.FiniteElementFunction(space, name="v")
        res["function_dofs"] = int(u.dof.shape[0])
        # exact sequence: grad of a P1 function
        nodal = np.sin(2.3 * X[:, 0] + 0.4) + X[:, 1] ** 2 - 0.5 * X[:, 2] * X[:, 0] + 0.3 * X[:, 1]
        g = space.gradientDOFs(nodal)
        J = space.elementJacobians()
        grad_ref = np.einsum("eiI,ei->eI", np.linalg.inv(J), nodal[en[:, 1:]] - nodal[en[:, :1]])    # J^{-T} dhat (e, I)
        res["gradient_error"] = float(np.abs(space.evaluate(g, np.full((1, nd), 0.2))[:, 0, :] - grad_ref).max())
        res["curl_grad"] = float(np.abs(space.curl(g)).max())
    tag = "%s_%d_r%d" % (shape, int(scrambled), rank)
    used = np.zeros(dm.nDOF, dtype=bool)
    used[np.unique(dm.l2g)] = True
    key = np.hstack([dm.dofPoints, dm.edgeTangents])
    np.savez(os.path.join(out, tag + ".npz"), s2g=s2g[used], x=key[used], dof=dof[used], nOwned=dm.nDOF_subdomain_owned)
    with open(os.path.join(out, "result_" + tag + ".json"), "w") as fh:
        json.dump(res, fh)


def interpolation_errors(m):
    """L2 errors of the interpolant of a smooth field and of its curl on mesh m (serial)."""
    s = m.subdomainMesh
    space = FemTools.Hcurl_AffineOnSimplex(s, nd, "n0")
    f, c = smooth()
    dof = space.interpolate(f)
    xi, w = ref_rule()
    xq = phys_points(xi, s)
    detJ = np.abs(np.linalg.det(space.elementJacobians()))
    e2 = np.einsum("q,e,eqd->", w, detJ, (space.evaluate(dof, xi) - f(xq)[..., :nd]) ** 2)
    ce = space.curl(dof)[:, None] - c(xq) if nd == 2 else space.curl(dof)[:, None, :] - c(xq)
    c2 = np.einsum("q,e,eq->", w, detJ, ce ** 2 if nd == 2 else (ce ** 2).sum(axis=-1))
    return float(e2 ** 0.5), float(c2 ** 0.5)


run_case(False)
if os.environ.get("RATES") == "1" and comm.size() == 1:
    fine = make_mesh(2)
    c, f = interpolation_errors(mesh), interpolation_errors(fine)
    print("RATES " + json.dumps(dict(shape=shape, L2=[c[0], f[0]], curl=[c[1], f[1]],
                                     L2_rate=float(np.log2(c[0] / f[0])), curl_rate=float(np.log2(c[1] / f[1])))), flush=True)
rs = np.random.RandomState(100 + rank)
en = sub.elementNodesArray
for eN in range(en.shape[0]):
    en[eN, :] = np.asarray(en[eN])[rs.permutation(nd + 1)]
run_case(True)
