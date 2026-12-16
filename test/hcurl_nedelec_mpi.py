#!/usr/bin/env python
"""Nedelec spaces above order 0 on one rank's subdomain, serially and under mpiexec (C8 round 11); run by
test_hcurl_nedelec_parallel.py.

Environment: ND (2|3), FAMILY (n1|n2_1|n2_2), N (nodes per direction), PERTURB (fraction of the grid size), LAYERS, PART_TYPE
(node|element), SCRAMBLE (1: every rank lists the vertices of each element in a random order), MODE (table|solve), SOLVER
(direct: MUMPS | iter: GMRES + ASM(2) with exact subdomain solves), OUT (directory for the per-rank tables).

MODE=table: the dof map builds, the layout is a bijection with owned dofs first, the tangential component of a field with
generic dofs is continuous across every face of the subdomain (ghost elements included) while the normal one jumps, a field
of the space is interpolated exactly with the same dofs on every rank; writes the table (identity of the dof, value).
MODE=solve: assembles curl curl u + u = f (owned elements, off-process rows by the stash) into a PETSc matrix, strong zero
tangential trace on the boundary dofs, solves with KSP and writes the solution table and the L2 errors of u and curl u.
"""
import json
import os
import sys

from proteus import Comm
comm = Comm.init()

import numpy as np
from proteus import FemTools, MeshTools

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hcurl_nedelec_common as common

nd = int(os.environ.get("ND", "2"))
family = os.environ.get("FAMILY", "n1")
n = int(os.environ.get("N", "6"))
perturb = float(os.environ.get("PERTURB", "0.2"))
layers = int(os.environ.get("LAYERS", "1"))
part = {"element": MeshTools.MeshParallelPartitioningTypes.element, "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
scramble = os.environ.get("SCRAMBLE", "1") == "1"
mode = os.environ.get("MODE", "table")
solver = os.environ.get("SOLVER", "direct")
out = os.environ.get("OUT", ".")
rank, size = comm.rank(), comm.size()

mesh = common.make_mesh(nd, n, perturb=perturb, layers=layers, part=part)
sub = mesh.subdomainMesh
if scramble:
    en = sub.elementNodesArray
    rs = np.random.RandomState(100 + rank)
    for eN in range(en.shape[0]):
        en[eN, :] = np.asarray(en[eN])[rs.permutation(nd + 1)]
space = FemTools.Hcurl_AffineOnSimplex(sub, nd, family)
dm = space.dofMap
lfs = space.referenceFiniteElement.localFunctionSpace.space
nodeNumbering = np.asarray(mesh.nodeNumbering_subdomain2global)
res = dict(rank=rank, size=size, nd=nd, family=family, scramble=scramble, nDOF=int(dm.nDOF), nOwned=int(dm.nDOF_subdomain_owned),
           nAll=int(dm.nDOF_all_processes), defect=dm.conformityDefect, dim=int(lfs.dim))
nEntities = dict(edge=int(mesh.nElementBoundaries_global if nd == 2 else mesh.nEdges_global), face=int(mesh.nElementBoundaries_global), cell=int(mesh.nElements_global))
res["nAll_expected"] = nEntities["edge"] * lfs.n_edge + (nEntities["face"] if nd == 3 else nEntities["cell"]) * lfs.n_face
s2g = np.asarray(dm.subdomain2global)
off = dm.dof_offsets_subdomain_owned
res["s2g_injective"] = bool(len(np.unique(s2g)) == len(s2g) and s2g.min() >= 0 and s2g.max() < dm.nDOF_all_processes)
res["owned_first"] = bool((s2g[:dm.nDOF_subdomain_owned] == off[rank] + np.arange(dm.nDOF_subdomain_owned)).all()
                          and dm.nDOF_subdomain_owned == off[rank + 1] - off[rank])
res["ghosts_not_owned"] = bool(((s2g[dm.nDOF_subdomain_owned:] < off[rank]) | (s2g[dm.nDOF_subdomain_owned:] >= off[rank + 1])).all())
res["unused_dofs"] = int(dm.nDOF - len(np.unique(dm.l2g)))
# a rank holds an entity whose vertices are ordered differently by its local and by the global numbers
en = np.asarray(sub.elementNodesArray)
differs = 0
for a, b in lfs.edges:
    differs += int(((nodeNumbering[en[:, a]] < nodeNumbering[en[:, b]]) != (en[:, a] < en[:, b])).sum())
res["edges_local_order_differs_from_global"] = differs
res["frames_nontrivial"] = int((dm.edgeFrameIndex != dm.edgeFrameIndex.min()).sum() + (dm.faceFrameIndex != 0).sum())

key = np.hstack([dm.dofPoints, dm.dofSlot[:, None].astype(float)])
used = np.zeros(dm.nDOF, dtype=bool)
used[np.unique(dm.l2g)] = True

if mode == "table":
    g = common.generic_dofs(dm)
    res["tangential_jump"], res["normal_jump"] = common.jumps(space, g, nd)
    bad = FemTools.NedelecDOFMap(sub, space.referenceFiniteElement.localFunctionSpace, nd, orient=False)
    space.dofMap = bad
    res["tangential_jump_unoriented"] = common.jumps(space, common.generic_dofs(bad), nd)[0]
    space.dofMap = dm
    d2, defect, known = space.interpolate(lambda x: space.evaluateAtPoints(g, x), returnDefect=True)
    res["interpolation_defect"] = defect
    res["interpolation_error"] = float(np.abs(d2 - g)[known].max())
    res["all_known"] = bool(known.all())
    np.savez(os.path.join(out, "table_r%d.npz" % rank), s2g=s2g[used], key=key[used], dof=g[used], nOwned=dm.nDOF_subdomain_owned)
else:
    from petsc4py import PETSc
    pcomm = PETSc.COMM_WORLD
    u_ex, f_ex, c_ex = common.manufactured(nd)
    nOwned, N = dm.nDOF_subdomain_owned, dm.nDOF_all_processes
    elemOff = np.asarray(mesh.elementOffsets_subdomain_owned)
    nOwnedElements = int(elemOff[rank + 1] - elemOff[rank])
    Ae, be = common.element_system(space, f_ex)
    A = PETSc.Mat().create(comm=pcomm)
    A.setSizes(((nOwned, N), (nOwned, N)))
    A.setType("aij")
    A.setPreallocationNNZ((dm.max_dof_neighbors, dm.max_dof_neighbors))
    A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    A.setUp()
    b = A.createVecRight()
    gl = s2g[dm.l2g].astype(PETSc.IntType)
    for e in range(nOwnedElements):          # owned elements only: every element once; ghost rows go through the stash
        A.setValues(gl[e], gl[e], Ae[e], addv=PETSc.InsertMode.ADD_VALUES)
        b.setValues(gl[e], be[e], addv=PETSc.InsertMode.ADD_VALUES)
    A.assemble()
    b.assemble()
    boundary = common.boundary_mask(dm, nd)
    rows = s2g[:nOwned][boundary[:nOwned]].astype(PETSc.IntType)
    xv = A.createVecLeft()
    xv.set(0.0)
    A.zeroRowsColumns(rows, 1.0, xv, b)
    ksp = PETSc.KSP().create(pcomm)
    ksp.setOperators(A)
    if solver == "direct":
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
    else:
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1.0e-13, atol=1.0e-30, max_it=2000)
        ksp.setGMRESRestart(200)
        PETSc.Options()["sub_ksp_type"] = "preonly"
        PETSc.Options()["sub_pc_type"] = "lu"
        pc = ksp.getPC()
        pc.setType("asm")
        pc.setASMOverlap(2)
    ksp.setFromOptions()
    ksp.solve(b, xv)
    r = b.duplicate()
    A.mult(xv, r)
    r.axpy(-1.0, b)
    res["residual"] = float(r.norm())
    res["rhs_norm"] = float(b.norm())
    res["ksp_iterations"] = int(ksp.getIterationNumber())
    # the solution on the subdomain (owned from the vector, ghosts by a scatter of the global vector)
    xl = np.zeros(dm.nDOF)
    sc, seq = PETSc.Scatter.toAll(xv)
    sc.scatter(xv, seq, addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
    xall = seq.getArray().copy()
    xl = xall[s2g]
    eu, ec = common.errors(space, xl, u_ex, c_ex, owned_elements=nOwnedElements)
    from mpi4py import MPI
    eu = MPI.COMM_WORLD.allreduce(eu)
    ec = MPI.COMM_WORLD.allreduce(ec)
    res["err_u"], res["err_curl"] = float(eu ** 0.5), float(ec ** 0.5)
    # the dofs themselves depend on the global vertex numbers (the frames), which a partition changes: compare the field and
    # its curl at three points of every owned element, keyed by the point
    # points that do not depend on an element's local vertex order: weights on the vertices sorted by their coordinates
    Xs = np.asarray(sub.nodeArray)[np.asarray(sub.elementNodesArray)][:, :, :nd]              # (nE, nd+1, nd)
    key_ = np.zeros(Xs.shape[:2])
    for c in range(nd):
        key_ = key_ * 1.0e3 + np.round(Xs[..., c] * 1.0e6)
    srt = np.argsort(key_, axis=1)
    Xs = np.take_along_axis(Xs, srt[:, :, None], axis=1)
    W = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])[:, :nd + 1]
    W = W / W.sum(axis=1, keepdims=True)
    pts = np.zeros((Xs.shape[0], len(W), 3))
    pts[..., :nd] = np.einsum("wv,evc->ewc", W, Xs)
    uh = space.evaluateAtPoints(xl, pts)[:nOwnedElements]
    ch = space.evaluateAtPoints(xl, pts, curl=True)[:nOwnedElements]
    np.savez(os.path.join(out, "field_r%d.npz" % rank), pts=pts[:nOwnedElements].reshape(-1, 3), u=uh.reshape(-1, nd),
             c=ch.reshape(len(uh) * len(W), -1))
with open(os.path.join(out, "result_r%d.json" % rank), "w") as fh:
    json.dump(res, fh)
