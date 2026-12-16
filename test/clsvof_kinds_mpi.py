#!/usr/bin/env python
"""CLSVOF (test/CLSVOF/pure_level_set, Zalesak solid rotation) with a different boundary kind on each wall (C12). Run by
test_clsvof_boundary_kinds.py, serially and under mpiexec.

The deck's Dirichlet datum is u = 0 on every wall of the unit square (not the level set there: the strong kind would move the
answer by a lot). Here the datum is the deck's exact solution (the Zalesak disk rotating, far from the walls for the few steps
run), so every kind imposes the same consistent data, and each wall gets the kind named in KINDS
(left=strong,bottom=weak,right=none,top=weak: a wall left out has no condition), DECLARE=0 gives the deck's own undeclared
setter. A few steps (NSTEPS); rank 0 prints one line ``RESULT {json}``: the sum and the sum of squares of u, the counts of
weak/strong/open face points, the dofs of the forced rows and how far they are from the datum.
Environment: EXACTSOLVE, KINDS, DECLARE, DATUM (zero: the deck's u = 0), DECK_SETTER (1: the deck's own setter), NSTEPS, PART_TYPE (node default: CLSVOF's lumped projections need a node partition or overlap),
NLAYERS.
"""
import json
import os
import sys
from proteus import Comm
comm = Comm.init()
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proteus
from proteus import BoundaryKinds as bk
from proteus import default_s, default_so, MeshTools
from proteus.iproteus import opts
from CLSVOF.pure_level_set import parameters
parameters.ct.test_case = 2
from CLSVOF.pure_level_set import clsvof as C
C.parallel = True
ptype = getattr(MeshTools.MeshParallelPartitioningTypes, os.environ.get("PART_TYPE", "node"))
nl = int(os.environ.get("NLAYERS", "0"))
C.partitioningType = ptype
C.domain.MeshOptions.parallelPartitioningType = ptype
C.domain.MeshOptions.nLayersOfOverlapForParallel = nl
from CLSVOF.pure_level_set import clsvof_p, clsvof_n
clsvof_n.parallelPartitioningType = ptype
clsvof_n.nLayersOfOverlapForParallel = nl

kinds = dict(kv.split("=") for kv in os.environ.get("KINDS", "left=strong,bottom=weak,right=none,top=weak").split(",") if kv)
declare = os.environ.get("DECLARE", "1") == "1"
tag = {v: k for k, v in C.domain.boundaryTags.items()}
_kind = {"strong": bk.strong, "weak": bk.weak}
if os.environ.get("DATUM") == "zero":   # the deck's own datum (u = 0), which is not the level set at the walls
    g0 = lambda x, t: 0.0
elif os.environ.get("DATUM") == "vof":      # the indicator of the exact level set: the datum a WEAK face reads (CLSVOF.h: SuBC = 2 bc - 1)
    g0 = lambda x, t: 1.0 if float(clsvof_p.exact_solution(x, t)) > 0.0 else 0.0
else:
    g0 = lambda x, t: float(clsvof_p.exact_solution(x, t))


def dirichlet(x, flag):
    k = kinds.get(tag.get(flag))
    if k is None:
        return None
    if k == "none":
        return bk.OPEN if declare else None
    if k == "bare" or not declare:
        return g0
    return _kind[k](g0)


if os.environ.get("DECK_SETTER") != "1":     # DECK_SETTER=1: the deck's own setter (u = 0 on every wall), untouched
    clsvof_p.dirichletConditions = {0: bk.declare(dirichlet) if declare else dirichlet}
from petsc4py import PETSc
opt = PETSc.Options()       # an exact solve, so that ranks agree with serial to round-off, not to the Krylov tolerance
if os.environ.get("EXACTSOLVE", "1") == "1":     # (EXACTSOLVE=0: the deck's own solver options; deterministic run to run)
    opt.setValue("clsvof_ksp_type", "preonly")
    opt.setValue("clsvof_pc_type", "lu")
    opt.setValue("clsvof_pc_factor_mat_solver_type",
                 "mumps" if PETSc.Sys.hasExternalPackage("mumps") else ("superlu_dist" if comm.size() > 1 else "superlu"))
so = default_so
so.tnList = clsvof_n.tnList[:int(os.environ.get("NSTEPS", "6"))]
clsvof_p.name = clsvof_p.name or "clsvof_p"
so.name = "clsvof_k"
ns = proteus.NumericalSolution.NS_base(so, [clsvof_p], [clsvof_n], [default_s], opts)
ns.calculateSolution("k")
m = ns.modelList[0].levelModelList[-1]
from mpi4py import MPI
c = comm.comm.tompi4py()
own = m.mesh.nElements_owned
u = m.q[('u', 0)][:own]
dV = m.q['dV'][:own]
nf = m.numericalFlux
force = getattr(m, "dirichletConditionsForceDOF", None)
nForced = len(force.DOFBoundaryConditionsDict.items()) if force is not None else 0
held = 0.0
if force is not None:
    dof = np.asarray(m.u[0].dof)
    tEnd = float(m.timeIntegration.t)
    for dofN, g in force.DOFBoundaryConditionsDict.items():
        held = max(held, abs(dof[dofN] - g(force.DOFBoundaryPointDict[dofN], tEnd)))
pts = [int(nf.isDOFBoundary[0].sum()), int(nf.isStrongBoundary[0].sum()), int(nf.isOpenBoundary[0].sum()),
       int(((nf.isDOFBoundary[0] > 0) & (nf.isStrongBoundary[0] > 0)).sum()),
       int((np.asarray(bk.kernelIsDOFBoundary(m, 0) if hasattr(bk, 'kernelIsDOFBoundary') else nf.isDOFBoundary[0]) > 0).sum()), nForced]
pts = [c.allreduce(v, op=MPI.SUM) for v in pts]
held = c.allreduce(held, op=MPI.MAX)
s1 = c.allreduce(float((u * dV).sum()), op=MPI.SUM)
s2 = c.allreduce(float((u ** 2 * dV).sum()), op=MPI.SUM)
if comm.rank() == 0:
    print("RESULT " + json.dumps(dict(sum=s1, sum2=s2, kinds=kinds, declare=declare, ranks=comm.size(), weakPts=pts[0], strongPts=pts[1],
                                      openPts=pts[2], bothPts=pts[3], kernelPts=pts[4], forcedDofs=pts[5], heldErr=held,
                                      nsteps=len(so.tnList))), flush=True)
