#!/usr/bin/env python
"""RANS3PF (the ProjScheme_with_EV manufactured Navier-Stokes case: velocity P2, projection scheme with the pressure increment,
pressure and initial pressure models) with a different boundary kind on each velocity wall (C12). Run by
test_rans3pf_boundary_kinds.py, serially and under mpiexec.

The deck's solution is u = (sin(pi x) cos(pi y) sin t, -cos(pi x) sin(pi y) sin t) on the unit square (u.n = 0 on the walls), the
Dirichlet data of every wall. Each wall gets the kind named in KINDS (left=strong,bottom=weak,...; DECLARE=0 is the deck's own
undeclared setter, every wall weak). The pressure models keep their own conditions. A few implicit steps, dt = DT.

Environment: REF (the deck's Refinement: mesh size 1/(4 REF - 1)/4), KINDS, DECLARE, NSTEPS, DT, PART_TYPE, NLAYERS. Rank 0 prints
one line ``RESULT {json}``: the L2 error of the velocity against the exact solution at the last step, the counts of weak / strong
/ open face points, and the dofs of the forced rows with their distance from the datum.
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
from proteus import default_s, MeshTools, LinearSolvers
from proteus.iproteus import opts
from ProjScheme_with_EV import parameters
parameters.ct.USE_SUPG_NS = 0
parameters.ct.ARTIFICIAL_VISCOSITY_NS = 0
parameters.ct.INT_BY_PARTS_PRESSURE = 0
from ProjScheme_with_EV import NS_convergence as C
ref = int(os.environ.get("REF", "2"))
C.Refinement = ref
C.he = 1.0 / float(4 * ref - 1) * 0.25
C.domain.MeshOptions.triangleOptions = "VApq30Dena%8.8f" % ((C.he ** 2) / 2.0,)
C.useSuperlu = (comm.size() == 1 and not os.environ.get("FORCEKSP"))
ptype = getattr(MeshTools.MeshParallelPartitioningTypes, os.environ.get("PART_TYPE", "node"))
nl = int(os.environ.get("NLAYERS", "1"))
C.parallelPartitioningType = ptype
C.nLayersOfOverlapForParallel = nl
C.domain.MeshOptions.parallelPartitioningType = ptype
C.domain.MeshOptions.nLayersOfOverlapForParallel = nl
from ProjScheme_with_EV import (NS_convergence_so as so, twp_navier_stokes_p, twp_navier_stokes_n, pressureincrement_p,
                                pressureincrement_n, pressure_p, pressure_n, pressureInitial_p, pressureInitial_n)

kinds = dict(kv.split("=") for kv in os.environ.get("KINDS", "left=strong,bottom=weak,right=weak,top=strong").split(",") if kv)
declare = os.environ.get("DECLARE", "1") == "1"
tags = C.boundaryTags
tag = {v: k for k, v in tags.items()}
_kind = {"strong": bk.strong, "weak": bk.weak}
pi = np.pi
gs = [lambda x, t: np.sin(pi * x[0]) * np.cos(pi * x[1]) * np.sin(t),
      lambda x, t: -np.cos(pi * x[0]) * np.sin(pi * x[1]) * np.sin(t)]


def setter(ci):
    def dirichlet(x, flag):
        k = kinds.get(tag.get(flag))
        if k is None:
            return None
        if k == "none":
            return bk.OPEN if declare else None
        if k == "bare" or not declare:
            return gs[ci]
        return _kind[k](gs[ci])
    return bk.declare(dirichlet) if declare else dirichlet


if os.environ.get("DECK_SETTER") != "1":     # DECK_SETTER=1: the deck's own setters
    twp_navier_stokes_p.dirichletConditions = {0: setter(0), 1: setter(1)}
pn = [(twp_navier_stokes_p, twp_navier_stokes_n), (pressureincrement_p, pressureincrement_n), (pressure_p, pressure_n),
      (pressureInitial_p, pressureInitial_n)]
pl, nl_ = [], []
for p, n in pn:
    if p.name is None:
        p.name = p.__name__
    if not C.useSuperlu:
        n.multilevelLinearSolver = n.levelLinearSolver = LinearSolvers.KSP_petsc4py
        n.linearSmoother = None
    n.parallelPartitioningType = ptype
    n.nLayersOfOverlapForParallel = nl
    pl.append(p)
    nl_.append(n)
nsteps = int(os.environ.get("NSTEPS", "6"))
dt = float(os.environ.get("DT", "0.05"))
so.tnList = [0.0] + [dt * (k + 1) for k in range(nsteps)]
so.name += "_kinds"
ns = proteus.NumericalSolution.NS_base(so, pl, nl_, [default_s] * 4, opts)
ns.calculateSolution("kinds")
from mpi4py import MPI
c = comm.comm.tompi4py()
m = ns.modelList[0].levelModelList[-1]
tEnd = so.tnList[-1]
own = m.mesh.nElements_owned
X = m.q['x'][:own]
err = [0.0, 0.0]
nrm = [0.0, 0.0]
for ci in range(2):
    ex = gs[ci]([X[..., 0], X[..., 1]], tEnd)
    err[ci] = float(((m.q[('u', ci)][:own] - ex) ** 2 * m.q['dV'][:own]).sum())
    nrm[ci] = float((ex ** 2 * m.q['dV'][:own]).sum())
err = [c.allreduce(v, op=MPI.SUM) for v in err]
nrm = [c.allreduce(v, op=MPI.SUM) for v in nrm]
nf = m.numericalFlux
force = getattr(m, "dirichletConditionsForceDOF", None) or {}
nForced = sum(len(f.DOFBoundaryConditionsDict) for f in force.values())
held = 0.0
for cj, f in force.items():
    dof = np.asarray(m.u[cj].dof)
    for dofN, g in f.DOFBoundaryConditionsDict.items():
        held = max(held, abs(dof[dofN] - g(f.DOFBoundaryPointDict[dofN], tEnd)))
pts = []
for cj in (0, 1):
    pts.append([int(nf.isDOFBoundary[cj].sum()), int(nf.isStrongBoundary[cj].sum()), int(nf.isOpenBoundary[cj].sum()),
                int(((nf.isDOFBoundary[cj] > 0) & (nf.isStrongBoundary[cj] > 0)).sum()),
                int((np.asarray(bk.kernelIsDOFBoundary(m, cj) if hasattr(bk, 'kernelIsDOFBoundary') else nf.isDOFBoundary[cj]) > 0).sum())])
pts = [[c.allreduce(v, op=MPI.SUM) for v in row] for row in pts]
held = c.allreduce(held, op=MPI.MAX)
nForced = c.allreduce(nForced, op=MPI.SUM)
if comm.rank() == 0:
    print("RESULT " + json.dumps(dict(ref=ref, kinds=kinds, declare=declare, ranks=comm.size(), nsteps=nsteps, dt=dt,
                                      errU=err[0] ** 0.5, errV=err[1] ** 0.5, relU=(err[0] / nrm[0]) ** 0.5, relV=(err[1] / nrm[1]) ** 0.5,
                                      weakPts=pts[0][0], strongPts=pts[0][1], openPts=pts[0][2], bothPts=pts[0][3], kernelPts=pts[0][4],
                                      weakPtsV=pts[1][0], strongPtsV=pts[1][1], kernelPtsV=pts[1][4],
                                      forcedDofs=nForced, heldErr=held)), flush=True)
