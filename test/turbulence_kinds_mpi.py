#!/usr/bin/env python
"""Kappa / Dissipation (k-epsilon closure, on stand-in flow fields) with a different boundary kind on each wall (C12). Run by
test_turbulence_boundary_kinds.py, serially and under mpiexec.

The flow is a stand-in as in kappa/dissipation_partition_mpi.py (constant velocity (1, 1), constant velocity gradients and
dissipation (or kappa)), so this is not a physical solution: the equation is advection + eddy diffusion + the closure's
sources for a Gaussian, with the datum u = 0.05 on every wall that has a condition (a constant in time, so every kind imposes the
same data), P1, backward Euler, a few steps. The right and top are outflow (declared open or not declared).

Environment: MODEL (dissipation | kappa), KINDS (left=strong,bottom=weak,right=none,top=none; a wall left out has no
condition; bare: a plain function), DECLARE (0: a plain setter), NSTEPS, PART_TYPE, NLAYERS. Rank 0 prints one line
``RESULT {json}``: the sum and the sum of squares of u over the owned nodes, the counts of weak / strong / open face points, the
dofs of the forced rows and how far they are from the datum.
"""
import json
import os
from proteus import Comm
comm = Comm.init()
import numpy as np
from petsc4py import PETSc
from proteus import (BoundaryKinds as bk, Domain, MeshTools, NumericalSolution, StepControl, TimeIntegration, default_s, defaults)
from proteus.FemTools import C0_AffineLinearOnSimplexWithNodalBasis
from proteus.iproteus import opts
from proteus.kernels import Dissipation, Kappa
from proteus.NonlinearSolvers import Newton
from proteus.LinearAlgebraTools import SparseMatrix
from proteus.LinearSolvers import KSP_petsc4py
from proteus.Quadrature import SimplexGaussQuadrature

model = os.environ.get("MODEL", "dissipation")
NCLS = {"dissipation": Dissipation, "kappa": Kappa}[model]
nn = int(os.environ.get("NN", "21"))
nsteps = int(os.environ.get("NSTEPS", "4"))
kinds = dict(kv.split("=") for kv in os.environ.get("KINDS", "left=strong,bottom=weak,right=none,top=none").split(",") if kv)
declare = os.environ.get("DECLARE", "1") == "1"
ptype = getattr(MeshTools.MeshParallelPartitioningTypes, os.environ.get("PART_TYPE", "node"))
nl = int(os.environ.get("NLAYERS", "1"))
domain = Domain.RectangularDomain(L=(1.0, 1.0), x=(0.0, 0.0), name="box")
tag = {v: k for k, v in domain.boundaryTags.items()}
_kind = {"strong": bk.strong, "weak": bk.weak}
datum = lambda x, t: 0.05


def dirichlet(x, flag):
    k = kinds.get(tag.get(flag))
    if k is None:
        return None
    if k == "none":
        return bk.OPEN if declare else None
    if k == "bare" or not declare:
        return datum
    return _kind[k](datum)


o = domain.MeshOptions
o.nnx = o.nny = o.nn = nn
o.triangleFlag = 0
o.parallelPartitioningType = ptype
o.nLayersOfOverlapForParallel = nl

class Coef(NCLS.Coefficients):
    rho_s = 998.2
    def attachModels(self, modelList):
        self.model = modelList[self.modelIndex]
        self.u_old_dof = np.copy(self.model.u[0].dof)
        self.velocity_dof_u = np.ones(self.model.u[0].dof.shape, 'd')
        self.velocity_dof_v = np.ones(self.model.u[0].dof.shape, 'd')
        self.velocity_dof_w = self.velocity_dof_v.copy()
        self.rho_s = self.rho_0
    def initializeElementQuadrature(self, t, cq):
        sh = cq[('grad(u)', 0)].shape
        self.q_phi = -np.ones(cq[('u', 0)].shape, 'd')
        self.q_v = np.ones(sh, 'd'); self.vs = self.q_v
        self.q_grad_u = np.ones(sh, 'd'); self.q_grad_v = 0.5*np.ones(sh, 'd')
        self.q_grad_w = self.q_grad_v.copy()
        self.q_porosity = np.ones(cq[('u', 0)].shape, 'd')
        self._other(cq, sh, 'q')
        self.q_vos = cq[('u', 0)]; self.grad_vos = cq[('u', 0)]
    def _other(self, q, sh, kind):
        if model == 'dissipation':
            setattr(self, kind + '_kappa', np.full(q[('u', 0)].shape, self.default_kappa))
            setattr(self, kind + '_grad_kappa', np.zeros(sh, 'd'))
        else:
            setattr(self, kind + '_dissipation', np.full(q[('u', 0)].shape, self.default_dissipation))
            setattr(self, kind + '_grad_dissipation', np.zeros(sh, 'd'))

    def initializeElementBoundaryQuadrature(self, t, cebq, cebq_global):
        self.ebq_v = np.ones(cebq[('grad(u)', 0)].shape, 'd')
    def initializeGlobalExteriorElementBoundaryQuadrature(self, t, cebqe):
        sh = cebqe[('grad(u)', 0)].shape
        self.ebqe_phi = -np.ones(cebqe[('u', 0)].shape, 'd')
        self.ebqe_v = np.ones(sh, 'd'); self.ebqe_vs = self.ebqe_v
        self.ebqe_grad_u = np.ones(sh, 'd'); self.ebqe_grad_v = 0.5*np.ones(sh, 'd')
        self.ebqe_grad_w = self.ebqe_grad_v.copy()
        self.ebqe_porosity = np.ones(sh, 'd')
        self._other(cebqe, sh, 'ebqe')
        self.ebqe_vos = cebqe[('u', 0)]; self.ebqe_grad_vos = cebqe[('u', 0)]

class Init(object):
    def uOfXT(self, x, t):
        return np.exp(-(((x[0]-0.4)/0.2)**2 + ((x[1]-0.4)/0.2)**2))

p = defaults.Physics_base(nd=2, name="turb_kinds")
p.domain = domain
p.LevelModelType = NCLS.LevelModel
p.coefficients = Coef(V_model=0, ME_model=0, nd=2, g=np.array([0.0, -9.8, 0.0]))
p.initialConditions = {0: Init()}
p.dirichletConditions = {0: bk.declare(dirichlet) if declare else dirichlet}
p.advectiveFluxBoundaryConditions = {0: lambda x, flag: None}
p.fluxBoundaryConditions = {0: 'outFlow'}
p.diffusiveFluxBoundaryConditions = {0: {}}
n = defaults.Numerics_base()
n.timeIntegration = TimeIntegration.BackwardEuler
n.stepController = StepControl.FixedStep
n.DT = 0.02
n.femSpaces = {0: C0_AffineLinearOnSimplexWithNodalBasis}
n.elementQuadrature = SimplexGaussQuadrature(2, 3)
n.elementBoundaryQuadrature = SimplexGaussQuadrature(1, 3)
n.multilevelNonlinearSolver = n.levelNonlinearSolver = Newton
n.fullNewtonFlag = True
n.numericalFluxType = NCLS.NumericalFlux
n.shockCapturing = NCLS.ShockCapturing(p.coefficients, 2, shockCapturingFactor=0.0, lag=False)
n.subgridError = NCLS.SubgridError(p.coefficients, 2)
n.matrix = SparseMatrix
n.multilevelLinearSolver = n.levelLinearSolver = KSP_petsc4py
n.linear_solver_options_prefix = model + '_'
n.linearSolverConvergenceTest = 'r-true'
n.tolFac = 0.0
n.nl_atol_res = 1e-12
n.l_atol_res = 1e-13
n.maxNonlinearIts = 30
n.parallelPartitioningType = ptype
n.nLayersOfOverlapForParallel = nl
options = PETSc.Options()
options.setValue(model + "_ksp_type", "preonly")
options.setValue(model + "_pc_type", "lu")
options.setValue(model + "_pc_factor_mat_solver_type", "mumps" if PETSc.Sys.hasExternalPackage("mumps") else ("superlu_dist" if comm.size() > 1 else "superlu"))
so = defaults.System_base(name="turb_kinds", pnList=[(p, n)], sList=[default_s])
so.tnList = [0.0] + [0.01 * (k + 1) for k in range(nsteps)]
ns = NumericalSolution.NS_base(so, [p], [n], so.sList, opts)
ns.calculateSolution("turb")
m = ns.modelList[0].levelModelList[-1]
own = m.mesh.nNodes_owned
dof = np.asarray(m.u[0].dof)
nf = m.numericalFlux
force = getattr(m, "dirichletConditionsForceDOF", None)
nForced = len(force.DOFBoundaryConditionsDict) if force is not None else 0
held = 0.0
if force is not None:
    for dofN, g in force.DOFBoundaryConditionsDict.items():
        held = max(held, abs(dof[dofN] - g(force.DOFBoundaryPointDict[dofN], 0.0)))
pts = [int(nf.isDOFBoundary[0].sum()), int(nf.isStrongBoundary[0].sum()), int(nf.isOpenBoundary[0].sum()),
       int(((nf.isDOFBoundary[0] > 0) & (nf.isStrongBoundary[0] > 0)).sum()),
       int((np.asarray(bk.kernelIsDOFBoundary(m, 0) if hasattr(bk, 'kernelIsDOFBoundary') else nf.isDOFBoundary[0]) > 0).sum()), nForced]
from mpi4py import MPI
c = comm.comm.tompi4py()
pts = [c.allreduce(v, op=MPI.SUM) for v in pts]
held = c.allreduce(held, op=MPI.MAX)
s1 = c.allreduce(float(dof[:own].sum()), op=MPI.SUM)
s2 = c.allreduce(float((dof[:own] ** 2).sum()), op=MPI.SUM)
mx = c.allreduce(float(dof[:own].max()), op=MPI.MAX)
mn = c.allreduce(float(dof[:own].min()), op=MPI.MIN)
if comm.rank() == 0:
    print("RESULT " + json.dumps(dict(model=model, sum=s1, sum2=s2, uMax=mx, uMin=mn, kinds=kinds, declare=declare, ranks=comm.size(),
                                      weakPts=pts[0], strongPts=pts[1], openPts=pts[2], bothPts=pts[3], kernelPts=pts[4],
                                      forcedDofs=pts[5], heldErr=held, nsteps=nsteps)), flush=True)
