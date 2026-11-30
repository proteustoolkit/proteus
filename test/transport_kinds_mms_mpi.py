#!/usr/bin/env python
"""VOF / NCLS (a pure transport equation) with a different boundary kind on each inflow wall (C12). Run by
test_transport_boundary_kinds.py, serially and under mpiexec.

    u_t + (1, 1).grad u = 0 on the unit square,   u(x, y, t) = u0(x - t, y - t),
    u0(x, y) = exp(-((x - 0.3)^2 + (y - 0.3)^2) / 0.05) + 0.2 x y  (smooth, nonzero on both inflow walls),

whose inflow walls are the left (x = 0) and the bottom (y = 0); the right and the top are outflow (declared open or not
declared). The data on the inflow walls is exact, so every kind has to give the same answer to the order of the scheme.
BDF2 in time with dt = h/2 (second order), P1, standard Galerkin with the model's own stabilization.

Environment: MODEL (vof | ncls), KINDS (left=strong,bottom=weak,right=none,top=none: a wall left out has no condition),
DECLARE (0: a plain setter, the kinds are not read), NN (nodes per side), PART_TYPE (node | element), TF (final time).
Rank 0 prints one line ``RESULT {json}``.
"""
import json
import os

from proteus import runtime
comm = runtime.start()
from proteus import Profiling
Profiling.logLevel = int(os.environ.get('LOGLEVEL', '1'))

import numpy as np
from petsc4py import PETSc
from proteus import (BoundaryKinds as bk, Domain, FemTools, MeshTools, NumericalSolution, Quadrature, default_s, defaults)
from proteus.LinearAlgebraTools import SparseMatrix
from proteus.LinearSolvers import KSP_petsc4py
from proteus.NonlinearSolvers import Newton
from proteus.TimeIntegration import VBDF
from proteus.StepControl import FixedStep
from proteus.kernels import NCLS, VOF

model = os.environ.get("MODEL", "vof")
nn = int(os.environ.get("NN", "21"))
tf = float(os.environ.get("TF", "0.3"))
kinds = dict(kv.split("=") for kv in os.environ.get("KINDS", "left=strong,bottom=weak,right=none,top=none").split(",") if kv)
declare = os.environ.get("DECLARE", "1") == "1"
part = {"element": MeshTools.MeshParallelPartitioningTypes.element,
        "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
h = 1.0 / (nn - 1)
dt = h / 2.0
nSteps = int(round(tf / dt))
dt = tf / nSteps


def u0(x, y):
    return np.exp(-((x - 0.3) ** 2 + (y - 0.3) ** 2) / 0.05) + 0.2 * x * y


def u_exact(x, t):
    return u0(x[..., 0] - t, x[..., 1] - t)


domain = Domain.RectangularDomain(L=(1.0, 1.0), x=(0.0, 0.0), name="box")
tag = {v: k for k, v in domain.boundaryTags.items()}
_kind = {"strong": bk.strong, "weak": bk.weak}


def dirichlet(x, flag):
    name = tag.get(flag)
    k = kinds.get(name)
    if k is None:
        return None
    if k == "none":
        return bk.OPEN if declare else None
    g = lambda x, t: float(u_exact(np.asarray(x), t))
    if k == "bare" or not declare:
        return g
    return _kind[k](g)


o = domain.MeshOptions
o.nnx = o.nny = nn
o.nnz = 1
o.triangleFlag = 0
o.parallelPartitioningType = part
o.nLayersOfOverlapForParallel = 1

mod = {"vof": VOF, "ncls": NCLS}[model]


class Coef(mod.Coefficients):
    def attachModels(self, modelList):
        if model == "ncls":      # NCLS wants a flow model index; the velocity is the constant (1, 1) below
            self.model = modelList[self.modelIndex]
            return
        super().attachModels(modelList)
        m = self.model       # VOF reads the solid description of its flow model: none here (far outside the domain)

        class NoSolid(object):
            ghost_penalty_constant = 0.0
            phi_s = np.full(m.mesh.nNodes_global, 1.0e10)
            ebqe_phi_s = np.full(m.ebqe[('u', 0)].shape, 1.0e10)
            q_phi_solid = np.full(m.q[('u', 0)].shape, 1.0e10)
        self.flowCoefficients = NoSolid()

    def initializeElementQuadrature(self, t, cq):
        self.q_v = np.ones(cq[('grad(u)', 0)].shape, 'd')

    def initializeElementBoundaryQuadrature(self, t, cebq, cebq_global):
        self.ebq_v = np.ones(cebq[('grad(u)', 0)].shape, 'd')

    def initializeGlobalExteriorElementBoundaryQuadrature(self, t, cebqe):
        self.ebqe_v = np.ones(cebqe[('grad(u)', 0)].shape, 'd')
        self.ebqe_rd_u = cebqe[('u', 0)]


class IC(object):
    def uOfXT(self, x, t):
        return float(u0(x[0], x[1]))


class Exact(object):
    def uOfXT(self, x, t):
        return float(u_exact(np.asarray(x), t))


p = defaults.Physics_base(nd=2, name="transport_kinds")
p.domain = domain
p.LevelModelType = mod.LevelModel
if model == "vof":
    p.coefficients = Coef(V_model=None, ME_model=0, checkMass=False, epsFact=0.0, STABILIZATION_TYPE=0, LUMPED_MASS_MATRIX=False, FCT=False)
else:
    p.coefficients = Coef(V_model=None, RD_model=None, ME_model=0, checkMass=False, epsFact=0.0, STABILIZATION_TYPE=0)
p.initialConditions = {0: IC()}
p.analyticalSolution = {0: Exact()}
p.dirichletConditions = {0: bk.declare(dirichlet) if declare else dirichlet}
p.advectiveFluxBoundaryConditions = {0: lambda x, flag: None}
p.diffusiveFluxBoundaryConditions = {0: {}}

n = defaults.Numerics_base()
n.timeIntegration = VBDF
n.timeOrder = 2
n.stepController = FixedStep
n.DT = dt
n.femSpaces = {0: FemTools.C0_AffineLinearOnSimplexWithNodalBasis}
n.elementQuadrature = Quadrature.SimplexGaussQuadrature(2, 3)
n.elementBoundaryQuadrature = Quadrature.SimplexGaussQuadrature(1, 3)
n.multilevelNonlinearSolver = n.levelNonlinearSolver = Newton
n.fullNewtonFlag = True
n.nl_atol_res = 1.0e-11
n.tolFac = 0.0
n.maxNonlinearIts = 20
n.matrix = SparseMatrix
n.numericalFluxType = mod.NumericalFlux
n.shockCapturing = mod.ShockCapturing(p.coefficients, 2, shockCapturingFactor=0.0, lag=False)
n.subgridError = mod.SubgridError(p.coefficients, 2)
n.multilevelLinearSolver = n.levelLinearSolver = KSP_petsc4py
n.linearSmoother = None
n.linearSolverConvergenceTest = "r-true"
n.l_atol_res = 1.0e-13
n.parallelPartitioningType = part
n.nLayersOfOverlapForParallel = 1
options = PETSc.Options()
options.setValue("ksp_type", "gmres")
options.setValue("ksp_rtol", 1.0e-14)
options.setValue("ksp_atol", 1.0e-15)
options.setValue("pc_type", "lu")
options.setValue("pc_factor_mat_solver_type", os.environ.get("LU", "superlu_dist" if comm.size() > 1 else "superlu"))

so = defaults.System_base(name="transport_kinds", pnList=[(p, n)], sList=[default_s])
so.tnList = [0.0] + [dt * (k + 1) for k in range(nSteps)]
ns = NumericalSolution.NS_base(so, [p], [n], so.sList, runtime.RunOptions())
ns.calculateSolution("transport_kinds")

lm = ns.modelList[0].levelModelList[-1]
mesh = lm.mesh
dof = np.asarray(lm.u[0].dof)
X = np.asarray(mesh.nodeArray)
nOwned = mesh.nNodes_owned
err = dof[:nOwned] - u_exact(X[:nOwned], tf)
sq, mx = float(np.sum(err ** 2)), float(np.abs(err).max())
nf = lm.numericalFlux
force = getattr(lm, "dirichletConditionsForceDOF", None)
nForced = len(force.DOFBoundaryConditionsDict) if force is not None else 0
heldErr = 0.0
if force is not None:
    for dofN, g in force.DOFBoundaryConditionsDict.items():
        heldErr = max(heldErr, abs(dof[dofN] - g(force.DOFBoundaryPointDict[dofN], tf)))
weak = int(nf.isDOFBoundary[0].sum())
strongPts = int(nf.isStrongBoundary[0].sum())
openPts = int(nf.isOpenBoundary[0].sum())
both = int(((nf.isDOFBoundary[0] > 0) & (nf.isStrongBoundary[0] > 0)).sum())
kern = bk.kernelIsDOFBoundary(lm, 0) if hasattr(bk, 'kernelIsDOFBoundary') else nf.isDOFBoundary[0]   # (a baseline checkout has no helper)
kernPts = int((np.asarray(kern) > 0).sum())
from mpi4py import MPI
mc = comm.comm.tompi4py()
sq, nn_ = mc.allreduce(sq, MPI.SUM), mc.allreduce(int(nOwned), MPI.SUM)
mx, heldErr = mc.allreduce(mx, MPI.MAX), mc.allreduce(heldErr, MPI.MAX)
weak, strongPts, openPts, both, kernPts, nForced = (mc.allreduce(v, MPI.SUM) for v in (weak, strongPts, openPts, both, kernPts, nForced))
if comm.rank() == 0:
    print("RESULT " + json.dumps(dict(model=model, nn=nn, kinds=kinds, declare=declare, ranks=comm.size(), nSteps=nSteps,
                                      rms=(sq / nn_) ** 0.5, linf=mx, weakPts=weak, strongPts=strongPts, openPts=openPts,
                                      bothPts=both, kernelPts=kernPts, forcedDofs=nForced, heldErr=heldErr,
                                      forceStrongConditions=bool(lm.forceStrongConditions))), flush=True)
