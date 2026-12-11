#!/usr/bin/env python
"""Richards (Gardner closure, steady) with a different boundary kind on each wall of the unit square (C12). Run by
test_richards_boundary_kinds.py, serially and under mpiexec.

The Gardner closure K = Ks exp(alpha psi) linearises Richards' equation in the Kirchhoff variable hbar = exp(alpha psi): the
steady solution for gravity g (a unit vector, flow q = -K (grad psi - g)) that varies along s = -g.x only is

    hbar(s) = C + D exp(-alpha s),     psi = ln(hbar) / alpha,

an exact nonlinear solution of the steady problem (K varies 6x over the square). Its data is exact on every wall, so each way of
imposing it has to give the answer of the scheme. The model starts from the exact solution and takes implicit steps of 1e4 to its
discrete steady state (Newton at each step).

Environment: KINDS (left=strong,bottom=weak,right=none,top=none: a wall left out has no condition; `bare` = a bare function in a
declared setter), SEEPAGE (a wall name: a seepage face, the kernel's own switch between psi = 0 and no flux; the exact solution does
not hold there, so rms is only a number to compare across ranks; NOHANDBACK=1 is the control, the behaviour before C0 round 22),
ORACLE (1: serial only, the Jacobian against finite differences at a state of psi ~ 0 +- 0.01, where the seepage faces flip), STAB / FCT (the Richards scheme, default 0 / 0; the edge-based
schemes apply a seepage face's row through the transport matrix), SEEPAGE_SET (Coefficients' seepage_active_set: auto | lagged | newton), DECLARE (0: a plain setter, the kinds are not read), ALL (strong: coefficients.forceStrongConditions, every
Dirichlet face strong: the legacy path), ANGLE (degrees of the gravity from -y toward +x; 0 = vertical, the left and right walls
then carry no flux and may be 'none'), NN (nodes per side), PART_TYPE (node | element), NSTEPS.
Rank 0 prints one line ``RESULT {json}``.
"""
import json
import os
import sys

from proteus import runtime
comm = runtime.start()
from proteus import Profiling
Profiling.logLevel = int(os.environ.get('LOGLEVEL', '1'))

import numpy as np
from petsc4py import PETSc
from proteus import (BoundaryKinds as bk, Domain, FemTools, MeshTools, NumericalFlux, NumericalSolution, Quadrature, default_s,
                     defaults)
from proteus.LinearAlgebraTools import SparseMatrix
from proteus.LinearSolvers import KSP_petsc4py
from proteus.NonlinearSolvers import Newton
from proteus.TimeIntegration import BackwardEuler
from proteus.StepControl import FixedStep
from proteus.kernels import Richards

nn = int(os.environ.get("NN", "21"))
nSteps = int(os.environ.get("NSTEPS", "3"))
angle = np.radians(float(os.environ.get("ANGLE", "0")))
kinds = dict(kv.split("=") for kv in os.environ.get("KINDS", "bottom=strong,top=weak,left=none,right=none").split(",") if kv)
declare = os.environ.get("DECLARE", "1") == "1"
allStrong = os.environ.get("ALL") == "strong"
part = {"element": MeshTools.MeshParallelPartitioningTypes.element,
        "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
DT = 1.0e4
seepWall = os.environ.get("SEEPAGE")
if os.environ.get("NOHANDBACK"):
    Richards.HAND_BACK_SEEPAGE_FLIPS = False

ALPHA, C, D = 3.0, 0.1, 0.8
gvec = np.array([-np.sin(angle), -np.cos(angle), 0.0])      # unit; the flow is q = -K (grad psi - g)
nvec = -gvec[:2]


def psi_exact(x, t=0.0):
    s = x[..., 0] * nvec[0] + x[..., 1] * nvec[1]
    return np.log(C + D * np.exp(-ALPHA * s)) / ALPHA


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
    g = lambda x, t: float(psi_exact(np.asarray(x)))
    if k == "bare" or not declare:
        return g
    return _kind[k](g)


o = domain.MeshOptions
o.nnx = o.nny = nn
o.nnz = 1
o.triangleFlag = 0
o.parallelPartitioningType = part
o.nLayersOfOverlapForParallel = 1

KsTypes = np.ones((2, 2), 'd')
seepage = (lambda flag: int(tag.get(flag) == seepWall)) if seepWall else None
p = defaults.Physics_base(nd=2, name="richards_kinds")
p.domain = domain
p.LevelModelType = Richards.LevelModel
p.coefficients = Richards.Coefficients(2, KsTypes, np.zeros(2), np.full(2, ALPHA), np.zeros(2), np.ones(2),
                                       gravity=gvec, density=1.0, beta=0.0, diagonal_conductivity=True, PSK_type='Gardner',
                                       penalty_constant=2.0, penalty_power=1.0, STABILIZATION_TYPE=int(os.environ.get("STAB", "0")),
                                       LUMPED_MASS_MATRIX=False, FCT=os.environ.get("FCT", "0") == "1", forceStrongConditions=allStrong,
                                       getSeepageFace=seepage, seepage_active_set=os.environ.get("SEEPAGE_SET", "auto"),
                                       diagnostics=('boundary_flux',) if os.environ.get("DIAG") else ())


class Exact(object):
    def uOfXT(self, x, t):
        return float(psi_exact(np.asarray(x)))


p.initialConditions = {0: Exact()}
p.analyticalSolution = {0: Exact()}
p.dirichletConditions = {0: bk.declare(dirichlet) if declare else dirichlet}
p.advectiveFluxBoundaryConditions = {0: lambda x, flag: None}
p.diffusiveFluxBoundaryConditions = {0: {}}
p.fluxBoundaryConditions = {0: "noFlow"}

n = defaults.Numerics_base()
n.timeIntegration = BackwardEuler
n.timeOrder = 1
n.stepController = FixedStep
n.DT = DT
n.femSpaces = {0: FemTools.C0_AffineLinearOnSimplexWithNodalBasis}
n.elementQuadrature = Quadrature.SimplexGaussQuadrature(2, 3)
n.elementBoundaryQuadrature = Quadrature.SimplexGaussQuadrature(1, 3)
n.multilevelNonlinearSolver = n.levelNonlinearSolver = Newton
n.fullNewtonFlag = True
n.nl_atol_res = 1.0e-11
n.tolFac = 0.0
n.maxNonlinearIts = 30
n.maxLineSearches = 0
n.matrix = SparseMatrix
n.numericalFluxType = NumericalFlux.Richards_IIPG_exterior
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

so = defaults.System_base(name="richards_kinds", pnList=[(p, n)], sList=[default_s])
so.tnList = [0.0] + [DT * (k + 1) for k in range(nSteps)]
ns = NumericalSolution.NS_base(so, [p], [n], so.sList, runtime.RunOptions())
ns.calculateSolution("richards_kinds")

lm = ns.modelList[0].levelModelList[-1]
oracle = None
if os.environ.get("ORACLE"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jacobian_oracle
    oracle = jacobian_oracle.check_model(lm)
straddle = None
if os.environ.get("STRADDLE"):
    # The Jacobian against finite differences at a state on the switch of one seepage-face point (serial). c* is where u + c e_n0
    # (n0 a node of the first seepage face) flips that point from closed to open; at u(c*) the coefficients' decision is at its kink.
    # Newton mode decides from the iterate, so the residual jumps inside the finite-difference stencil; lagged mode decides from the
    # accepted state (set to c* + 1e-9 or c* - 1e-9: the point open, then closed), so the residual is smooth at u(c*) on both sides.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jacobian_oracle
    nfs = lm.numericalFlux
    seepFaces = np.nonzero(np.asarray(lm.coefficients.isSeepageFace))[0]
    ebNE0 = int(seepFaces[0])
    n0 = int(lm.mesh.elementBoundaryNodesArray[lm.mesh.exteriorElementBoundariesArray[ebNE0]][0])
    u0 = np.array(lm.u[0].dof)
    r0 = np.zeros(lm.dim)

    def flag(v, mode):
        lm.coefficients.seepage_active_set = mode
        lm.u_seepage_old = v.copy()
        lm.u[0].dof[:] = v
        lm.getResidual(v, r0)
        return int(nfs.isDOFBoundary[0][ebNE0, 0])

    def at(c):
        v = u0.copy()
        v[n0] += c
        return v

    lo, hi = -2.0, 2.0
    assert flag(at(lo), "lagged") != flag(at(hi), "lagged"), "no switch of the seepage point in [-2, 2]"
    fl = flag(at(lo), "lagged")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if flag(at(mid), "lagged") == fl:
            lo = mid
        else:
            hi = mid
    cstar = 0.5 * (lo + hi)
    straddle = {"cstar": cstar}
    for name, mode, cold in (("newton", "newton", None), ("lagged_open", "lagged", hi + 1.0e-9), ("lagged_closed", "lagged", lo - 1.0e-9)):
        lm.coefficients.seepage_active_set = mode
        lm.u[0].dof[:] = at(cstar)
        if cold is not None:
            lm.u_seepage_old = at(cold)
        rec = jacobian_oracle.check_model(lm, perturb=0.0)
        straddle[name] = {"maxErr": rec.get("maxErr"), "flag": int(nfs.isDOFBoundary[0][ebNE0, 0])}
mesh = lm.mesh
dof = np.asarray(lm.u[0].dof)
X = np.asarray(mesh.nodeArray)
nOwned = mesh.nNodes_owned
err = dof[:nOwned] - psi_exact(X[:nOwned, :2])
sq, mx = float(np.sum(err ** 2)), float(np.abs(err).max())
nf = lm.numericalFlux
force = lm.dirichletConditionsForceDOF.get(0) if lm.dirichletConditionsForceDOF else None
nForced = len(force.DOFBoundaryConditionsDict) if force is not None else 0
heldErr = 0.0
if force is not None:
    for dofN, g in force.DOFBoundaryConditionsDict.items():
        heldErr = max(heldErr, abs(dof[dofN] - g(force.DOFBoundaryPointDict[dofN], 0.0)))
seepOn = int(((nf.isDOFBoundary[0] > 0) & (np.asarray(lm.coefficients.isSeepageFace)[:, None] > 0)).sum()) if seepWall else 0
weak = int(nf.isDOFBoundary[0].sum())
strongPts = int(nf.isStrongBoundary[0].sum())
openPts = int(nf.isOpenBoundary[0].sum())
both = int(((nf.isDOFBoundary[0] > 0) & (nf.isStrongBoundary[0] > 0)).sum())
diagPts = None
if os.environ.get("DIAG"):
    # the boundary mass balance diagnostic (it reads isDOFBoundary): the number of Dirichlet face points it reports
    import re
    seen = []
    Richards.logEvent = lambda msg, *a, **k: seen.append(msg)
    lm._bc_dbg_t = None
    lm._logBoundaryFluxSplit()
    found = [re.search(r"DIRICHLET\((\d+) qp\)", m) for m in seen]
    diagPts = int(found[-1].group(1)) if found and found[-1] else -1
kernPts = int((np.asarray(bk.kernelIsDOFBoundary(lm, 0)) > 0).sum())
its = lm.nonlinear_function_jacobian_evaluations
from mpi4py import MPI
mc = comm.comm.tompi4py()
sq, nn_ = mc.allreduce(sq, MPI.SUM), mc.allreduce(int(nOwned), MPI.SUM)
mx, heldErr = mc.allreduce(mx, MPI.MAX), mc.allreduce(heldErr, MPI.MAX)
weak, strongPts, openPts, both, kernPts, nForced, seepOn = (mc.allreduce(v, MPI.SUM) for v in (weak, strongPts, openPts, both, kernPts, nForced, seepOn))
norm2 = float(mc.allreduce(float(np.sum(dof[:nOwned] ** 2)), MPI.SUM))
if comm.rank() == 0:
    print("RESULT " + json.dumps(dict(nn=nn, kinds=kinds, declare=declare, ranks=comm.size(), angle=float(os.environ.get("ANGLE", "0")),
                                      rms=(sq / nn_) ** 0.5, linf=mx, weakPts=weak, strongPts=strongPts, openPts=openPts,
                                      bothPts=both, kernelPts=kernPts, forcedDofs=nForced, heldErr=heldErr, jacobianEvals=its, diagPts=diagPts, seepage=seepWall, seepageOnPts=seepOn, norm2=norm2,
                                      straddle=straddle,
                                      oracle=None if oracle is None else {k: oracle.get(k) for k in ('maxErr', 'worstBlock', 'maxErrAll', 'h', 'nForced', 'ndof')},
                                      forceStrongConditions=bool(getattr(lm, "forceStrongConditions", lm.coefficients.forceStrongConditions)))), flush=True)
