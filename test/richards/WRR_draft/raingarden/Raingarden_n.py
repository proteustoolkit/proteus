from proteus import *
from proteus.default_n import *
from Raingarden_p import *
from proteus.default_so import *


#timeIntegration = BackwardEuler
timeIntegrator = ForwardIntegrator
stepController = HeuristicNL_dt_controller
nonlinearIterationsFloor = 6
nonlinearIterationsCeil  = 12

#timeIntegrator = ForwardIntegrator
#timeIntegration = FLCBDF
#stepController  = FLCBDF_controller
#systemStepControllerType = SplitOperator.Sequential_MinFLCBDFModelStep
nDTout = 200
DT = T/nDTout 
tnList = [0.0,1.0e-8]+[i*DT for i  in range(1,nDTout+1)]
atol_u[0] = 1.0e-3
rtol_u[0] = 1.0e-3

if not galerkin:
    timeIntegration = Richards.ThetaScheme
timeOrder = 1

dtNLgrowFactor = 2
dtNLreduceFactor = 0.5
dtNLfailureReduceFactor = 0.5
useInitialGuessPredictor= True
stepExact = True
nDTout = 201
DT = T/nDTout
tnList = [0.0,min(1.0e-6,DT/2.0)]+[i*DT for i  in range(1,nDTout+1)]






#DT = None#0.025#1.0e-1/timeScale
#nDTout = 100#int(T/DT)

femSpaces = {0:C0_AffineLinearOnSimplexWithNodalBasis}  # the nodal/edge-based Richards scheme (STABILIZATION_TYPE=2) is P1 only
#femSpaces = {0:C0_AffineQuadraticOnSimplexWithNodalBasis}

elementQuadrature = SimplexGaussQuadrature(nd,4)

elementBoundaryQuadrature = SimplexGaussQuadrature(nd-1,4)

#elementQuadrature = SimplexLobattoQuadrature(nd,1)
#
#elementBoundaryQuadrature = SimplexLobattoQuadrature(nd-1,1)

nnx=41
nny=41
nLevels = 1
triangleFlag=1 #alternating triangles
triangleOptions="pAq30Dena%f" % (0.5*(L[0]/(nnx-1))**2,)
subgridError = None

subgridError = None
#subgridError = AdvectionDiffusionReaction_ASGS(coefficients,nd,stabFlag='2',lag=True)

massLumping = False

numericalFluxType = None
numericalFluxType = Advection_DiagonalUpwind_Diffusion_IIPG_exterior #need weak for parallel and global conservation

shockCapturing = None
#shockCapturing = ResGradQuadDelayLag_SC(coefficients,nd,shockCapturingFactor=0.75,lag=True,nStepsToDelay=5)

#multilevelNonlinearSolver  = NLStarILU
#multilevelNonlinearSolver  = NLGaussSeidel
#multilevelNonlinearSolver  = NLJacobi
#multilevelNonlinearSolver  = NLNI
#multilevelNonlinearSolver  = FAS
multilevelNonlinearSolver = Newton
#multilevelLinearSolver = KSP_petsc4py

#levelNonlinearSolver = NLStarILU
#levelNonlinearSolver = FAS
levelNonlinearSolver = Newton
#levelNonlinearSolver = NLGaussSeidel
#levelNonlinearSolver = NLJacobi
#levelNonlinearSolver = KSP_petsc4py
#nonlinearSmoother = NLStarILU
#nonlinearSmoother = NLGaussSeidel

nonlinearSmoother = NLJacobi

fullNewtonFlag = True

tolFac = 0.0

nl_atol_res = 1.0e-8
# the default l_atol_res is 1.0: an absolute linear tolerance this large accepts a zero update and Newton stagnates
l_atol_res = 1.0e-3*nl_atol_res

maxNonlinearIts = 30#1001
maxLineSearches =0#5

matrix = SparseMatrix

#multilevelLinearSolver = LU
#multilevelLinearSolver = PETSc
#multilevelLinearSolver = NI
multilevelLinearSolver = KSP_petsc4py

#levelLinearSolver = LU
#levelLinearSolver = PETSc
#levelLinearSolver = MGM
levelLinearSolver = KSP_petsc4py

linearSmoother = Jacobi
linearSmoother = GaussSeidel
linearSmoother = StarILU
linearSmoother = None  # KSP_petsc4py takes the preconditioner from the PETSc options, not a proteus smoother

linTolFac = 0.001

#conservativeFlux = {0:'pwl-bdm'}
parallelPartitioningType = MeshParallelPartitioningTypes.element
#default number of layers to use > 1 with element partition means
#C0P1 methods don't need to do communication in global element assembly
#nodal partitioning does not need communication for C0P1 (has overlap 1) regardless
nLayersOfOverlapForParallel = 1