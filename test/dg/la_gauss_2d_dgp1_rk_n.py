"""la_gauss_2d_dgp1_n.py (RKDG P1, LinearSSPRKintegration, SSPRKNewton) that also runs under mpiexec: the same numerics with
the linear solves of the block-diagonal DG mass matrix done by a Krylov solve on the element partition
(test/test_hotstart_rk.py, C14 round 4)."""
from proteus import *
from proteus.default_n import *
from la_gauss_2d_dgp1_n import *

if Comm.get().size() > 1:
    multilevelLinearSolver = KSP_petsc4py
    levelLinearSolver = KSP_petsc4py
    linearSmoother = None
    linear_solver_options_prefix = 'dg_'
    l_atol_res = 1.0e-13
    parallelPartitioningType = MeshParallelPartitioningTypes.element
    nLayersOfOverlapForParallel = 1
