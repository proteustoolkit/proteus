"""The Celia sand column of test_1 (1 m, 41 nodes, van Genuchten-Mualem Richards, dry start, Newton) under the
classical step controller: the step size follows the Newton iteration count and the Newton guess is the linear
predictor y^n + (y^n - y^{n-1}) (t - t^n)/dt^n. The deck of the C14 round 4 hot start of that predictor
(test/test_hotstart_predictor.py); the 37 article decks that select HeuristicNL_dt_controller with
useInitialGuessPredictor = True are this controller on larger problems.

Run: parun re_vgm_sand_10m_1d_p.py re_vgm_sand_1d_predictor_n.py -C "STABILIZATION_TYPE=0 FCT=False"
(Galerkin, backward Euler; 500 output intervals of 0.002 d, each one step of 3-6 Newton iterations).

Until C14 round 5 the predictor of HeuristicNL_dt_controller.setInitialGuess did not act: it built y^{n+1,p} in the
free unknowns and then called ``setFreeDOF(u)``, which copies the model's dofs (still y^n) back over them; the
intended ``setUnknowns(u)`` writes the unknowns into the dofs (cekees decided 2026-12-06 that it acts). It acts now:
this run with the predictor needs fewer Newton iterations than without it (``NOPREDICTOR=1``), and the controller's
state (StepControl._InitialGuessPredictorState) is what a hot start restores. ``PREDICTOR=acting`` is accepted and
ignored (round 4's ``ActingPredictor`` is the controller itself now).
"""
import os
from proteus import *
from proteus.default_n import *
from re_vgm_sand_10m_1d_c0p1_n import *

nDTout = 500
tnList = [i * T / float(nDTout) for i in range(nDTout + 1)]


if os.environ.get("NOPREDICTORSTATE"):
    # the control of the hot start test: the controller with the state a hot start restores taken away
    class stepController(HeuristicNL_dt_controller):
        state = lambda self: None
else:
    stepController = HeuristicNL_dt_controller
nonlinearIterationsFloor = 4
nonlinearIterationsCeil = 8
dtNLgrowFactor = 1.5
dtNLreduceFactor = 0.6
dtNLfailureReduceFactor = 0.5
useInitialGuessPredictor = not os.environ.get("NOPREDICTOR")  # NOPREDICTOR=1: the test's control
stepExact = True
systemStepControllerType = SplitOperator.Sequential_tnList
if os.environ.get("NLEVELS"):
    # NLEVELS=n: n levels of 21 -> 41 nodes (the coarse levels' predictor history, test_hotstart_predictor.py)
    nLevels = int(os.environ["NLEVELS"])
    nn = 41 if nLevels == 1 else 21

# In parallel LU is refused: a Krylov solve with the same tolerances on the overlapping subdomains (serial keeps LU)
if Comm.get().size() > 1:
    multilevelLinearSolver = KSP_petsc4py
    levelLinearSolver = KSP_petsc4py
    linearSmoother = None
    linear_solver_options_prefix = 'richards_'
    l_atol_res = 1.0e-13
    parallelPartitioningType = MeshParallelPartitioningTypes.node
    nLayersOfOverlapForParallel = 1
