"""The Celia sand column of test_1 (1 m, 41 nodes, van Genuchten-Mualem Richards, dry start, Newton) under the
classical step controller: the step size follows the Newton iteration count and the Newton guess is the linear
predictor y^n + (y^n - y^{n-1}) (t - t^n)/dt^n. The deck of the C14 round 4 hot start of that predictor
(test/test_hotstart_predictor.py); the 37 article decks that select HeuristicNL_dt_controller with
useInitialGuessPredictor = True are this controller on larger problems.

Run: parun re_vgm_sand_10m_1d_p.py re_vgm_sand_1d_predictor_n.py -C "STABILIZATION_TYPE=0 FCT=False"
(Galerkin, backward Euler; 500 output intervals of 0.002 d, each one step of 3-6 Newton iterations).

The predictor of HeuristicNL_dt_controller.setInitialGuess does not act in the class as it is: it builds
y^{n+1,p} in the free unknowns and then calls ``setFreeDOF(u)``, which copies the model's dofs (still y^n) back over
them (``Transport.setFreeDOF``: "set the free DOF from the global DOF"); the intended ``setUnknowns(u)`` writes the
unknowns into the dofs. This run with and without the predictor is bit for bit the same (u(T), every iteration
count), so the controller as it stands needs no predictor state from a hot start. ``PREDICTOR=acting`` in the
environment selects ``ActingPredictor``, the same controller with ``setUnknowns``, which is what the state the
controller now carries (StepControl._InitialGuessPredictorState) is for: the test runs both.
"""
import os
from proteus import *
from proteus.default_n import *
from re_vgm_sand_10m_1d_c0p1_n import *

nDTout = 500
tnList = [i * T / float(nDTout) for i in range(nDTout + 1)]


class ActingPredictor(HeuristicNL_dt_controller):
    """HeuristicNL_dt_controller whose predictor reaches the nonlinear solve (setUnknowns instead of setFreeDOF)."""

    def setInitialGuess(self, uList, rList):
        if self.useInitialGuessPredictor and self.predictorHistoryIsValid:
            for m, r, u, un, unm1 in zip(self.model.levelModelList, rList, uList, self.uListSave, self.unm1ListSave):
                u[:] = un[:]
                u -= unm1
                u *= (self.t_model - self.t_model_last) / (self.dt_nm1 + 1.0e-16)
                u += un
                m.setUnknowns(u)
                m.getResidual(u, r)


if os.environ.get("NOPREDICTORSTATE"):
    # the control of the hot start test: the acting predictor with the state a hot start restores taken away
    ActingPredictor.state = lambda self: None
stepController = ActingPredictor if os.environ.get("PREDICTOR") == "acting" else HeuristicNL_dt_controller
nonlinearIterationsFloor = 4
nonlinearIterationsCeil = 8
dtNLgrowFactor = 1.5
dtNLreduceFactor = 0.6
dtNLfailureReduceFactor = 0.5
useInitialGuessPredictor = not os.environ.get("NOPREDICTOR")  # NOPREDICTOR=1: the test's control
stepExact = True
systemStepControllerType = SplitOperator.Sequential_tnList

# In parallel LU is refused: a Krylov solve with the same tolerances on the overlapping subdomains (serial keeps LU)
if Comm.get().size() > 1:
    multilevelLinearSolver = KSP_petsc4py
    levelLinearSolver = KSP_petsc4py
    linearSmoother = None
    linear_solver_options_prefix = 'richards_'
    l_atol_res = 1.0e-13
    parallelPartitioningType = MeshParallelPartitioningTypes.node
    nLayersOfOverlapForParallel = 1
