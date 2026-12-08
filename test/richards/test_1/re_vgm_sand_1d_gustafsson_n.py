"""The Celia sand column of test_1 under GustafssonFullNewton_dt_controller with VBDF (its error estimate) and the
linear predictor: the controller whose error norm is weighted by atol + rtol |m^n| of the last accepted step
(WeightedNorm.setWeight, in ``updateTimeHistory``). The deck of the C14 round 5 hot start of those weights
(test/test_hotstart_predictor.py): a step after a hot start measures its temporal error against the weights of the
uninterrupted run only if the controller's state carries them.

Run: parun re_vgm_sand_10m_1d_p.py re_vgm_sand_1d_gustafsson_n.py -C "STABILIZATION_TYPE=0 FCT=False"
"""
import os
from proteus import *
from proteus.default_n import *
from re_vgm_sand_10m_1d_c0p1_n import *

nDTout = 200
tnList = [i * T / float(nDTout) for i in range(nDTout + 1)]
timeIntegration = VBDF
timeOrder = 2
atol_u[0] = 1.0e-5
rtol_u[0] = 1.0e-5
stepController = GustafssonFullNewton_dt_controller
nonlinearConvergenceRate_ref = 0.2
useInitialGuessPredictor = not os.environ.get("NOPREDICTOR")
stepExact = True
systemStepControllerType = SplitOperator.Sequential_MinAdaptiveModelStep
