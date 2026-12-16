#!/usr/bin/env python
"""twophaseflow_partition_mpi.py with the level solver of the mass corrector named by CORRECTION, for test_mcorr3p_correction.py
(MCORR_MODEL=MCorr3P, the default: the 2D rising bubble with RANS3PF, VOF3P, NCLS3P, RDLS and MCorr3P) and
test_mcorr_element_solves.py (MCORR_MODEL=MCorr: the damBreakLevelSet deck with RANS2P, VOF, NCLS, RDLS and MCorr).

CORRECTION = newton (the deck's own), dg (ElementNewton), dgp0 (ElementConstantNewton), global (GlobalConstantNewton)
or none (DummyNewton), the same names as the ``correctionType`` of the vortex2D deck. After the run rank 0 writes mcorr3p.json: the solver class the model
used, the model's mass conservation error, the number of distinct values of its dofs, the largest |q_u| (the correction at the quadrature points)
over the owned elements, and for the element solves the elements where the correction is not zero (n_moved), the
largest |sum_q q_r dV| over them (max_moved_residual: 0 where the element Newton converged) and the sum over all owned elements.
"""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MCORR_MODEL", "MCorr3P")   # MCorr3P: the 2D rising bubble; MCorr: the damBreakLevelSet deck
if MODEL == "MCorr3P":
    os.environ.update(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py",
                      OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1", DIRECT="1", ATOL="1e-10", MAXITS="200",
                      FT=os.environ.get("FT", "0.004"))
    VOFMODEL = "VOF3P"
else:
    os.environ.update(DECK="damBreakLevelSet.py", OPTS="he=0.1", DIRECT="1", ATOL="1e-10", MAXITS="1000",
                      FT=os.environ.get("FT", "0.05"))
    VOFMODEL = "VOF"
sys.path.insert(0, HERE)
import numpy as np
from proteus import NumericalSolution as NS
from proteus import Comm
from proteus.kernels import MCorr, MCorr3P
from proteus.NonlinearSolvers import NLNI

KERNEL = MCorr3P if MODEL == "MCorr3P" else MCorr
CLASSES = {"dg": KERNEL.ElementNewton, "dgp0": KERNEL.ElementConstantNewton, "global": KERNEL.GlobalConstantNewton,
           "none": KERNEL.DummyNewton}


def _is(level_model, name):
    return type(level_model).__module__.rsplit(".", 1)[-1] == name
CORRECTION = os.environ.get("CORRECTION", "newton")
_init = NS.NS_base.__init__


def init(self, so, pList, nList, *args, **kwargs):
    if CORRECTION in CLASSES:
        for p, n in zip(pList, nList):
            if getattr(p.LevelModelType, "__module__", "").rsplit(".", 1)[-1] == MODEL:
                n.multilevelNonlinearSolver = NLNI
                n.levelNonlinearSolver = CLASSES[CORRECTION]
    return _init(self, so, pList, nList, *args, **kwargs)


NS.NS_base.__init__ = init
_BEFORE = {}   # the element sums of the residual with no correction at all (u = 0), of the last element solve


def _with_before(name):
    """Wrap LevelModel.elementSolve / elementConstantSolve: a first call with maxIts = 0 (the C++ loop does not enter its Newton) leaves
    the residual at u = 0 in q_r; its element sums are the imbalance the solve starts from."""
    original = getattr(KERNEL.LevelModel, name)

    def wrapped(self, u, r):
        maxIts = self.maxIts
        self.maxIts = 0
        try:
            original(self, u, r)
        finally:
            self.maxIts = maxIts
        _BEFORE["q_r"] = self.q[("r", 0)].copy()
        return original(self, u, r)
    setattr(KERNEL.LevelModel, name, wrapped)


if CORRECTION in ("dg", "dgp0"):
    _with_before("elementSolve" if CORRECTION == "dg" else "elementConstantSolve")
_calc = NS.NS_base.calculateSolution


def calc(self, *a, **k):
    r = _calc(self, *a, **k)
    m = [m for m in self.modelList if _is(m.levelModelList[-1], MODEL)][0]
    mc = m.levelModelList[-1]
    # the element sums of the residual at the quadrature points (q_r dV): the element solves ('dg', 'dgp0') drive them to zero
    # in the elements that have a root, and only there (an element outside the smoothed Heaviside band is left at 0)
    vm = [m for m in self.modelList if _is(m.levelModelList[-1], VOFMODEL)][0].levelModelList[-1]
    er = (mc.q[("r", 0)] * vm.q["dV"]).sum(axis=1)[:mc.mesh.nElements_owned]
    moved = np.abs(mc.q[("u", 0)]).max(axis=1)[:mc.mesh.nElements_owned] > 0
    comm = Comm.get()
    nOwned = mc.mesh.nElements_owned
    sum_abs = float(comm.globalSum(float(np.abs(er).sum())))
    before = {}
    if "q_r" in _BEFORE:
        er0 = (_BEFORE["q_r"] * vm.q["dV"]).sum(axis=1)[:nOwned]
        before = dict(sum_abs_before=float(comm.globalSum(float(np.abs(er0).sum()))),
                      sum_before=float(comm.globalSum(float(er0.sum()))))
    n_moved = int(comm.globalSum(int(moved.sum())))
    max_moved = float(comm.globalMax(float(np.abs(er[moved]).max()) if moved.any() else 0.0))
    sum_er = float(comm.globalSum(float(er.sum())))
    qu_max = float(comm.globalMax(float(np.abs(mc.q[("u", 0)][:mc.mesh.nElements_owned]).max())))
    if Comm.get().rank() == 0:
        with open("mcorr3p.json", "w") as f:
            json.dump(dict(solver=type(m.solver.solverList[-1]).__name__,
                           mass_error=float(mc.coefficients.massConservationError),
                           finite=bool(np.isfinite(mc.u[0].dof).all()),
                           distinct=int(len(np.unique(mc.u[0].dof[:mc.mesh.nNodes_owned]))),
                           qu_max=qu_max,
                           n_moved=n_moved, max_moved_residual=max_moved, sum_residual=sum_er,
                           sum_abs_residual=sum_abs, **before), f)
    return r


NS.NS_base.calculateSolution = calc
runpy.run_path(os.path.join(HERE, "twophaseflow_partition_mpi.py"), run_name="__main__")
