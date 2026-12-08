#!/usr/bin/env python
"""Run a script with one failed nonlinear solve forced, so that a step is retried (C0 round 21).

    RETRY_CALL=5 python retry_inject.py SCRIPT [ARGS...]

``RETRY_CALL`` is the 1-based number of the ``solveMultilevel`` call that is reported as failed (the solve itself
runs first, so the dofs are what a failed Newton leaves, not the step's start); calls are counted over every model,
or over the models whose name contains ``RETRY_MODEL`` when that is set. Without ``RETRY_CALL`` nothing is injected
(the control run). ``RETRY_KEEPDT=1`` keeps the step size across the retry (the controllers halve it, and a run with
half a step cannot be compared with the run without the failure): the retried step is then the failed step again,
and its end must be the end of the run that never failed, bit for bit, when every kernel state it carries was put
back. ``RETRY_NOSTAGE=1`` is the control for the SSP integrators: their stage counter is not put back (the state
before C0 round 21).

The script runs in this process (``runpy``), after the hooks are in, so a driver that starts ``parun`` itself
(test/vos_partition_mpi.py, ...) is covered. ``retry_inject.txt`` in the working directory says what happened (and ``dofs_rank<r>.npz`` has the final dofs):
``failures`` (injected solves), ``retries`` (calls of the step controller's retryStep_solverFailure), ``calls``.
"""
import os
import runpy
import sys

from proteus import NonlinearSolvers, NumericalSolution, StepControl

counts = {"calls": 0, "failures": 0, "retries": 0}
call = int(os.environ.get("RETRY_CALL", "0"))
only = os.environ.get("RETRY_MODEL")

def _wrap(cls):
    solve = cls.solveMultilevel

    def solveMultilevel(self, *args, **kwargs):
        failed = solve(self, *args, **kwargs)
        if hasattr(self, "levelModelList"):
            name = self.levelModelList[-1].name
        else:                                               # a multilevel solver: its finest level's model
            name = getattr(getattr(getattr(self, "solverList", [None])[-1], "F", None), "name", "")
        if only is None or only in str(name):
            counts["calls"] += 1
            if call and counts["calls"] == call:
                counts["failures"] += 1
                return True
        return failed
    cls.solveMultilevel = solveMultilevel


_wrap(NonlinearSolvers.MultilevelNonlinearSolver)
if "solveMultilevel" in vars(NonlinearSolvers.NLNI):
    _wrap(NonlinearSolvers.NLNI)


def _wrap_retry(cls):
    """Count the calls of ``cls.retryStep_solverFailure`` (and keep the step size across it with RETRY_KEEPDT): the base class's, and the
    ones the controllers that override it have (HeuristicNL_dt_controller, ...)."""
    _retry = cls.__dict__["retryStep_solverFailure"]

    def retryStep_solverFailure(self):
        dt = self.dt_model
        retry = _retry(self)
        counts["retries"] += 1
        if os.environ.get("RETRY_KEEPDT"):
            self.dt_model = dt
            self.set_dt_allLevels()
        return retry
    cls.retryStep_solverFailure = retryStep_solverFailure


for _name in dir(StepControl):
    _cls = getattr(StepControl, _name)
    if isinstance(_cls, type) and issubclass(_cls, StepControl.SC_base) and "retryStep_solverFailure" in _cls.__dict__:
        _wrap_retry(_cls)


if os.environ.get("RETRY_NOSTAGE"):
    from proteus.kernels import SSPStages
    SSPStages.SSPStageState.set_state = lambda self, state: super(SSPStages.SSPStageState, self).set_state(state)


_instances = []
_init = NumericalSolution.NS_base.__init__


def _remember(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    _instances.append(self)


NumericalSolution.NS_base.__init__ = _remember


def report():
    """retry_inject.txt, and ``dofs_rank<r>.npz``: every model's dofs at the end of the run, for the comparison."""
    import numpy
    from proteus import Comm
    if _instances:
        dofs = {}
        for m in _instances[-1].modelList:
            for ci, u in m.levelModelList[-1].u.items():
                dofs["%s_%d" % (m.name, ci)] = numpy.array(u.dof)
        numpy.savez("dofs_rank%d.npz" % Comm.get().rank(), **dofs)
    if Comm.get().rank() == 0:
        with open("retry_inject.txt", "w") as f:
            f.write("calls %(calls)d failures %(failures)d retries %(retries)d\n" % counts)


import atexit
atexit.register(report)

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
