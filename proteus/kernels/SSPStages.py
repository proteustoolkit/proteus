"""The stage counter of an SSP Runge-Kutta time integrator (the ``RKEV`` classes of the kernels), as solver state.

An SSP step goes through its stages in place: ``updateStage`` adds one to ``lstage`` after each stage's solve, and
only ``updateTimeHistory`` (the step was accepted) puts it back to 0. A step that is retried (a failed solve in
this model or in a later model of the system step: ``NumericalSolution.restoreSystemStepState``) starts its first
stage with the counter where the failed attempt left it, and ``updateStage`` trips its ``lstage <= timeOrder``
assert at the last stage (or, for a model that had finished in the failed attempt, at the first one). The
integrators put it back through ``state()`` / ``set_state()``, the contract the retry restore and a hot start share;
what a stage writes besides (``u_dof_stage[1:]``, the transport's ``u_dof_old``) is written again by the stages of
the retried step before anything reads it.
"""


class SSPStageState(object):
    """Mixin for an ``SSP`` time integrator that counts its stages in ``self.lstage``: ``class RKEV(SSPStageState,
    TimeIntegration.SSP)``. ``state()`` adds ``lstage`` to what the integrator's base class carries."""

    def state(self):
        st = super(SSPStageState, self).state()
        st["lstage"] = int(self.lstage)
        return st

    def set_state(self, state):
        super(SSPStageState, self).set_state(state)
        # an archive written before the counter was part of the state: a step boundary, where it is 0
        self.lstage = int(state.get("lstage", 0))
