#!/usr/bin/env python
"""Run a step_retry_mpi.py deck (DIR, SO, DECK, OPTS, FT ... as there) and, after the run, difference every model's Jacobian
(jacobian_oracle.check_all). Writes jacobian_oracle.json in the working directory. JAC_H, JAC_PERTURB, JAC_MAXDOF set the
step, the perturbation (fraction of each component's range) and the largest model checked. Run serially in an empty directory."""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jacobian_oracle
import proteus.NumericalSolution as NS

_calculateSolution = NS.NS_base.calculateSolution
_init = NS.NS_base.__init__
KINDS = os.environ.get("JAC_KINDS", "")   # weak | strong | none | mixed: every Dirichlet face of a kinds-capable model declared so


_THIRDS = [0.0, 1.0]   # x[0] range of the domain, set from the first deck's domain in init()


def _kind(mode, flag, x=None):
    """mixed: weak on the first third of the domain in x, strong on the middle one, none on the last (a face is small, so its points agree
    but for the faces that straddle a third)."""
    if mode != "mixed":
        return mode
    t = (x[0] - _THIRDS[0]) / (_THIRDS[1] - _THIRDS[0])
    return ("weak", "strong", "none")[min(2, max(0, int(3.0 * t - 1.0e-9)))]


def _kinded(setter, mode):
    from proteus import BoundaryKinds as bk

    def declared(x, flag):
        g = setter(x, flag)
        if g is None or isinstance(g, tuple):
            return g
        kind = _kind(mode, flag, x)
        return bk.OPEN if kind == "none" else (bk.strong(g) if kind == "strong" else bk.weak(g))
    return bk.declare(declared)


def _open_has_no_flux(setter, mode):
    """A face declared open carries no flux datum either."""
    return lambda x, flag: None if _kind(mode, flag, x) == "none" else setter(x, flag)


def init(self, so, pList, nList, *args, **kwargs):
    if KINDS:
        dom = pList[0].domain
        if hasattr(dom, "L") and hasattr(dom, "x"):
            _THIRDS[:] = [dom.x[0], dom.x[0] + dom.L[0]]
        for p in pList:
            if getattr(getattr(p, "LevelModelType", None), "implementsBoundaryKinds", False) and type(p.LevelModelType).__dict__ is not None:
                lm = p.LevelModelType
                if not bool(lm.__dict__.get("implementsBoundaryKinds", False)):
                    continue
                p.dirichletConditions = {ci: (_kinded(s, KINDS) if s is not None else None) for ci, s in p.dirichletConditions.items()}
                if KINDS in ("none", "mixed"):
                    p.advectiveFluxBoundaryConditions = {ci: (_open_has_no_flux(s, KINDS) if callable(s) else s) for ci, s in p.advectiveFluxBoundaryConditions.items()}
                    p.diffusiveFluxBoundaryConditions = {ci: {ck: _open_has_no_flux(s, KINDS) for ck, s in d.items()} for ci, d in p.diffusiveFluxBoundaryConditions.items()}
    out = _init(self, so, pList, nList, *args, **kwargs)
    if os.environ.get("JAC_USEEXACT_LATE"):
        # useExact set AFTER the models were built (the Jacobian's sparsity pattern has no slots for the ghost couplings): 'noguard' switches
        # RANS2P's refusal (LevelModel._checkUseExactUnchanged) off to measure what the guard prevents
        for m in self.modelList:
            for lm in m.levelModelList:
                if hasattr(lm, "_checkUseExactUnchanged"):
                    lm.coefficients.useExact = True
                    if os.environ.get("JAC_BALL_RADIUS"):
                        lm.coefficients.ball_radius[:] = float(os.environ["JAC_BALL_RADIUS"])
                    if os.environ["JAC_USEEXACT_LATE"] == "noguard":
                        lm._checkUseExactUnchanged = lambda: None
    if os.environ.get("JAC_VOF_CUT") in ("late", "noguard"):
        # VOF's useExact_s set AFTER the models were built (the pattern has no slots for the ghost couplings of its cut cells): 'noguard'
        # switches VOF's refusal (LevelModel._checkUseExactUnchanged) off to measure what the guard prevents
        from proteus.kernels import VOF as _VOF
        for m in self.modelList:
            for lm in m.levelModelList:
                if isinstance(lm, _VOF.LevelModel):
                    lm.coefficients.useExact_s = True
                    if os.environ["JAC_VOF_CUT"] == "noguard":
                        lm._checkUseExactUnchanged = lambda: None
    return out


NS.NS_base.__init__ = init

if os.environ.get("JAC_VOF_CUT"):
    # VOF's cut cells (test_cut_cell_flag_guards.py has only the unit test): the sharp solid of RANS2P's ball (JAC_BALL_CENTER x,y,z and
    # JAC_BALL_RADIUS, RANS2P useExact from construction) and VOF.Coefficients useExact_s=True from construction ('1') or set after the
    # models were built ('late': refused, 'noguard': what the refusal prevents)
    from proteus.kernels import VOF as _VOF
    _vof_coefficients_init = _VOF.Coefficients.__init__

    def _vof_exact_init(self, *args, **kwargs):
        kwargs["useExact_s"] = os.environ["JAC_VOF_CUT"] == "1"
        _vof_coefficients_init(self, *args, **kwargs)
    _VOF.Coefficients.__init__ = _vof_exact_init

if os.environ.get("JAC_BALL_CENTER"):
    # a ball as the immersed solid of a deck that has none: the RANS2P coefficients are built with it
    import numpy as _np
    from proteus.kernels import RANS2P as _RANS2P
    _rans2p_init = _RANS2P.Coefficients.__init__

    def _ball_init(self, *args, **kwargs):
        centre = [float(v) for v in os.environ["JAC_BALL_CENTER"].split(",")]
        kwargs.update(nParticles=1, use_ball_as_particle=1, ball_center=_np.array([centre]),
                      ball_radius=_np.array([[float(os.environ["JAC_BALL_RADIUS"])]]),
                      ball_velocity=_np.zeros((1, 3)), ball_angular_velocity=_np.zeros((1, 3)))
        _rans2p_init(self, *args, **kwargs)
    _RANS2P.Coefficients.__init__ = _ball_init

if os.environ.get("JAC_CUT_LATE"):
    # the cut-cell flags of ADR (embeddedBoundary / immersedBoundary) read as False while the models are built and as set afterwards: the
    # Jacobian's sparsity pattern has no slots for the ghost couplings (what ADR.LevelModel._checkCutCellsUnchanged refuses; the value
    # 'noguard' switches the refusal off to measure what it prevents)
    from proteus.kernels import ADR as _ADR
    _lm_init = _ADR.LevelModel.__init__

    def _late_init(self, uDict, phiDict, testSpaceDict, matType, dofBoundaryConditionsDict, dofBoundaryConditionsSetterDict, coefficients,
                   *args, **kwargs):
        flags = (coefficients.embeddedBoundary, coefficients.immersedBoundary)
        coefficients.embeddedBoundary = coefficients.immersedBoundary = False
        try:
            _lm_init(self, uDict, phiDict, testSpaceDict, matType, dofBoundaryConditionsDict, dofBoundaryConditionsSetterDict, coefficients,
                     *args, **kwargs)
        finally:
            coefficients.embeddedBoundary, coefficients.immersedBoundary = flags
        if os.environ["JAC_CUT_LATE"] == "noguard":
            self._checkCutCellsUnchanged = lambda: None
    _ADR.LevelModel.__init__ = _late_init

if os.environ.get("JAC_USEEXACT"):
    # RANS2P's sharp interface (the cut-cell branches): from construction on, since the sparsity pattern (Transport.hasCutCells, the ghost
    # penalty's couplings across faces) is built with the model
    from proteus.kernels import RANS2P
    _coefficients_init = RANS2P.Coefficients.__init__

    def _exact_init(self, *args, **kwargs):
        kwargs["useExact"] = True
        if os.environ.get("JAC_SURFACE_ORDER"):   # the order of the particle surface weight (C0 round 29)
            kwargs["particle_surface_order"] = int(os.environ["JAC_SURFACE_ORDER"])
        _coefficients_init(self, *args, **kwargs)
        if os.environ.get("JAC_BALL_RADIUS"):
            self.ball_radius[:] = float(os.environ["JAC_BALL_RADIUS"])
        if os.environ.get("JAC_BALL_VELOCITY"):
            self.ball_velocity[:, :] = 0.0
            for k, v in enumerate(os.environ["JAC_BALL_VELOCITY"].split(",")):
                self.ball_velocity[:, k] = float(v)
    RANS2P.Coefficients.__init__ = _exact_init

def calculateSolution(self, *args, **kwargs):
    out = _calculateSolution(self, *args, **kwargs)
    recs = jacobian_oracle.check_all(self, h=float(os.environ.get("JAC_H", "1e-6")), perturb=float(os.environ.get("JAC_PERTURB", "1e-2")),
                                     maxdof=int(os.environ.get("JAC_MAXDOF", "3000")))
    with open("jacobian_oracle.json", "w") as f:
        json.dump(recs, f, indent=1, sort_keys=True)
    if os.environ.get("JAC_POST"):   # a script to run on the finished run (a debugging hook): sees ns, recs
        exec(compile(open(os.environ["JAC_POST"]).read(), os.environ["JAC_POST"], "exec"), dict(ns=self, recs=recs, jacobian_oracle=jacobian_oracle))
    return out


NS.NS_base.calculateSolution = calculateSolution
if os.environ.get("JAC_SCRIPT"):
    # a case that builds its own NumericalSolution (a file next to this one, run as __main__ in the working directory): the
    # ElastoPlastic kernel, whose decks are in-process scripts and not parun decks
    sys.path.insert(0, HERE)
    runpy.run_path(os.path.join(HERE, os.environ["JAC_SCRIPT"]), run_name="__main__")
else:
    runpy.run_path(os.path.join(HERE, "step_retry_mpi.py"), run_name="__main__")
