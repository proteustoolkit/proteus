#!/usr/bin/env python
"""A deck (by default a test/TwoPhaseFlow one: DECK=fillingTank.py, CLSVOF + RANS3PF projection scheme, or
damBreakLevelSet.py, RANS2P + VOF + NCLS + RDLS + MCorr, at he=0.1 to t=0.05), for test_step_retry.py.

Run serially in an empty directory; leaves u.csv (every model's dofs, sorted by (100 * model + component, x, y, z):
key, x, y, z, value), accepted.txt (the accepted system times), retries.txt (how many system steps were retried) and
the deck's own history files. ATOL=a sets every model's nonlinear atol to a (linear a/100); without it the deck's
tolerances apply; MAXITS=n raises every model's maxNonlinearIts to n.
FAILFROM=1 (with FAILAT=n) fails the n-th and every later solve of FAILMODEL (a model that never recovers).
FAILMODEL=<name prefix> and FAILAT=n report the n-th solve of that model as failed (after solving it), so the system
step is cut and retried; FAILSTEP=n instead counts the model's steps, whatever its nonlinear solver (FAILAT counts a
TwoStageNewton's stages: an odd n fails a first stage, which skips the second). REPLAYDT=<steps.txt> replays the accepted steps' dts bit for bit. REPLAY=<file> makes the system step
land on the times in the file instead of choosing them (so.systemStepSchedule, the first step included), which gives
the run a failure-free run with the same steps. NORESTORE=1 turns off the restore before a retry, NOTMODELRESTORE=1
only its t_model_last part. NANDT=n makes the n-th system step the controller chooses nan (NANDTRANK=r: on rank r
only); NOTIMECHECK=1 turns off the stepping loop's time check (NS_base._checkStepTimes). accepted.txt and
retries.txt are written also when the run stops on a StepTimeError (u.csv is not). SYSTEMCONTROLLER=<class of proteus.SplitOperator> runs the deck under that
system step controller (Sequential_MinAdaptiveModelStep_SS has no deck of its own).
RAISERANK=r raises a ValueError on rank r only, at its first archive write (NS_base.archiveInitialSolution), as one
rank's Archiver did in a 4096-rank run whose other ranks then waited in a collective until the wall time ran out.
FT and OPTS set the final time and the deck's other options, DTOUT the archive interval (default FT);
LATOLLOG=file writes every model's l_atol_res and nl_atol_res; SLOWARCHIVE=s makes every archive write s seconds slower; WALLLIMIT=hh:mm:ss passes --wall-limit; STATEEVERY=n passes --state-every n; CRASHAFTERFRAME=k kills the run after its frame k; ARCHIVEFLAG=user|sequence|model sets so.archiveFlag (a frame per output interval, per system step, per model step); STATEMODE=dofs passes --state-mode dofs; WALLSTEPS=n (WALLCOST=s: a checkpoint is taken to cost s of those seconds, default 0) stops the run at the step boundary after its n-th accepted system step, for its wall limit; HOTSTART=t hot-starts from the archive the directory holds (-H -t t, HOTSTARTMODE continue or restart); TNLIST=t0,t1,.. sets the output times, ADDTN=t1,t2 adds output times, STOPAT=t ends the run at output time t (any deck), STOPIDX=k at the k-th entry of its output times; MAXDT=dt caps the model step of HeuristicNL_dt_controller at dt; STEPEXACT=1 sets so.systemStepExact; DIR and SO run another deck under DIR instead: SO is
parun's file arguments ("x_so.py", "x_p.py x_n.py" or "--SWEs x.py") and OPTS the whole -C string.
"""
import glob, os, runpy, shutil, sys
import numpy as np
numpy = np

SO = os.environ.get("SO")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("DIR", "TwoPhaseFlow"))
DECK = os.environ.get("DECK", "fillingTank.py")
for f in (glob.glob(os.path.join(SRC, "*")) if SO else [os.path.join(SRC, DECK)] + glob.glob(os.path.join(SRC, "mesh*"))):
    if os.path.isfile(f):
        shutil.copy(f, ".")

from proteus import NonlinearSolvers, SplitOperator
from proteus import NumericalSolution as NS

if os.environ.get("CLOSURE"):
    # CLOSURE=n: RANS2P's turbulenceClosureModel (1 Smagorinsky; the TwoPhaseFlow decks leave it at 0), so that a deck
    # can measure the eddy viscosity the kernel lags (LAG_LES)
    from proteus.kernels import RANS2P as _RANS2P
    _coefficients_init = _RANS2P.Coefficients.__init__
    def _closure_init(self, *args, **kwargs):
        _coefficients_init(self, *args, **kwargs)
        self.turbulenceClosureModel = int(os.environ["CLOSURE"])
    _RANS2P.Coefficients.__init__ = _closure_init

def boundary_integral_gauges(pList, nList):
    """BIGAUGES=flags (comma list): a BoundaryIntegralGauges of every quantity on those flags, with a moment point on
    the first, attached to the RANS2P/RANS3PF model; it writes boundary_integrals.csv."""
    from proteus.Gauges import BoundaryIntegralGauges
    for p, n in zip(pList, nList):
        if type(p.coefficients).__module__ in ("proteus.kernels.RANS2P", "proteus.kernels.RANS3PF"):
            flags = [int(f) for f in os.environ["BIGAUGES"].split(",")]
            gauge = BoundaryIntegralGauges(tags=flags, moment_points={str(flags[0]): (0.1, 0.2, 0.0)},
                                           fileName="boundary_integrals.csv")
            n.auxiliaryVariables = list(getattr(n, "auxiliaryVariables", [])) + [gauge]


if os.environ.get("MAXDT"):
    # MAXDT=dt: no model step of a HeuristicNL_dt_controller (or its subclasses) is longer than dt: the reference of the
    # step-size error of a run (the same method with a smaller step), see HANDOFF_2026-12-0X_c14-r5-done.md
    from proteus import StepControl as _SC
    _choose_dt_model = _SC.HeuristicNL_dt_controller.choose_dt_model
    def _capped_choose_dt_model(self):
        _choose_dt_model(self)
        if self.dt_model > float(os.environ["MAXDT"]):
            self.dt_model = float(os.environ["MAXDT"])
            self.set_dt_allLevels()
            self.setSubsteps([self.t_model])
    _SC.HeuristicNL_dt_controller.choose_dt_model = _capped_choose_dt_model

if os.environ.get("NOSTATE"):
    # NOSTATE=<class>[,<class>...] (a class of proteus.TimeIntegration or proteus.StepControl): its state() returns None, so
    # the run archives and restores nothing of it: the control of a hot start test of that owner's state
    from proteus import StepControl, TimeIntegration
    for _name in os.environ["NOSTATE"].split(","):
        _cls = getattr(TimeIntegration, _name, None) or getattr(StepControl, _name)
        _cls.state = lambda self: None

_init = NS.NS_base.__init__
def init(self, so, pList, nList, *args, **kwargs):
    if os.environ.get("NOHOTSTARTMODE"):
        # options from a driver older than --hotStartMode (sList, opts follow nList)
        delattr(args[1], "hotStartMode")
    if os.environ.get("TNLIST"):
        # TNLIST=t0,t1,...: these are the output times
        so.tnList = [float(t) for t in os.environ["TNLIST"].split(",")]
    if os.environ.get("ADDTN"):
        # ADDTN=t1,t2: more output times (before STOPAT cuts the list), e.g. t0 + 3e-8 so that the step after t0 is a sliver
        if so.tnList is None:
            nout = nList[0].nDTout or 1
            so.tnList = [float(i) * nList[0].T / float(nout) for i in range(nout + 1)]
        so.tnList = sorted(set(list(so.tnList) + [float(t) for t in os.environ["ADDTN"].split(",")]))
    if os.environ.get("STOPAT"):
        # STOPAT=t: the run ends at output time t (the stop run of a hot start, for any deck)
        if so.tnList is None:  # a p/n pair without an so file: the output times NumericalSolution builds from nDTout
            nout = nList[0].nDTout or 1
            so.tnList = [float(i) * nList[0].T / float(nout) for i in range(nout + 1)]
        so.tnList = [t for t in so.tnList if t <= float(os.environ["STOPAT"]) + 1.0e-12]
    if os.environ.get("STOPIDX"):
        # STOPIDX=k: the run ends at the k-th output time after the opening ones (the deck's own tnList, or the one
        # NumericalSolution builds from nDTout): the same output time in two runs of different step sequences
        if so.tnList is None:
            nout = nList[0].nDTout or 1
            so.tnList = [float(i) * nList[0].T / float(nout) for i in range(nout + 1)]
        so.tnList = list(so.tnList)[:int(os.environ["STOPIDX"]) + 1]
    if os.environ.get("STEPEXACT"):
        # STEPEXACT=1: the system steps land on the output times (so.systemStepExact), for a deck that turns it off; the state
        # oracle's dump is taken where the controller first lands a step from an output time
        so.systemStepExact = bool(int(os.environ["STEPEXACT"]))
    if os.environ.get("ARCHIVEFLAG"):
        # ARCHIVEFLAG=user|sequence|model: so.archiveFlag (a frame per output interval, per system step, per model step)
        from proteus.Archiver import ArchiveFlags
        so.archiveFlag = {"user": ArchiveFlags.EVERY_USER_STEP, "sequence": ArchiveFlags.EVERY_SEQUENCE_STEP,
                          "model": ArchiveFlags.EVERY_MODEL_STEP}[os.environ["ARCHIVEFLAG"]]
    if os.environ.get("SYSTEMCONTROLLER"):
        # SYSTEMCONTROLLER=<class in proteus.SplitOperator>: run the deck under that system step controller
        so.systemStepControllerType = getattr(SplitOperator, os.environ["SYSTEMCONTROLLER"])
    if os.environ.get("REPLAY"):
        # the system steps land on the replayed run's accepted times, the first step included
        so.systemStepSchedule = np.loadtxt(os.environ["REPLAY"])
    if os.environ.get("BIGAUGES"):
        boundary_integral_gauges(pList, nList)
    if os.environ.get("ATOL"):
        atol = float(os.environ["ATOL"])
        for n in nList:
            n.nl_atol_res, n.l_atol_res, n.l_rtol_res, n.linTolFac, n.tolFac = atol, 0.01 * atol, 0.0, 0.0, 0.0
    if os.environ.get("MAXITS"):
        for n in nList:
            n.maxNonlinearIts = max(getattr(n, "maxNonlinearIts", 0), int(os.environ["MAXITS"]))
    result = _init(self, so, pList, nList, *args, **kwargs)
    if os.environ.get("STATEDUMP"):
        install_state_dump(self)
    if os.environ.get("ITSLOG"):
        install_its_log(self)
    if os.environ.get("LATOLLOG"):
        # LATOLLOG=<file>: one line per model, ``<model> l_atol_res nl_atol_res`` as the run uses them
        with open(os.environ["LATOLLOG"], "a") as f:
            for p, n in zip(pList, nList):
                f.write("%s %r %r\n" % (p.name, n.l_atol_res, n.nl_atol_res))
    return result
NS.NS_base.__init__ = init


def install_its_log(ns):
    """ITSLOG=<file>: one line per accepted model step, ``<model> <t_model> <dt_model> <its> <rank>``: the step the model's step
    controller just took and the Newton iterations of its nonlinear solve (the finest level's). A hot start's first steps
    against the uninterrupted run's show whether the step sequence and the solver work continue."""
    from proteus import Comm
    rank = Comm.get().rank()
    for model in ns.modelList:
        controller = model.stepController
        original = controller.updateTimeHistory
        # the Krylov iterations and the linear solves of the step so far (columns 6 and 7: the linear solver's
        # ``its`` after each solve, summed over the step; a direct solver counts what it reports)
        linear = {"its": 0, "solves": 0}
        for level_solver in model.solver.solverList:
            ls = getattr(level_solver, "linearSolver", None)
            if ls is None:
                continue
            def solve(*args, _orig=ls.solve, _ls=ls, _lin=linear, **kwargs):
                result = _orig(*args, **kwargs)
                _lin["its"] += int(getattr(_ls, "its", 0) or 0)
                _lin["solves"] += 1
                return result
            ls.solve = solve
        def updateTimeHistory(*args, _orig=original, _model=model, _c=controller, _lin=linear, **kwargs):
            with open(os.environ["ITSLOG"], "a") as f:
                f.write("%s %.17g %.17g %d %d %d %d\n" % (_model.name, _c.t_model, _c.dt_model,
                                                          _model.solver.solverList[-1].its, rank,
                                                          _lin["its"], _lin["solves"]))
            _lin["its"] = _lin["solves"] = 0
            return _orig(*args, **kwargs)
        controller.updateTimeHistory = updateTimeHistory


def install_state_dump(ns):
    """STATEDUMP=<prefix> STATEDUMPT=<t0>[,<t1>...]: pickle every numerical state value of the run (test/state_oracle.py: the
    state an uninterrupted run holds, or a hot start has restored, at the start of the output interval beginning at t) to
    <prefix>_<k>_p<rank>.pkl for the k-th time, at the first call of the system step controller's stepExact_system with
    t_system_last = that time. The same call in a full run and in a run hot started at t0 is the same instant of the
    numerical state; the later times show which differences at t0 were values recomputed before they are read."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import state_oracle
    controller = ns.systemStepController
    original = controller.stepExact_system
    times = [float(t) for t in os.environ["STATEDUMPT"].split(",")]
    pending = list(enumerate(times))
    def stepExact_system(tExact):
        for k, t in list(pending):
            if abs(controller.t_system_last - t) <= 1.0e-9 * max(1.0, abs(t)):
                pending.remove((k, t))
                from proteus import Comm
                if os.environ.get("TRANSPLANT") and k == 0:
                    # TRANSPLANT=<full_0 dump> TRANSPLANTPATHS=<fnmatch patterns, comma separated; ! excludes>: write the
                    # uninterrupted run's values over the hot start's at the restore, to find which owner a difference
                    # comes from (the hand method of C17 round 1, as a switch)
                    import fnmatch, snapshot
                    saved = state_oracle.load(os.environ["TRANSPLANT"] % Comm.get().rank())
                    pats = os.environ["TRANSPLANTPATHS"].split(",")
                    yes = [q for q in pats if not q.startswith("!")]
                    no = [q[1:] for q in pats if q.startswith("!")]
                    for path, (_, setter) in snapshot.collect(ns).items():
                        if path in saved and any(fnmatch.fnmatchcase(path, q) for q in yes) \
                                and not any(fnmatch.fnmatchcase(path, q) for q in no):
                            try:
                                setter(saved[path])
                            except Exception:
                                pass
                state_oracle.dump(ns, "%s_%d_p%d.pkl" % (os.environ["STATEDUMP"], k, Comm.get().rank()))
        return original(tExact)
    controller.stepExact_system = stepExact_system

if os.environ.get("OTHERPARTITION"):
    # the archived solver state looks as if another partition wrote it (its fingerprint differs)
    _fingerprint = NS.NS_base._solver_state_fingerprint
    def _other_partition(self, model, index):
        f = _fingerprint(self, model, index)
        f[3:] += 1  # same ranks and mesh, other pieces of it
        return f
    NS.NS_base._solver_state_fingerprint = _other_partition

if os.environ.get("UNMOVABLE"):
    # BackwardEuler also carries an array that is one row per nothing (7 rows: no element, face or dof count), so the
    # state of every model that steps with it cannot be moved to another partition (C14 M1)
    from proteus import TimeIntegration as _TI
    _be_state, _be_set = _TI.BackwardEuler.state, _TI.BackwardEuler.set_state
    def _be_state_odd(self):
        st = _be_state(self)
        if st is not None:
            st["odd_history"] = np.zeros(7)
        return st
    _TI.BackwardEuler.state = _be_state_odd

if os.environ.get("NORESTORE"):
    NS.NS_base.restoreSystemStepState = lambda self: None

if os.environ.get("NOTMODELRESTORE"):
    # the retry leaves each model's t_model_last where the failed attempt put it (before 83ac62c9): under
    # Sequential_MinModelStep the system time then walks backwards to -inf and nan
    _restore_tmodel = NS.NS_base.restoreSystemStepState
    def restore_without_t_model_last(self):
        kept = [m.stepController.t_model_last for m in self.modelList]
        _restore_tmodel(self)
        for m, t in zip(self.modelList, kept):
            m.stepController.t_model_last = t
    NS.NS_base.restoreSystemStepState = restore_without_t_model_last

if os.environ.get("NOTIMECHECK"):
    # the stepping loop as it was before the time check: a non-finite or backward time goes on
    NS.NS_base._checkStepTimes = lambda self, *args, **kwargs: True

if os.environ.get("FAILMODEL") and os.environ.get("FAILSTEP"):
    # FAILSTEP=n: report the model's n-th model step as failed (after solving it), whatever its nonlinear solver
    # (the explicit shallow-water solvers do not go through Newton.solve)
    steps = [0]
    def failing(_ml):
        def solveMultilevel(self, *args, **kwargs):
            failed = _ml(self, *args, **kwargs)
            if self.solverList[-1].F.name.startswith(os.environ["FAILMODEL"]):
                steps[0] += 1
                if steps[0] == int(os.environ["FAILSTEP"]):
                    return True
            return failed
        return solveMultilevel
    for cls in (NonlinearSolvers.MultilevelNonlinearSolver, NonlinearSolvers.NLNI):
        cls.solveMultilevel = failing(cls.solveMultilevel)
elif os.environ.get("FAILMODEL"):
    _solve = NonlinearSolvers.Newton.solve
    calls = [0]
    def solve(self, *args, **kwargs):
        failed = _solve(self, *args, **kwargs)
        # CLSVOFNewton.solve calls Newton.solve for its stages: count the model's solve, not the stages
        if type(self).__name__ != "CLSVOFNewton" and self.F.name.startswith(os.environ["FAILMODEL"]):
            calls[0] += 1
            if calls[0] == int(os.environ["FAILAT"]) or (os.environ.get("FAILFROM") and calls[0] >= int(os.environ["FAILAT"])):
                self.failedFlag = True
        return self.failedFlag
    NonlinearSolvers.Newton.solve = solve
    if os.environ["FAILMODEL"].startswith("clsvof"):
        _csolve = NonlinearSolvers.CLSVOFNewton.solve
        ccalls = [0]
        def csolve(self, *args, **kwargs):
            _csolve(self, *args, **kwargs)
            ccalls[0] += 1
            if ccalls[0] == int(os.environ["FAILAT"]):
                self.failedFlag = True
            return self.failedFlag
        NonlinearSolvers.CLSVOFNewton.solve = csolve

# the system step controllers the decks use: the adaptive one (TwoPhaseFlow, so files) and the default (SWFlow)
CONTROLLERS = (SplitOperator.Sequential_MinAdaptiveModelStep, SplitOperator.Sequential_MinModelStep,
               SplitOperator.Sequential_MinAdaptiveModelStep_SS)


accepted = []
def recording(_taken):
    def sequenceTaken(self):
        accepted.append(self.t_system)
        return _taken(self)
    return sequenceTaken
for cls in CONTROLLERS:
    cls.sequenceTaken = recording(cls.sequenceTaken)

if os.environ.get("NANDT"):
    # NANDT=n: the n-th system step the controller chooses (choose_dt_system) comes out nan, as a nan CFL or error
    # estimate would make it; NANDTRANK=r: on rank r only
    chosen = [0]
    def nan_dt(_choose):
        def choose_dt_system(self):
            _choose(self)
            chosen[0] += 1
            from proteus import Comm
            if (chosen[0] == int(os.environ["NANDT"]) and
                    int(os.environ.get("NANDTRANK", Comm.get().rank())) == Comm.get().rank()):
                self.dt_system = float("nan")
                self.t_system = self.t_system_last + self.dt_system
                self.stepSequence = [(self.t_system, m) for (_, m) in self.stepSequence]
                for model in self.modelList:
                    model.stepController.dt_model = self.dt_system
                    model.stepController.set_dt_allLevels()
        return choose_dt_system
    for cls in CONTROLLERS:
        cls.choose_dt_system = nan_dt(cls.choose_dt_system)

# steps.txt: (t_system_last, dt_system) of every accepted step, hex floats (exact). REPLAYDT=<that file> makes the system
# steps take those dts bit for bit: REPLAY lands on the accepted times, and the dt it derives (t - t_last) differs from
# the controller's in the last bits, which a moving-mesh FSI deck amplifies to 4.5e-8 in a run without any failure
taken = []
def taking(_taken):
    def sequenceTaken(self):
        taken.append((self.t_system_last, self.dt_system))
        return _taken(self)
    return sequenceTaken
for cls in CONTROLLERS:
    cls.sequenceTaken = taking(cls.sequenceTaken)
if os.environ.get("REPLAYDT"):
    _dts = {}
    for line in open(os.environ["REPLAYDT"]):
        a, b = line.split()
        _dts[float.fromhex(a)] = float.fromhex(b)
    _scheduled = SplitOperator.SO_base.scheduled_dt
    SplitOperator.SO_base.scheduled_dt = lambda self, dt: _dts[self.t_system_last] if self.t_system_last in _dts else _scheduled(self, dt)
    _init_dt = init
    def init_dt(self, so, pList, nList, *args, **kwargs):
        so.systemStepSchedule = numpy.array(sorted(a + b for a, b in _dts.items()))
        return _init_dt(self, so, pList, nList, *args, **kwargs)
    NS.NS_base.__init__ = init_dt

retries = [0]
_restore = NS.NS_base.restoreSystemStepState
def restoreSystemStepState(self):
    retries[0] += 1
    return _restore(self)
NS.NS_base.restoreSystemStepState = restoreSystemStepState

if os.environ.get("RAISERANK"):
    _archiveInitialSolution = NS.NS_base.archiveInitialSolution
    def archiveInitialSolution(self, model, index):
        from proteus import Comm
        if Comm.get().rank() == int(os.environ["RAISERANK"]):
            raise ValueError("RAISERANK: rank %d fails its first archive write" % Comm.get().rank())
        return _archiveInitialSolution(self, model, index)
    NS.NS_base.archiveInitialSolution = archiveInitialSolution

_calc = NS.NS_base.calculateSolution
def calc(self, *a, **k):
    try:
        r = _calc(self, *a, **k)
    finally:
        # also when the run stops (NumericalSolution.StepTimeError)
        np.savetxt("accepted.txt", np.array(accepted))
        with open("steps.txt", "w") as f:
            for a, b in taken:
                f.write("%s %s\n" % (float(a).hex(), float(b).hex()))
        with open("retries.txt", "w") as f:
            f.write("%d\n" % retries[0])
    rows = []
    for mi, mod in enumerate(self.modelList):
        lm = mod.levelModelList[-1]
        for ci in range(lm.nc):
            x = getattr(lm.u[ci].femSpace.dofMap, "lagrangeNodesArray", lm.mesh.nodeArray)[:, :3]
            if x.shape[0] != lm.u[ci].dof.shape[0]:  # a space without Lagrange nodes (DG): number the dofs
                x = np.zeros((lm.u[ci].dof.shape[0], 3))
                x[:, 0] = np.arange(x.shape[0])
            rows.append(np.hstack([np.full((x.shape[0], 1), 100 * mi + ci), x, lm.u[ci].dof[:, None]]))
    a = np.vstack(rows)
    # in parallel each rank writes its own dofs (owned and ghost), u<rank>.csv
    from proteus import Comm
    comm = Comm.get()
    np.savetxt("u.csv" if comm.size() == 1 else "u%d.csv" % comm.rank(), a[np.lexsort((a[:, 3], a[:, 2], a[:, 1], a[:, 0]))], delimiter=",", header="key,x,y,z,u")
    return r
NS.NS_base.calculateSolution = calc

if SO:
    # SO may be several words: "vos_p.py vos_n.py", or "--SWEs circular_damBreak.py"
    sys.argv = ['parun'] + SO.split() + ['-l' + os.environ.get('LOGL', '1'), '-C', os.environ.get("OPTS", "")]
else:
    sys.argv = ['parun', '--TwoPhaseFlow', DECK, '-l' + os.environ.get('LOGL', '1'), '-C',
                'final_time=%s dt_output=%s %s' % (os.environ.get("FT", "0.05"),
                                                   os.environ.get("DTOUT", os.environ.get("FT", "0.05")),
                                                   os.environ.get("OPTS", "he=0.1"))]
if os.environ.get("HOTSTART"):
    # continue the archive in this directory from its latest step at or before HOTSTART
    sys.argv += ['-H', '-t', os.environ["HOTSTART"], '--hotStartMode', os.environ.get("HOTSTARTMODE", "continue")]
if os.environ.get("WALLSTEPS"):
    # WALLSTEPS=n: the run's wall clock is the number of system steps it has accepted (one second each) and its limit
    # n + 0.5 s, so that it stops at the boundary after the n-th step, whatever the machine's speed (parun's own
    # --wall-limit is given a value that is replaced)
    from proteus import WallLimit
    NS.NS_base._makeWallClock = staticmethod(lambda opts: WallLimit.WallClock(
        float(os.environ["WALLSTEPS"]) + 0.5, "WALLSTEPS", clock=lambda: float(len(accepted))))
    # the checkpoint's cost is the clock's too, not what the machine measured: WALLCOST=s (default 0) seconds, so the
    # step the run stops after does not depend on how fast its archive writes are
    # (WALLCOST=measured keeps NumericalSolution's own: the measured or estimated cost)
    if os.environ.get("WALLCOST") != "measured":
        NS.NS_base._checkpointCost = lambda self: float(os.environ.get("WALLCOST", "0"))
    sys.argv += ['--wall-limit', '99:00:00']
if os.environ.get("SLOWARCHIVE"):
    # SLOWARCHIVE=s: every archive write (frame, solver state) takes s seconds longer, as on a slow machine
    import time
    _archiveSolution = NS.NS_base._archiveSolution
    def slow_archive_solution(self, *args, **kwargs):
        time.sleep(float(os.environ["SLOWARCHIVE"]))
        return _archiveSolution(self, *args, **kwargs)
    NS.NS_base._archiveSolution = slow_archive_solution
if os.environ.get("CRASHAFTERFRAME"):
    # CRASHAFTERFRAME=k: the run dies (a RuntimeError, on every rank, the archive closed as a failed run's is) right after
    # the last model's frame k is written, as a run lost to a solver failure or a node does: what a hot start finds is the
    # archive as that frame left it
    _archive = NS.NS_base.archiveSolution
    def crashing_archive(self, *args, **kwargs):
        result = _archive(self, *args, **kwargs)
        if self.tCount >= int(os.environ["CRASHAFTERFRAME"]) and args[0] is self.modelList[-1]:
            raise RuntimeError("CRASHAFTERFRAME: the run dies after frame %d" % self.tCount)
        return result
    NS.NS_base.archiveSolution = crashing_archive
if os.environ.get("WALLLIMIT"):
    sys.argv += ['--wall-limit', os.environ["WALLLIMIT"]]
if os.environ.get("STATEEVERY"):
    # --state-every N: the solver state with every N-th frame (default: the final step and checkpoints only)
    sys.argv += ['--state-every', os.environ["STATEEVERY"]]
if os.environ.get("STATEMODE"):
    # --state-mode full|dofs: what the solver state holds (default full)
    sys.argv += ['--state-mode', os.environ["STATEMODE"]]
# the source tree's driver when there is one: an installed parun is a copy made at install time
PARUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "scripts", "parun")
runpy.run_path(PARUN if os.path.isfile(PARUN) else shutil.which('parun'), run_name='__main__')
