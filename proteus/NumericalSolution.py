"""
A hierarchy of classes for managing complete numerical solution implementations

.. inheritance-diagram:: proteus.NumericalSolution
   :parts: 1
"""
import os
import numpy
import copy
from subprocess import check_call, check_output

from . import LinearSolvers
from . import NonlinearSolvers
from . import MeshTools
from . import Profiling
from . import Transport
from . import SimTools
from . import Archiver
from . import Viewers
from . import Gauges
from . import WallLimit
from .kernels import PressureNormalization
from .Archiver import ArchiveFlags
from . import Domain
from .MeshAdaptPUMI import Checkpoint,AdaptHelper
from .Profiling import logEvent
import contextlib
import functools

# Global to control whether the kernel starting is active.
embed_ok = True


def _numerics_petsc_options(nList):
    """{full option name: value} from each numerics' petscOptions."""
    options = {}
    for n in nList:
        given = getattr(n, "petscOptions", None)
        if not given:
            continue
        prefix = getattr(n, "linear_solver_options_prefix", None) or ""
        for key, value in given.items():
            options[prefix + str(key).lstrip("-")] = value
    return options


@contextlib.contextmanager
def _petsc_options_scope(options):
    """Set ``options`` in PETSc's options database, then restore it.

    What the database held before (from parun -P, say) is put back, and
    what was not there is removed, so the options of one NS_base do not
    outlive it.
    """
    if not options:
        yield
        return
    from petsc4py import PETSc
    database = PETSc.Options()
    previous = dict((k, database.getString(k) if database.hasName(k) else None)
                    for k in options)
    for k, v in options.items():
        database.setValue(k, v)
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                database.delValue(k)
            else:
                database.setValue(k, v)


def _with_numerics_petsc_options(method):
    """Run an NS_base method with its numerics' petscOptions set.

    PETSc reads them when the solvers are built (KSP setFromOptions, in
    __init__) and when they are set up (PC and factorization options, on
    the first solve in calculateSolution), so both run inside the scope.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        nList = getattr(self, "nList", None)
        if nList is None:                      # __init__(so, pList, nList, ...)
            nList = kwargs.get("nList", args[2] if len(args) > 2 else [])
        with _petsc_options_scope(_numerics_petsc_options(nList)):
            return method(self, *args, **kwargs)
    return wrapper


def hot_start_step(archived_times, t):
    """The index of the latest archived step at or before ``t``, the step a hot start (``-H -t t``) resumes from.

    The archived times are sums of steps, so the step meant by ``t`` is often archived a few ulps away from it
    (0.02 + 0.02 + 0.02 is 0.06000000000000001): an archived time counts as "at" ``t`` when it is within a millionth of
    the smallest interval between archived times. With no archived time at or before ``t`` it is the first step.
    """
    times = numpy.asarray(archived_times, dtype=float)
    gaps = numpy.diff(times)
    gaps = gaps[gaps > 0.0]
    tol = 1.0e-6 * gaps.min() if len(gaps) else 0.0
    tCount = len(times) - 1
    while tCount > 0 and times[tCount] > t + tol:
        tCount -= 1
    return tCount


class _CoupledFields(object):
    """The fields at the quadrature points and faces that other models read from a level model
    (NS_base.COUPLED_FIELD_NAMES), as a solver-state owner: a hot start puts them back as the
    archived step left them.

    They are the values of the model's last residual evaluation, not of its dofs: a model whose dofs
    are changed after its solve (VOF and NCLS by MCorr, NCLS by RDLS) leaves the next step's first
    models reading its last Newton iterate. Rebuilt from the archived dofs they differ (damBreakLevelSet:
    VOF's ('u', 0) by 7e-2 at the restart), and the hot start drifts from the uninterrupted run."""

    def __init__(self, ns, lm):
        self.ns, self.lm = ns, lm

    @staticmethod
    def _key(store, key):
        return "%s|%s|%d" % (store, key[0], key[1])

    #: The fields a ``stateMode`` of ``dofs`` leaves out of the archive, by the kernel module of the model whose
    #: they are: ``(rebuilt always, rebuilt unless the model is one that MCorr corrects)``, as ``fnmatch`` patterns
    #: on ``<store>|<name>|<component>``. A field is listed only where a hot start measured without it is bitwise
    #: the uninterrupted run (test_state_oracle.py: ``test_a_dofs_state_...``, on damBreakLevelSet and bed_sediment):
    #: a coupled field one model reads before the model that owns it has refreshed it is state, and which they are
    #: depends on the deck's model order, so a kernel that is not listed (Richards, ADR, SW2DCV, ...) writes all of
    #: them. ``ebqe|grad(u)|*`` is never left out (NCLS3P's is read by MCorr3P first in bed_sediment); VOF's
    #: ``q|u``, ``ebqe|u`` and ``q|m`` are state (MCorr's postStep writes the mass-corrected value into them).
    _REBUILT_ALWAYS = ("q|grad(u)|*", "numericalFlux.ebqe|*", "q|velocity|*", "ebq|velocity|*", "q|H(u)|*")
    _REBUILT_VALUES = ("q|u|*", "ebqe|u|*", "q|m|*")
    _REBUILT_BY_MODULE = {"proteus.kernels.RANS2P": True, "proteus.kernels.RANS3PF": True,
                          "proteus.kernels.RANS3PSed": True, "proteus.kernels.Pres": True,
                          "proteus.kernels.PresInit": True, "proteus.kernels.PresInc": True,
                          "proteus.kernels.NCLS": True, "proteus.kernels.NCLS3P": True,
                          "proteus.kernels.RDLS": True, "proteus.kernels.MCorr": True,
                          "proteus.kernels.MCorr3P": True, "proteus.kernels.VOS3P": True,
                          "proteus.kernels.VOF3P": True,
                          #the values stay: MCorr's correction writes them
                          "proteus.kernels.VOF": False}

    def rebuilt(self):
        """The ``fnmatch`` patterns of the fields of this model that a hot start rebuilds (``stateMode`` ``dofs``)."""
        values = self._REBUILT_BY_MODULE.get(type(self.lm.coefficients).__module__)
        if values is None:
            return ()
        return self._REBUILT_ALWAYS + (self._REBUILT_VALUES if values else ())

    def state(self):
        import fnmatch
        rebuilt = self.rebuilt() if self.ns.stateMode == "dofs" else ()
        fields = {self._key(store, key): v.copy() for (store, key), v in self.ns._coupledFields(self.lm)
                  if not any(fnmatch.fnmatch(self._key(store, key), pat) for pat in rebuilt)}
        return fields or None

    #: the space of the arrays of the stores whose rows are known (StateRepartition): by element for the element
    #: quadrature points (``q``), by exterior face for ``ebqe``. Declared, not inferred from the leading dimension,
    #: which two spaces share when a rank holds as many exterior faces as elements or as dofs (bathyduck on 1,024
    #: ranks: a (1210, 4) ``ebqe|u|0`` was refused as ambiguous). ``ebq`` is left to the inference: its leading
    #: dimension is not the element count.
    _SPACE_OF_STORE = {"q": "E", "ebqe": "X", "numericalFlux.ebqe": "X"}

    def state_spaces(self):
        return {self._key(store, key): self._SPACE_OF_STORE[store] for (store, key), v in self.ns._coupledFields(self.lm)
                if store in self._SPACE_OF_STORE}

    def set_state(self, state):
        for (store, key), v in self.ns._coupledFields(self.lm):
            k = self._key(store, key)
            if k in state and numpy.shape(state[k]) == v.shape:
                v[:] = state[k]


class _SolverUnknowns(object):
    """A model's nonlinear unknowns on its finest level (``uList[-1]``) as a solver-state owner. They are the
    solver's last iterate, which its next solve starts from and the next step's dof history is shifted from;
    they need not be the dofs the step ended with (RDLS and MCorr change NCLS's and VOF's dofs after their
    solves), so a hot start that rebuilt them from the archived dofs started each Newton from another guess."""

    def __init__(self, model):
        self.model = model

    def _dofs(self):
        lm = self.model.levelModelList[-1]
        return [lm.u[ci].dof for ci in range(lm.coefficients.nc)]

    def state(self):
        # the dofs of every component too: a continue hot start on another partition cannot read the frame (the
        # archive's node numbering is the writing run's partition, not this one's), and the moved dofs are the
        # ones the archived step ended with (restoreArchivedDofs)
        st = {"u": numpy.array(self.model.uList[-1], copy=True)}
        for ci, dof in enumerate(self._dofs()):
            st["dof%d" % ci] = numpy.array(dof, copy=True)
        return st

    def state_spaces(self):
        spaces = {"u": "U"}
        for ci in range(len(self._dofs())):
            spaces["dof%d" % ci] = "D%d" % ci
        return spaces

    def set_state(self, state):
        if numpy.shape(state["u"]) == self.model.uList[-1].shape:
            self.model.uList[-1][:] = state["u"]
        for ci, dof in enumerate(self._dofs()):
            if numpy.shape(state.get("dof%d" % ci)) == dof.shape:
                dof[:] = state["dof%d" % ci]


class _SystemStep(object):
    """The next system step, as the system step controller chose it after the archived step, as a
    solver-state owner. A hot start's ``initialize_dt_system`` chooses afresh from the restart state,
    without the history that capped the uninterrupted run's choice (damBreakLevelSet restarted at 0.005
    stepped to 0.01, the uninterrupted run to 0.0075)."""

    def __init__(self, controller):
        self.controller = controller

    def state(self):
        return {"dt_system": float(self.controller.dt_system)}

    def set_state(self, state):
        self.controller.setNextStep(state["dt_system"])


class StepTimeError(RuntimeError):
    """A time the stepping loop is about to use is not finite, or the system time does not move forward.

    NS_base.calculateSolution raises it on every rank at once (the check is collective), after closing the
    archives; parun reports it and exits 1. Before it existed such a run went on: a nan system time ends the loop's
    ``t_system_last < tn`` test as if the run had reached the final time, so it finished with exit code 0."""


#: Module paths a hot-start state written before C49 R1 can carry, and where those modules are now (first match wins;
#: whole path components only). The kernel packages became one, proteus.kernels; a few helper modules of
#: proteus.mprans went to proteus/ and proteus/mbd, and proteus.ADR (top level) became proteus.kernels.ADR.
_MOVED_MODULES = (("proteus.mprans.SpatialTools", "proteus.SpatialTools"),
                  ("proteus.mprans.BoundaryConditions", "proteus.BoundaryConditions"),
                  ("proteus.mprans.BodyDynamics", "proteus.mbd.BodyDynamics"),
                  ("proteus.mprans.MeshSmoothing", "proteus.MeshSmoothing"),
                  ("proteus.mprans.MoveMeshMonitor", "proteus.MoveMeshMonitor"),
                  ("proteus.mprans.cMoveMeshMonitor", "proteus.cMoveMeshMonitor"),
                  ("proteus.mprans.cArgumentsDict", "proteus.cArgumentsDict"),
                  ("proteus.mprans", "proteus.kernels"),
                  ("proteus.richards", "proteus.kernels"),
                  ("proteus.m_comp_co2", "proteus.kernels"),
                  ("proteus.elastoplastic", "proteus.kernels"),
                  ("proteus.ADR", "proteus.kernels.ADR"))


def _current_module_path(text):
    """``text`` (a class path such as 'proteus.kernels.NCLS.RKEV lag=True') with a leading old module path replaced by
    the current one; anything else comes back unchanged."""
    for old, new in _MOVED_MODULES:
        if text == old or text.startswith(old + ".") or text.startswith(old + " "):
            return new + text[len(old):]
    return text


class NS_base(object):  # (HasTraits):
    r"""
    The base class for managing the numerical solution of  PDE's.

    The constructor must build all the objects required by a numerical
    method to approximate the solution over a sequence of time intervals.

    calculateSolution(runName) carries out the numerical solution.

    .. graphviz::

       digraph NumericalSolutionHasA {
       node [shape=record, fontname=Helvetica, fontsize=12];
       NS   [label="NumericalSolution" URL="\ref NumericalSolution", style="filled", fillcolor="gray"];
       mList [label="MultilevelTranportModel [n]" URL="\ref proteus::Transport::MultilevelTransport"];
       nsList [label="NonLinearSolver [n] " URL="\ref proteus::NonLinearSolver"];
       lsList [label="LinearSolver [n] " URL="\ref proteus::LinearSolver"];
       pList [label="Problem Specification [n]" URL="\ref proteus::default_p"];
       nList [label="Numerics Specifiation [n]" URL="\ref proteus::default_n"];
       sList [label="Output Specification [n]" URL="\ref proteus::SimTools"];
       so [label="Coupling Specification " URL="\ref proteus::SO_base"];
       ar [label="Archiver" URL="\ref proteus::AR_base"];
       NS -> pList [arrowhead="normal", style="dashed", color="purple"];
       NS -> nList [arrowhead="normal", style="dashed", color="purple"];
       NS -> so [arrowhead="normal", style="dashed", color="purple"];
       NS -> sList [arrowhead="normal", style="dashed", color="purple"];
       NS -> mList [arrowhead="normal", style="dashed", color="purple"];
       NS -> nsList [arrowhead="normal", style="dashed", color="purple"];
       NS -> lsList [arrowhead="normal", style="dashed", color="purple"];
       NS -> ar [arrowhead="normal", style="dashed", color="purple"];
       }
    """

    @_with_numerics_petsc_options
    def __init__(self,so,pList,nList,sList,opts,simFlagsList=None,TwoPhaseFlow=False):
        # a driver that predates the option (an installed parun is a copy made at install time) gets the default
        self.hotStartMode = getattr(opts, 'hotStartMode', 'continue')
        #the solver state is written at the final step, at a checkpoint, and at every stateEvery-th frame (0: not
        #otherwise); a frame carries the solution only, as before the state existed (--state-every)
        self.stateEvery = int(getattr(opts, 'stateEvery', 0) or 0)
        #what the solver state holds (--state-mode): "full" every array of the owners' state() (the default);
        #"dofs" leaves out the coupled fields a hot start rebuilds (_CoupledFields._REBUILT_BY_MODULE)
        self.stateMode = getattr(opts, 'stateMode', 'full') or 'full'
        if self.stateMode not in ("full", "dofs"):
            raise ValueError("stateMode must be 'full' or 'dofs', not %r" % (self.stateMode,))
        if self.stateEvery < 0:
            raise ValueError("stateEvery must be 0 (the final step and checkpoints only) or a number of frames, not %r"
                             % (self.stateEvery,))
        #the longest each write of a model took on this rank, seconds: its frame, its solver state (what a
        #checkpoint costs, for WallLimit.WallClock)
        self._frameTimes = {}
        self._stateTimes = {}
        #the last frame write times of each model (a bounded window): their median is what the not yet measured
        #state write is estimated from; the longest frame, a one-off stall, is not
        self._frameSamples = {}
        #how long a hot start took to read each model's solver state: written, it takes about as long (see
        #_checkpointCost); the first leg of a chain has none
        self._stateReadTimes = {}
        #the frame (tCount) whose solver state each model last wrote
        self._stateFrame = {}
        #the models whose last frame is due the solver state, which waits for the end of the system step
        #(EVERY_MODEL_STEP: the frame is written in the middle of it)
        self._stateDeferred = set()
        #the models --state-mode dofs has said it leaves nothing out of
        self._dofsModeNoted = set()
        #state bytes over dof bytes, per model, estimated once (_stateToFrameRatio)
        self._stateRatio = {}
        #the run's wall-clock budget (--wall-limit), None without one; wallLimitStop: the run stopped at a step
        #boundary for it (parun then exits with WallLimit.CHECKPOINT_EXIT_STATUS)
        self.wallClock = self._makeWallClock(opts)
        self.wallLimitStop = False
        self._solverStateRefused = []
        #what _solverStateUsable read, by model name, for _applySolverState
        self._solverStateRead = {}
        #the models whose state was moved to this partition (continue hot start, M1)
        self._solverStateMoved = set()
        #models whose frame cannot be read (femSpace has no readFunctionXdmf): their dofs come from the solver state
        self._dofsFromState = set()
        if self.hotStartMode not in ('continue', 'restart'):
            raise ValueError("hotStartMode must be 'continue' or 'restart', not %r" % (self.hotStartMode,))
        from . import Comm
        comm=Comm.get()
        self.comm=comm
        #a marker left by the previous leg says that leg stopped, not this one; this run rewrites it if it stops
        if self.wallClock is not None and self.comm.isMaster():
            WallLimit.clear_marker(WallLimit.marker_path(so.name))
        # before any model opens its history or gauge files: a hot start keeps them (proteus.Gauges)
        Gauges.reset_history_files(opts.hotStart)
        message = "Initializing NumericalSolution for "+so.name+"\n System includes: \n"
        for p in pList:
            message += p.name+"\n"
        logEvent(message)
        #: SplitOperator initialize file
        self.so=so
        #: List of physics initialize files
        self.pList=pList
        #: List of numerics initialize files
        self.nList=nList
        #: Dictionary of command line arguments
        self.opts=opts
        self.simFlagsList=simFlagsList
        self.TwoPhaseFlow=TwoPhaseFlow
        self.timeValues={}
        Profiling.memory("Memory used before initializing"+so.name)
        memBase = Profiling.memLast #save current memory usage for later
        if not so.useOneMesh:
            so.useOneArchive=False
        logEvent("Setting Archiver(s)")

        if hasattr(self.so,"fastArchive"):
            self.fastArchive = self.so.fastArchive
        else:
            self.fastArchive = False

        if so.useOneArchive:
            self.femSpaceWritten={}
            tmp  = Archiver.XdmfArchive(opts.dataDir,so.name,useTextArchive=opts.useTextArchive,
                                        gatherAtClose=opts.gatherArchive,hotStart=opts.hotStart,
                                        mode=getattr(opts,'archiveMode',None),driver=getattr(opts,'archiveDriver',None),
                                        document=getattr(opts,'archiveDocument',None),
                                        useGlobalXMF=(not opts.subdomainArchives),
                                        global_sync=opts.global_sync)
            if self.fastArchive==True:
                self.ar = dict([(0,tmp)])
            else:
                self.ar = dict([(i,tmp) for i in range(len(self.pList))])
        elif len(self.pList) == 1:
            self.ar = {0:Archiver.XdmfArchive(opts.dataDir,so.name,useTextArchive=opts.useTextArchive,
                                              gatherAtClose=opts.gatherArchive,hotStart=opts.hotStart,
                                        mode=getattr(opts,'archiveMode',None),driver=getattr(opts,'archiveDriver',None),
                                        document=getattr(opts,'archiveDocument',None))} #reuse so.name if possible
        else:
            self.ar = dict([(i,Archiver.XdmfArchive(opts.dataDir,p.name,useTextArchive=opts.useTextArchive,
                                                    gatherAtClose=opts.gatherArchive,hotStart=opts.hotStart,
                                        mode=getattr(opts,'archiveMode',None),driver=getattr(opts,'archiveDriver',None),
                                        document=getattr(opts,'archiveDocument',None))) for i,p in enumerate(self.pList)])
        #by default do not save quadrature point info
        self.archive_q                 = dict([(i,False) for i in range(len(self.pList))]);
        self.archive_ebq_global        = dict([(i,False) for i in range(len(self.pList))]);
        self.archive_ebqe              = dict([(i,False) for i in range(len(self.pList))]);
        self.archive_pod_residuals = dict([(i,False) for i in range(len(self.pList))]);
        if simFlagsList is not None:
            assert len(simFlagsList) == len(self.pList), "len(simFlagsList) = %s should be %s " % (len(simFlagsList),len(self.pList))
            for index in range(len(self.pList)):
                if 'storeQuantities' in simFlagsList[index]:
                    for quant in [a for a in simFlagsList[index]['storeQuantities'] if a is not None]:
                        recType = quant.split(':')
                        if len(recType) > 1 and recType[0] == 'q':
                            self.archive_q[index] = True
                        elif len(recType) > 1 and recType[0] == 'ebq_global':
                            self.archive_ebq_global[index] = True
                        elif len(recType) > 1 and recType[0] == 'ebqe':
                            self.archive_ebqe[index] = True
                        #
                        elif recType[0] == 'pod_residuals':
                            self.archive_pod_residuals[index]=True
                        else:
                            logEvent("Warning Numerical Solution storeQuantity = %s not recognized won't archive" % quant)
                    #
                #
            #
        #
        logEvent("Setting up MultilevelMesh")
        mlMesh_nList = []

        if so.useOneMesh:
            logEvent("Building one multilevel mesh for all models")
            nListForMeshGeneration=[nList[0]]
            pListForMeshGeneration=[pList[0]]
        else:
            logEvent("Building seperate meshes for each model")
            nListForMeshGeneration=nList
            pListForMeshGeneration=pList
        for p,n in zip(pListForMeshGeneration,nListForMeshGeneration):
            if opts.hotStart:
                p.genMesh = False
                logEvent("Hotstarting, using existing mesh "+p.name)
            else:
                logEvent("Generating mesh for "+p.name)
            #support for old-style domain input
            MeshTools.setDomainFromPhysics(p, n)
        try:
            mlMesh = self.pList[0].domain.mesh
        except:
            # a same-rank hot start reads the mesh from the archive's per-rank subdomain views (C7.1 Phase D);
            # opts.hotStartMesh = 'global' generates and partitions it, as before
            restartArchive = (self.ar[0] if opts.hotStart and getattr(opts, 'hotStartMesh', 'views') == 'views'
                              else None)
            mlMesh = MeshTools.generateMesh(self.pList[0],self.nList[0],opts.generatePartitionedMeshFromFiles,
                                            restartArchive=restartArchive)

        theMesh = mlMesh.meshList[0].subdomainMesh
        
        theDomain = self.pList[0].domain

        if(hasattr(theDomain,'AdaptManager')):
            # attach the checkpointer
            if isinstance(theDomain,Domain.PUMIDomain):
                self.PUMIcheckpointer = Checkpoint.Checkpointer(self, theDomain.checkpointFrequency)
            self.AdaptHelper = AdaptHelper.PUMI_helper(self)
            self.AdaptHelper.reconstructMesh(theDomain,theMesh)
            self.AdaptHelper.getModels(theDomain.AdaptManager.modelDict)


        #TODO: this needs to be isolated MeshAdaptPUMI
        if so.useOneMesh:
            try:
                if (b"isotropicProteus" in theDomain.AdaptManager.sizeInputs):
                    mlMesh.meshList[0].subdomainMesh.size_field = numpy.ones((mlMesh.meshList[0].subdomainMesh.nNodes_global,1),'d')*1.0e-1
                if (b"anisotropicProteus" in theDomain.AdaptManager.sizeInputs):
                    mlMesh.meshList[0].subdomainMesh.size_scale = numpy.ones((mlMesh.meshList[0].subdomainMesh.nNodes_global,3),'d')
                    mlMesh.meshList[0].subdomainMesh.size_frame = numpy.ones((mlMesh.meshList[0].subdomainMesh.nNodes_global,9),'d')
            except:
                pass
        #
        mlMesh_nList.append(mlMesh)
        if so.useOneMesh:
            for p in pList[1:]: mlMesh_nList.append(mlMesh)

        if opts.viewMesh:
            logEvent("Attempting to visualize mesh")
            try:
                from proteusGraphical import vtkViewers
                vtkViewers.ViewMesh(mlMesh.meshList[0],viewMaterialTypes=True)
                vtkViewers.ViewBoundaryMesh(mlMesh.meshList[0],viewBoundaryMaterialTypes=True)
            except:
                logEvent("NumericalSolution ViewMesh failed for coarse mesh")
        for l in range(n.nLevels):
            try:
                logEvent(mlMesh.meshList[l].meshInfo())
            except:
                logEvent("meshInfo() method not implemented for this mesh type")
            if opts.viewMesh and opts.viewLevels and l > 0:
                logEvent("Attempting to visualize mesh")
                try:
                    from proteusGraphical import vtkViewers
                    vtkViewers.ViewMesh(mlMesh.meshList[l],title="mesh level %s " % l,
                                        viewMaterialTypes=True)
                    vtkViewers.ViewBoundaryMesh(mlMesh.meshList[l],title="boundary mesh level %s " % l,
                                                viewBoundaryMaterialTypes=True)
                except:
                    logEvent("NumericalSolution ViewMesh failed for mesh level %s" % l)

        Profiling.memory("Mesh")
        from collections import OrderedDict
        self.modelSpinUp = OrderedDict()
        for p in pList:
            p.coefficients.opts = self.opts
            if p.coefficients.sdInfo == {}:
                for ci,ckDict in p.coefficients.diffusion.items():
                    for ck in list(ckDict.keys()):
                        if (ci,ck) not in p.coefficients.sdInfo:
                            p.coefficients.sdInfo[(ci,ck)] = (numpy.arange(start=0,stop=p.nd**2+1,step=p.nd,dtype='i'),
                                                              numpy.array([list(range(p.nd)) for row in range(p.nd)],dtype='i').flatten())
                            logEvent("Numerical Solution Sparse diffusion information key "+repr((ci,ck))+' = '+repr(p.coefficients.sdInfo[(ci,ck)]))
        self.sList = sList
        self.mlMesh_nList = mlMesh_nList
        self.allocateModels()
        #collect models to be used for spin up
        for index in so.modelSpinUpList:
            self.modelSpinUp[index] = self.modelList[index]
        logEvent("Finished setting up models and solvers")
        if self.opts.save_dof:
            for m in self.modelList:
                for lm in m.levelModelList:
                    for ci in range(lm.coefficients.nc):
                        lm.u[ci].dof_last = lm.u[ci].dof.copy()
        self.archiveFlag= so.archiveFlag
        logEvent("Setting up SimTools for "+p.name)
        self.simOutputList = []
        self.auxiliaryVariables = {}
        if self.simFlagsList is not None:
            for p,n,simFlags,model,index in zip(pList,nList,simFlagsList,self.modelList,list(range(len(pList)))):
                self.simOutputList.append(SimTools.SimulationProcessor(flags=simFlags,nLevels=n.nLevels,
                                                                       pFile=p,nFile=n,
                                                                       analyticalSolution=p.analyticalSolution))
                model.simTools = self.simOutputList[-1]
                self.auxiliaryVariables[model.name]= [av.attachModel(model,self.ar[index]) for av in n.auxiliaryVariables]
        else:
            for p,n,s,model,index in zip(pList,nList,sList,self.modelList,list(range(len(pList)))):
                self.simOutputList.append(SimTools.SimulationProcessor(pFile=p,nFile=n))
                model.simTools = self.simOutputList[-1]
                model.viewer = Viewers.V_base(p,n,s)
                self.auxiliaryVariables[model.name]= [av.attachModel(model,self.ar[index]) for av in n.auxiliaryVariables]
        for avList in list(self.auxiliaryVariables.values()):
            for av in avList:
                av.attachAuxiliaryVariables(self.auxiliaryVariables)
        for model in self.modelList:
            logEvent("Auxiliary variable calculate_init for model %s" % (model.name,))
            for av in self.auxiliaryVariables[model.name]:
                av.calculate_init()
        logEvent(Profiling.memory("NumericalSolution memory",className='NumericalSolution',memSaved=memBase))
        if so.tnList is None:
            logEvent("Building tnList from model = "+pList[0].name+" nDTout = "+repr(nList[0].nDTout))
            nDTout = nList[0].nDTout
            if nDTout is None:
                #no output intervals given: the end time only
                logEvent("nDTout is None: using one output interval, [0, T]")
                nDTout = 1
            self.tnList=[float(n)*nList[0].T/float(nDTout)
                         for n in range(nDTout+1)]
        else:
            logEvent("Using tnList from so = "+so.name)
            self.tnList = so.tnList
        logEvent("Time sequence"+repr(self.tnList))
        logEvent("NAHeader Num Time Steps "+repr(len(self.tnList)-1))
        logEvent("Setting "+so.name+" systemStepController to object of type "+str(so.systemStepControllerType))
        self.systemStepController = so.systemStepControllerType(self.modelList,stepExact=so.systemStepExact)
        self.systemStepController.setFromOptions(so)
        logEvent("Finished NumericalSolution initialization")

    def allocateModels(self):
        self.modelList=[]
        self.lsList=[]
        self.nlsList=[]

        for p,n,s,mlMesh,index \
            in zip(self.pList,self.nList,self.sList,self.mlMesh_nList,list(range(len(self.pList)))):

            # a deck that does not set ``l_atol_res`` gets 1e-3 of its own ``nl_atol_res`` (default_n.l_atol_res is None):
            # resolved here, after the n file has set ``nl_atol_res``. The old default 1.0 let the Krylov solver accept
            # a zero update whenever the residual was below 1 (every article deck with a small nl_atol_res)
            if n.l_atol_res is None and n.nl_atol_res is not None:
                n.l_atol_res = 1.0e-3 * n.nl_atol_res

            if self.so.needEBQ_GLOBAL:
                n.needEBQ_GLOBAL = True

            if self.so.needEBQ:
                n.needEBQ = True
            ## \todo clean up tolerances: use rtol_u,atol_u and rtol_res, atol_res; allow scaling by mesh diameter
            ## \todo pass in options = (p,n) instead of using monster ctor signature
            tolList=[]
            linTolList=[]
            #the model has the levels of the mesh hierarchy it is built on: with useOneMesh that is the
            #first model's, whatever this model's n.nLevels says (a model with more levels in its n
            #file indexed past the end of its levelModelList)
            nLevels = len(mlMesh.meshList)
            for l in range(nLevels):
                #if mlMesh.meshList[l].hasGeometricInfo != True:
                #    mlMesh.meshList[l].computeGeometricInfo()

                #fac = (mlMesh.meshList[l].h/mlMesh.meshList[0].h)**2
                fac = 1.0
                tolList.append(n.tolFac*fac)
                linTolList.append(n.linTolFac*fac)

            logEvent("Setting up MultilevelTransport for "+p.name)
            model \
                = Transport.MultilevelTransport(p,
                                                n,
                                                mlMesh,
                                                OneLevelTransportType=p.LevelModelType)
            self.modelList.append(model)

            model.name = p.name
            logEvent("Setting "+model.name+" stepController to "+str(n.stepController))
            model.stepController = n.stepController(model,n)

            Profiling.memory("MultilevelTransport for "+p.name)
            logEvent("Setting up MultilevelLinearSolver for"+p.name)

            #allow options database to set model specific parameters?
            linear_solver_options_prefix = None
            if 'linear_solver_options_prefix' in dir(n):
                linear_solver_options_prefix = n.linear_solver_options_prefix

            (multilevelLinearSolver,directSolverFlag) = LinearSolvers.multilevelLinearSolverChooser(
                linearOperatorList = model.jacobianList,
                par_linearOperatorList = model.par_jacobianList,
                multilevelLinearSolverType = n.multilevelLinearSolver,
                computeSolverRates=n.computeLinearSolverRates,
                printSolverInfo=n.printLinearSolverInfo,
                levelLinearSolverType = n.levelLinearSolver,
                computeLevelSolverRates=n.computeLevelLinearSolverRates,
                printLevelSolverInfo=n.printLevelLinearSolverInfo,
                smootherType = n.linearSmoother,
                computeSmootherRates=n.computeLinearSmootherRates,
                printSmootherInfo=n.printLinearSmootherInfo,
                prolongList = model.meshTransfers.prolongList,
                restrictList = model.meshTransfers.restrictList,
                connectivityListList = [model.levelModelList[l].sparsityInfo for l in range(len(model.levelModelList))],
                relativeToleranceList = linTolList,
                absoluteTolerance = n.l_atol_res,
                solverMaxIts = n.linearSolverMaxIts,
                solverConvergenceTest=n.linearSolverConvergenceTest,
                cycles=n.linearWCycles,
                preSmooths=n.linearPreSmooths,
                postSmooths=n.linearPostSmooths,
                ##\todo logic needs to handle element boundary partition too
                parallelUsesFullOverlap=(n.nLayersOfOverlapForParallel > 0 or n.parallelPartitioningType == MeshTools.MeshParallelPartitioningTypes.node),
                par_duList=model.par_duList,
                solver_options_prefix=linear_solver_options_prefix,
                coarseSolver=n.linearCoarseSolver,
                computeEigenvalues = n.computeEigenvalues,
                linearSmootherOptions = n.linearSmootherOptions)
            self.lsList.append(multilevelLinearSolver)
            Profiling.memory("MultilevelLinearSolver for "+p.name)
            logEvent("Setting up MultilevelNonLinearSolver for "+p.name)
            self.nlsList.append(NonlinearSolvers.multilevelNonlinearSolverChooser(
                model.levelModelList,
                model.jacobianList,
                model.par_jacobianList,
                duList=model.duList,
                par_duList=model.par_duList,
                multilevelNonlinearSolverType = n.multilevelNonlinearSolver,
                computeSolverRates=n.computeNonlinearSolverRates,
                solverConvergenceTest=n.nonlinearSolverConvergenceTest,
                levelSolverConvergenceTest=n.levelNonlinearSolverConvergenceTest,
                printSolverInfo=n.printNonlinearSolverInfo,
                relativeToleranceList = tolList,
                absoluteTolerance = n.nl_atol_res,
                levelNonlinearSolverType=n.levelNonlinearSolver,
                computeLevelSolverRates=n.computeNonlinearLevelSolverRates,
                printLevelSolverInfo=n.printNonlinearLevelSolverInfo,
                smootherType = n.nonlinearSmoother,
                computeSmootherRates=n.computeNonlinearSmootherRates,
                printSmootherInfo=n.printNonlinearSmootherInfo,
                preSmooths=n.nonlinearPreSmooths,
                postSmooths=n.nonlinearPostSmooths,
                cycles=n.nonlinearWCycles,
                maxSolverIts=n.maxNonlinearIts,
                prolong_bcList = model.meshTransfers.prolong_bcListDict,
                restrict_bcList = model.meshTransfers.restrict_bcListDict,
                restrict_bcSumList = model.meshTransfers.restrict_bcSumListDict,
                prolongList = model.meshTransfers.prolongList,
                restrictList = model.meshTransfers.restrictList,
                restrictionRowSumList = model.meshTransfers.restrictSumList,
                connectionListList=[model.levelModelList[l].sparsityInfo for l in range(len(model.levelModelList))],
                linearSolverList=multilevelLinearSolver.solverList,
                linearDirectSolverFlag=directSolverFlag,
                solverFullNewtonFlag=n.fullNewtonFlag,
                levelSolverFullNewtonFlag=n.fullNewtonFlag,
                smootherFullNewtonFlag=n.fullNewtonFlag,
                EWtol=n.useEisenstatWalker,
                maxLSits=n.maxLineSearches,
                #\todo need to add logic in multilevel NL solver chooser to account for numerical method's stencil as well
                parallelUsesFullOverlap=(n.nLayersOfOverlapForParallel > 0 or n.parallelPartitioningType == MeshTools.MeshParallelPartitioningTypes.node),
                nonlinearSolverNorm = n.nonlinearSolverNorm,
                nonlinearSolverUNorm = getattr(n, 'nonlinearSolverUNorm', None),
                relativeToleranceDu = getattr(n, 'nl_rtol_du', 1.0e-4),
                absoluteToleranceDu = getattr(n, 'nl_atol_du', 1.0e-16)))
            model.solver=self.nlsList[-1]
            model.viewer = Viewers.V_base(p,n,s)
            Profiling.memory("MultilevelNonlinearSolver for"+p.name)

    ## compute the solution

    @_with_numerics_petsc_options
    def calculateSolution(self,runName):
        """ Cacluate the PDEs numerical solution.

        Parameters
        ----------
        runName : str
            A name for the calculated solution.

        Returns True when a system step failed after the controller's retries (parun then exits 1). Raises
        StepTimeError, on every rank, when a time or time step goes non-finite or the system time stops moving
        forward (see _checkStepTimes); the archives are closed first.
        """
        try:
            return self._calculateSolution(runName)
        except StepTimeError:
            for index, model in enumerate(self.modelList):
                self.finalizeViewSolution(model)
                self.closeArchive(model, index)
            raise

    def _calculateSolution(self,runName):
        self._retryingSystemStep = False
        self._acceptedSystemTime = None
        self._systemStepRetries = 0
        self._systemStepFailed = False
        if self.wallClock is not None and hasattr(self.pList[0].domain, "AdaptManager"):
            #an adaptive PUMI run checkpoints through its own Checkpointer, whose restart is not a parun -H
            logEvent("WARNING: --wall-limit is not supported with PUMI mesh adaptivity (see its own checkpoint "
                     "frequency); the run has no wall limit", level=0)
            self.wallClock = None


        logEvent("Setting initial conditions",level=0)
        self._archivedDofs = {}
        for index,p,n,m,simOutput in zip(list(range(len(self.modelList))),self.pList,self.nList,self.modelList,self.simOutputList):
            if self.opts.hotStart:
                logEvent("Setting initial conditions from hot start file for "+p.name)
                # The archive's own record of the times it holds, rather
                # than walking four levels of [-1] into the XML tree to
                # reach a <Time> element's attributes. That walk read the
                # last child of Domain, its last grid, and that grid's
                # first child, and broke silently if any of those
                # positions moved.
                archiveTimes = self.ar[index].archived_times
                assert archiveTimes, \
                    ("hot start archive %s records no timesteps"
                     % (self.ar[index].filename,))
                # the latest step at or before the requested time (up to the archive's rounding)
                tCount = hot_start_step(archiveTimes, self.opts.hotStartTime)
                time = archiveTimes[tCount]
                self._checkHotStartMesh(index, m, tCount)
                self.ar[index].continue_from(tCount, mode=self.hotStartMode, state_mode=self.stateMode)
                if tCount > 0:
                    dt = time - archiveTimes[tCount - 1]
                else:
                    logEvent("Not enough steps in hot start file set set dt, setting dt to 1.0")
                    dt = 1.0
                logEvent("Hot starting from time step t = "+repr(time))
                #the number of nodes in an adapted mesh is not necessarily going to be the same as that of the solution field when archived...but it's not important because things should be bookkept correctly later on
                #if not isinstance(p.domain,Domain.PUMIDomain):

                m.stepController.t_model_last=time
                for lm,lu,lr in zip(m.levelModelList,m.uList,m.rList):
                    for cj in range(lm.coefficients.nc):

                        if not isinstance(self.pList[0].domain,Domain.PUMIDomain):
                          if hasattr(lm.u[cj].femSpace, "readFunctionXdmf"):
                            lm.u[cj].femSpace.readFunctionXdmf(self.ar[index],lm.u[cj],tCount)
                          else:
                            # a space whose frame this run cannot read (the discontinuous Galerkin spaces): its dofs
                            # are the solver state's (``dof<ci>`` of the unknowns owner), put back by
                            # restoreSolverStates, which refuses a hot start that has no usable state
                            self._dofsFromState.add(m.name)
                        lm.setFreeDOF(lu)
                        lm.timeIntegration.tLast = time
                        lm.timeIntegration.t = time
                        lm.timeIntegration.dt = dt
                #the dofs the archived step ended with: the coefficient evaluations and the spin-up below
                #may change them, and a continue hot start puts them back (restoreArchivedDofs)
                self._archivedDofs[index] = [[lm.u[cj].dof.copy() for cj in range(lm.coefficients.nc)]
                                             for lm in m.levelModelList]
                self._restoreHdivVelocity(m, index, tCount)
                self.tCount = tCount
            elif p.initialConditions is not None:
                logEvent("Setting initial conditions for "+p.name)
                m.setInitialConditions(p.initialConditions,self.tnList[0])
                #It's only safe to calculate the solution and solution
                #gradients because the models aren't attached yet
                for lm in m.levelModelList:
                    lm.calculateSolutionAtQuadrature()
            else:
                logEvent("No initial conditions provided for model "+p.name)
        if self.opts.hotStart:
            # the history and gauge files keep their rows up to the restart instant, before the gauges sample it
            Gauges.resume_history_files(time)
        for model in self.modelList:
            for av in self.auxiliaryVariables[model.name]:
                # auxiliary variables need not derive from AV_base
                getattr(av, "calculate_initial_solution", lambda: None)()
        if self.opts.hotStart:
            if time >= self.tnList[-1] - 1.0e-5:
                # The archive's step is the run's final time (or later): there is nothing left to compute, and the
                # archive already holds this step with its solver state. The old code shifted the output times by
                # ``time`` and ran the whole deck again (a hot start at T went on to 2T). The models are still built
                # and initialized below with a first interval after ``time`` (their step controllers read it), but
                # no interval is stepped and nothing is written.
                logEvent("Hot start at t = %g, the final time %g: nothing to compute, the archive is left as it is" %
                         (time, self.tnList[-1]), level=0)
                self.tnList = [time + i for i in self.tnList]
                self.tnList.insert(1, 0.9*self.tnList[0]+0.1*self.tnList[1])
                self._hotStartedAtFinalTime = True

            else:
                tnListNew=[time]
                for n,t in enumerate(self.tnList):
                    if time < t-1.0e-8:
                        tnListNew.append(t)
                self.tnList=tnListNew
                logEvent("Hotstarting, new tnList is"+repr(self.tnList))
        else:
            self.tCount=0#time step counter


        logEvent("Attaching models and running spin-up step if requested")
        self.firstStep = True ##\todo get rid of firstStep flag in NumericalSolution if possible?
        spinup = []
        if (not self.opts.hotStart) or (not self.so.skipSpinupOnHotstart):
            for index,m in self.modelSpinUp.items():
                spinup.append((self.pList[index],self.nList[index],m,self.simOutputList[index]))
        for index,m in enumerate(self.modelList):
            logEvent("Attaching models to model "+m.name)
            m.attachModels(self.modelList)
            if index not in self.modelSpinUp:
                spinup.append((self.pList[index],self.nList[index],m,self.simOutputList[index]))
        for m in self.modelList:
            for lm,lu,lr in zip(m.levelModelList,
                                m.uList,
                                m.rList):
                #calculate the coefficients, any explicit-in-time
                #terms will be wrong
                lm.getResidual(lu,lr)
        for p,n,m,simOutput in spinup:
            logEvent("Attaching models to model "+p.name)
            m.attachModels(self.modelList)
            if m in list(self.modelSpinUp.values()):
                logEvent("Spin-Up Estimating initial time derivative and initializing time history for model "+p.name)
                #now the models are attached so we can calculate the coefficients
                for lm,lu,lr in zip(m.levelModelList,
                                    m.uList,
                                    m.rList):
                    #calculate the coefficients, any explicit-in-time
                    #terms will be wrong
                    lm.getResidual(lu,lr)
                    #post-process velocity
                    #lm.calculateAuxiliaryQuantitiesAfterStep()
                    #load in the initial conditions into time
                    #integration history to get explict terms right
                    lm.initializeTimeHistory()
                    lm.timeIntegration.initializeSpaceHistory()
                    #recalculate coefficients
                    lm.getResidual(lu,lr)
                    #calculate consistent time derivative
                    lm.estimate_mt()
                    #post-process velocity
                    lm.calculateAuxiliaryQuantitiesAfterStep()
                logEvent("Spin-Up Choosing initial time step for model "+p.name)
                m.stepController.initialize_dt_model(self.tnList[0],self.tnList[1])
                #mwf what if user wants spin-up to be over (t_0,t_1)?

                if m.stepController.stepExact and m.stepController.t_model_last != self.tnList[1]:
                    logEvent("Spin-up step exact called for model %s" % (m.name,),level=3)
                    m.stepController.stepExact_model(self.tnList[1])
                logEvent("Spin-Up Initializing time history for model step controller")

                m.stepController.initializeTimeHistory()
                m.stepController.setInitialGuess(m.uList,m.rList)

                solverFailed = m.solver.solveMultilevel(uList=m.uList,
                                                        rList=m.rList,
                                                        par_uList=m.par_uList,
                                                        par_rList=m.par_rList)
                Profiling.memory("solver.solveMultilevel")
                if solverFailed:
                    logEvent("Spin-Up Step Failed t=%12.5e, dt=%12.5e for model %s, CONTINUING ANYWAY!" %  (m.stepController.t_model,
                                                                                                     m.stepController.dt_model,
                                                                                                     m.name))

                else:
                    if n.restrictFineSolutionToAllMeshes:
                        logEvent("Using interpolant of fine mesh an all meshes")
                        self.restrictFromFineMesh(m)
                    self.postStep(m)
                    self.systemStepController.modelStepTaken(m,self.tnList[0])
                    self.endSystemStep(accepted=True)
                    logEvent("Spin-Up Step Taken, Model step t=%12.5e, dt=%12.5e for model %s" % (m.stepController.t_model,
                                                                                             m.stepController.dt_model,
                                                                                             m.name))

        for p,n,m,simOutput,index in zip(self.pList,self.nList,self.modelList,self.simOutputList,list(range(len(self.pList)))):
            if not self.opts.hotStart:
                logEvent("Archiving initial conditions")
                self.archiveInitialSolution(m,index)
            #a hot-started archive seeded its domain with the collections
            #the archive already has when it was opened
            #if(not hasattr(self.pList[0].domain,'PUMIMesh') and not self.opts.hotStart):
            self.initializeViewSolution(m)
            logEvent("Estimating initial time derivative and initializing time history for model "+p.name)
            #now the models are attached so we can calculate the coefficients
            for lm,lu,lr in zip(m.levelModelList,
                                m.uList,
                                m.rList):
                if self.opts.save_dof:
                    import copy
                    lm.u_store = lm.u.copy()
                    for ci in range(0,lm.coefficients.nc):
                        lm.u_store[ci] = lm.u[ci].copy()

                    # lu is this level's unknown vector; uList[0] is the coarsest,
                    # and setUnknowns indexes it from C with no bounds check.
                    lm.setUnknowns(lu)
                    for ci in range(lm.coefficients.nc):
                        lm.u[ci].dof_last_last[:] = lm.u[ci].dof_last
                        lm.u[ci].dof_last[:] = lm.u[ci].dof
                        lm.u[ci].dof[:] = lm.u_store[ci].dof

                #calculate the coefficients, any explicit terms will be wrong
                lm.timeTerm=False
                lm.getResidual(lu,lr)
                #post-process velocity
                #lm.calculateAuxiliaryQuantitiesAfterStep()
                #load in the initial conditions into time integration history to get explict terms right
                lm.initializeTimeHistory()
                lm.timeIntegration.initializeSpaceHistory()
                #recalculate  coefficients with the explicit terms correct
                lm.getResidual(lu,lr)
                #post-process velocity
                #lm.calculateAuxiliaryQuantitiesAfterStep()
                lm.timeTerm=True
                #calculate consistent
                lm.estimate_mt()
                #
            logEvent("Choosing initial time step for model "+p.name)
            m.stepController.initialize_dt_model(self.tnList[0],self.tnList[1])
            #recalculate  with all terms ready
            for lm,lu,lr in zip(m.levelModelList,
                                m.uList,
                                m.rList):
                lm.getResidual(lu,lr)
            logEvent("Initializing time history for model step controller")
            m.stepController.initializeTimeHistory()
        self.systemStepController.initialize_dt_system(self.tnList[0],self.tnList[1]) #may reset other dt's
        if self.opts.hotStart:
            #the spin-up above, and the step controllers' initializeTimeHistory
            #in initialize_dt_system, rebuilt the lag state from the restart
            #state; put back the state the archived step ended with
            restored = self.restoreSolverStates(self.tCount)
            #a copy of every model's dofs, needed only by that restore: do not hold it for the whole run
            self._archivedDofs = {}
            if restored:
                #the models' first-step branches (a low-order first step, no extrapolation from the
                #previous solutions) belong to a run with no history; this one has its history back
                self.firstStep = False
            synced = [m for m in self.modelList if hasattr(m.stepController,"syncAfterRestore")]
            if synced:
                for m in synced:
                    m.stepController.syncAfterRestore()
                self.systemStepController.choose_dt_system()
        logEvent("Starting time stepping",level=0)
        systemStepFailed=False
        stepFailed=False


        if(hasattr(self.pList[0].domain,"AdaptManager")):
            self.AdaptHelper.setProperties()
        #### Perform an initial adapt after applying initial conditions ####
        # The initial adapt is based on interface, but will eventually be generalized to any sort of initialization
        # Needs to be placed here at this time because of the post-adapt routine requirements

        if(hasattr(self.pList[0].domain,"AdaptManager")):
            self.AdaptHelper.initialAdapt()

        #NS_base has a fairly complicated time stepping loop structure
        #to accommodate fairly general split operator approaches. The
        #outer loop is over user defined time intervals for the entire
        #system of models. The next loop is over potentially adaptive
        #steps for the entire system. The next loop is for iterations
        #over the entire system such as for interactive split
        #operator. The next loop is for a sequence of model steps such
        #as for alternating split operator or fractional step
        #schemes. The next loop is for each model to step, potentially
        #adaptively, to the time in the stepSequence. Lastly there is
        #a loop for substeps(stages).

       # for p,n,m,simOutput,index in zip(self.pList,self.nList,self.modelList,self.simOutputList,range(len(self.pList))):
       #   for lm,lu,lr in zip(m.levelModelList,
       #                         m.uList,
       #                         m.rList):
       #     lm.getResidual(lu,lr)
       #     print "Initial Field \n %s" % lu
       #     print "Initial Residual \n %s" % lr
       #     print "Min / Max residual %s / %s" %(lr.min(),lr.max())

        self.nSequenceSteps = 0
        nSequenceStepsLast=self.nSequenceSteps # prevent archiving the same solution twice
        self.nSolveSteps=0


        self.opts.save_dof = True
        if self.opts.save_dof:
            import copy
            for m in self.modelList:
                for level, lm in enumerate(m.levelModelList):
                    lm.u_store = lm.u.copy()
                    for ci in range(0,lm.coefficients.nc):
                        lm.u_store[ci] = lm.u[ci].copy()

                    lm.setUnknowns(m.uList[level])
                    for ci in range(lm.coefficients.nc):
                        lm.u[ci].dof_last_last[:] = lm.u[ci].dof_last
                        lm.u[ci].dof_last[:] = lm.u[ci].dof
                        lm.u[ci].dof[:] = lm.u_store[ci].dof

        #### If PUMI and hotstarting then decode info and proceed with restart ####
        #### This has to be done after the dof histories are saved because DOF histories are already present on the mesh ####

        if (hasattr(self.pList[0].domain, 'AdaptManager') and self.opts.hotStart):
          f = open(self.pList[0].domain.checkpointInfo, 'r')
          import json
          previousInfo = json.load(f)
          f.close()
          if(previousInfo["checkpoint_status"]=="endsystem"):
            self.AdaptHelper.hotstartWithPUMI()
            self.opts.hotStart = False
            #Need to clean mesh for output again
            self.pList[0].domain.AdaptManager.cleanMesh()
        ####

        import time
        if hasattr(self.so,'measureSpeedOfCode'):
            measureSpeed = self.so.measureSpeedOfCode
        elif hasattr(n,'measureSpeedOfCode'):
            measureSpeed = n.measureSpeedOfCode
        else:
            measureSpeed = False
        #
        append=False
        startToMeasureSpeed = False
        numTimeSteps=0
        start=0

        intervals = [] if getattr(self, "_hotStartedAtFinalTime", False) else zip(self.tnList[:-1], self.tnList[1:])
        for (self.tn_last,self.tn) in intervals:
            logEvent("==============================================================",level=0)
            logEvent("Solving over interval [%12.5e,%12.5e]" % (self.tn_last,self.tn),level=0)
            logEvent("==============================================================",level=0)
            if measureSpeed and startToMeasureSpeed and numTimeSteps==0 and self.comm.isMaster():
                start = time.time()
                logEvent("**********... start measuring speed of the code",level=1)
            #
#            logEvent("NumericalAnalytics Time Step " + `self.tn`, level=0)

            if self.systemStepController.stepExact and self.systemStepController.t_system_last != self.tn:
                self.systemStepController.stepExact_system(self.tn)
            # checked before the comparison: a nan t_system_last fails it and would end the run as if done
            while self._checkStepTimes() and self.systemStepController.t_system_last < self.tn:
                logEvent("System time step t=%12.5e, dt=%12.5e" % (self.systemStepController.t_system,
                                                              self.systemStepController.dt_system),level=3)

                while (not self.systemStepController.converged() and
                       not systemStepFailed):


                    if (hasattr(self.pList[0].domain, 'AdaptManager') and self.opts.hotStart):
                      self.hotstartWithPUMI()
                      self.opts.hotStart = False
                      #Need to clean mesh for output again
                      self.pList[0].domain.AdaptManager.cleanMesh()

                    #This should be the only place dofs are saved otherwise there might be a double-shift for last_last
                    self.opts.save_dof = True
                    if self._retryingSystemStep:
                        # a retry of the same system step: start again from the step's initial state, not from
                        # the failed attempt (and do not shift the dof history a second time)
                        self._retryingSystemStep = False
                        self.restoreSystemStepState()
                    elif self.opts.save_dof:
                        import copy
                        for m in self.modelList:
                            # uList is per level: with nLevels > 1 this used
                            # uList[0] for every level model, so every level
                            # above the coarsest handed setUnknowns a vector
                            # shorter than its own dof count.
                            # copyBetweenFreeUnknownsAndGlobalUnknowns indexes
                            # it from C without bounds checking, which read off
                            # the end -- harmless-looking in serial, corrupting
                            # in parallel.
                            for level, lm in enumerate(m.levelModelList):
                                lm.u_store = lm.u.copy()
                                for ci in range(lm.coefficients.nc):
                                    lm.u_store[ci] = lm.u[ci].copy()
                                lm.setUnknowns(m.uList[level])
                                for ci in range(lm.coefficients.nc):
                                    lm.u[ci].dof_last_last[:] = lm.u[ci].dof_last
                                    lm.u[ci].dof_last[:] = lm.u[ci].dof
                                for ci in range(lm.coefficients.nc):
                                    lm.u[ci].dof[:] = lm.u_store[ci].dof
                                #lm.setFreeDOF(m.uList[0])
                        logEvent("saving previous velocity dofs %s" % self.nSolveSteps)
                        self.saveSystemStepState()


                    logEvent("Split operator iteration %i" % (self.systemStepController.its,),level=3)
                    self.nSequenceSteps += 1
                    for (self.t_stepSequence,model) in self.systemStepController.stepSequence:

                        logEvent("NumericalAnalytics Model %s " % (model.name), level=5)
                        logEvent("Model: %s" % (model.name),level=1)
                        logEvent("NumericalAnalytics Time Step " + repr(self.t_stepSequence), level=7)
                        logEvent("Fractional step %12.5e for model %s" % (self.t_stepSequence,model.name),level=3)
                        for m in model.levelModelList:
                            if m.movingDomain and m.tLast_mesh != self.systemStepController.t_system_last:
                                m.t_mesh = self.systemStepController.t_system_last
                                m.updateAfterMeshMotion()
                                m.tLast_mesh = m.t_mesh

                        self.preStep(model)
                        self.setWeakDirichletConditions(model)

                        stepFailed = False
                        if model.stepController.stepExact and model.stepController.t_model_last != self.t_stepSequence:
                            logEvent("Step exact called for model %s" % (model.name,),level=3)
                            model.stepController.stepExact_model(self.t_stepSequence)
                        while (model.stepController.t_model_last < self.t_stepSequence and
                               not stepFailed and
                               not self.systemStepController.exitModelStep[model]):
                            self._checkStepTimes(model)
                            logEvent("Model step t=%12.5e, dt=%12.5e for model %s" % (model.stepController.t_model,
                                                                                 model.stepController.dt_model,
                                                                                 model.name),level=3)
                            for self.tSubstep in model.stepController.substeps:

                                logEvent("Model substep t=%12.5e for model %s" % (self.tSubstep,model.name),level=3)
                                #TODO: model.stepController.substeps doesn't seem to be updated after a solver failure unless model.stepController.stepExact is true
                                logEvent("Model substep t=%12.5e for model %s model.timeIntegration.t= %12.5e" % (self.tSubstep,model.name,model.levelModelList[-1].timeIntegration.t),level=3)



                                model.stepController.setInitialGuess(model.uList,model.rList)
                                solverFailed = model.solver.solveMultilevel(uList=model.uList,
                                                                            rList=model.rList,
                                                                            par_uList=model.par_uList,
                                                                            par_rList=model.par_rList)
                                if Profiling.logLevel > 10:
                                    model.viewJacobian(file_prefix='dump_{0:s}_{1:s}_{2:s}'.format(runName, model.name,repr(self.tSubstep)))

                                Profiling.memory("solver.solveMultilevel")
                                if self.opts.wait:
                                    input("Hit any key to continue")
                                if solverFailed:
                                    break
                                else:
                                    if n.restrictFineSolutionToAllMeshes:
                                        logEvent("Using interpolant of fine mesh an all meshes")
                                        self.restrictFromFineMesh(model)
                                    model.stepController.updateSubstep()
                            #end model substeps
                            if solverFailed:
                                logEvent("Step failed due to solver failure")
                                stepFailed = not self.systemStepController.retryModelStep_solverFailure(model)
                            elif model.stepController.errorFailure():
                                logEvent("Step failed due to error failure")
                                stepFailed = not self.systemStepController.retryModelStep_errorFailure(model)
                            else:
                                #set up next step
                                self.systemStepController.modelStepTaken(model,self.t_stepSequence)
                                logEvent("Step Taken, t_stepSequence= %s Model step t=%12.5e, dt=%12.5e for model %s" % (self.t_stepSequence,
                                                                                                                         model.stepController.t_model,
                                                                                                                         model.stepController.dt_model,
                                                                                                                         model.name),level=3)

                        #end model step
                        if stepFailed:
                            logEvent("Sequence step failed")
                            if not self.systemStepController.ignoreSequenceStepFailure(model):
                                break
                            else:
                                logEvent("IGNORING STEP FAILURE")
                                self.postStep(model)
                                self.systemStepController.sequenceStepTaken(model)
                        else:
                            self.postStep(model)
                            self.systemStepController.sequenceStepTaken(model)
                    #end model split operator step
                    if stepFailed:
                        systemStepFailed = not self.systemStepController.retrySequence_modelStepFailure()
                        if not systemStepFailed:
                            stepFailed=False
                            self._retryingSystemStep = True
                            self._systemStepRetries += 1
                            logEvent("Retrying sequence")
                            # the step the controller cut to for the retry
                            self._checkStepTimes(model, retry=True)
                        else:
                            logEvent("Sequence failed")
                    else:
                        self.firstStep=False
                        systemStepFailed=False
                        self._systemStepRetries = 0
                        logEvent("Step Taken, Model step t=%12.5e, dt=%12.5e for model %s" % (model.stepController.t_model,
                                                                                              model.stepController.dt_model,
                                                                                              model.name))
                        self.systemStepController.sequenceTaken()
                        self.endSystemStep(accepted=True)
                        for index,model in enumerate(self.modelList):
                            self.viewSolution(model,index)
                        if self.archiveFlag == ArchiveFlags.EVERY_MODEL_STEP:
                            self.tCount+=1
                            for index,model in enumerate(self.modelList):
                                # the frame now, its solver state at the end of the system step: the system step
                                # controller has not yet taken the step into its history and chosen the next one
                                self.archiveSolution(model,index,self.systemStepController.t_system,deferState=True)
                #end system split operator sequence
                if systemStepFailed:
                    self._systemStepFailed = True
                    self._stateDeferred.clear()
                    logEvent("System Step Failed")
                    #go ahead and update as if the time step had succeeded
                    self.postStep(model)
                    self.systemStepController.modelStepTaken(model,self.t_stepSequence)
                    self.systemStepController.sequenceTaken()
                    self.endSystemStep(accepted=True)
                    self.systemStepController.updateTimeHistory()
                    #you're dead if retrySequence didn't work
                    logEvent("Step Failed, Model step t=%12.5e, dt=%12.5e for model %s" % (model.stepController.t_model,
                                                                                           model.stepController.dt_model,
                                                                                           model.name))
                    break
                else:
                    self.systemStepController.updateTimeHistory()
                    logEvent("Step Taken, System time step t=%12.5e, dt=%12.5e" % (self.systemStepController.t_system,
                                                                                   self.systemStepController.dt_system))
                    self.systemStepController.choose_dt_system()
                    logEvent("Potential System time step t=%12.5e, dt=%12.5e for next step" % (self.systemStepController.t_system,
                                                                                               self.systemStepController.dt_system))
                    if self.systemStepController.stepExact and self.systemStepController.t_system_last != self.tn:
                        self.systemStepController.stepExact_system(self.tn)
                #
                for model in self.modelList:
                    for av in self.auxiliaryVariables[model.name]:
                        av.calculate()
                if self.archiveFlag == ArchiveFlags.EVERY_MODEL_STEP:
                    self._archiveDeferredStates()
                if self.archiveFlag == ArchiveFlags.EVERY_SEQUENCE_STEP:
                    self.tCount+=1
                    for index,model in enumerate(self.modelList):
                        self.archiveSolution(model,index,self.systemStepController.t_system_last)

                #can only handle PUMIDomain's for now
                #if(self.tn < 0.05):
                #  self.nSolveSteps=0#self.nList[0].adaptMesh_nSteps-2
                self.nSolveSteps += 1
                #import gc; gc.collect()
                if(hasattr(self.pList[0].domain,"AdaptManager")):
                    if(self.AdaptHelper.PUMI_estimateError()):
                        self.AdaptHelper.PUMI_adaptMesh()
                #
                if measureSpeed and startToMeasureSpeed and self.comm.isMaster():
                    numTimeSteps += 1
                    logEvent("**********... end of time step. Number of time steps (to measure speed of the code): " + str(numTimeSteps),level=1)
                if measureSpeed and numTimeSteps==100 and self.comm.isMaster():
                    end = time.time()
                    Nproc = self.comm.size()
                    NDOFs=0
                    for i,mod in enumerate(self.modelList):
                        if (i in self.so.modelSpinUpList) == False: #To remove spin up models
                            NDOFs += mod.par_uList[0].size if mod.par_uList[0] is not None else len(mod.uList[0])
                    #
                    if append==False:
                        mode="w"
                    else:
                        mode="a"
                    with open ("speed_measurement.txt",mode) as file:
                        append=True
                        # write file and log this event
                        multiple_line_string = """ ******************** Measurements of speed ********************
                        Num of time steps: {nts:d}
                        Total time: {t:f}
                        Num of processors: {Nproc:d}
                        Total num of DOFs: {NDOFs:d}
                        Num of DOFs per processor: {aux1:d}
                        Time per time step, per DOF, per processor: {aux2:.4E} \n""".format(nts=numTimeSteps,
                                                                                            t=(end-start),
                                                                                            Nproc=Nproc,
                                                                                            NDOFs=NDOFs,
                                                                                            aux1=int(NDOFs/Nproc),
                                                                                            aux2=(end-start)/numTimeSteps*Nproc/NDOFs)
                        file.write(multiple_line_string)
                        logEvent(multiple_line_string,level=4)
                    #
                    measureSpeed = False
                #
                # the last thing of a system step: stop here for the wall limit, unless the run is done. The frame
                # of this time is written below (the end of the interval), or is the one just written
                if (self.wallClock is not None and
                        not self._atFinalStep(self.systemStepController.t_system_last) and
                        self._wallLimitReached()):
                    self.wallLimitStop = True
                    break
            if measureSpeed and startToMeasureSpeed and self.comm.isMaster():
                end = time.time()
                Nproc = self.comm.size()
                NDOFs=0
                for i,mod in enumerate(self.modelList):
                    if (i in self.so.modelSpinUpList) == False:
                        NDOFs += mod.par_uList[0].size if mod.par_uList[0] is not None else len(mod.uList[0])
                #
                if append==False:
                    mode="w"
                else:
                    mode="a"
                with open ("speed_measurement.txt",mode) as file:
                    append=True
                    # write file and log this event
                    multiple_line_string = """ ******************** Measurements of speed ********************
                    Num of time steps: {nts:d}
                    Total time: {t:f}
                    Num of processors: {Nproc:d}
                    Total num of DOFs: {NDOFs:d}
                    Num of DOFs per processor: {aux1:d}
                    Time per time step, per DOF, per processor: {aux2:.4E} \n""".format(nts=numTimeSteps,
                               t=(end-start),
                               Nproc=Nproc,
                               NDOFs=NDOFs,
                               aux1=int(NDOFs/Nproc),
                               aux2=(end-start)/numTimeSteps*Nproc/NDOFs)
                    file.write(multiple_line_string)
                    logEvent(multiple_line_string,level=4)
                #
                measureSpeed = False
            #
            #end system step iterations
            if self.archiveFlag == ArchiveFlags.EVERY_USER_STEP and self.nSequenceSteps > nSequenceStepsLast:
                nSequenceStepsLast = self.nSequenceSteps
                self.tCount+=1
                for index,model in enumerate(self.modelList):
                    self.archiveSolution(model,index,self.systemStepController.t_system_last)

            if systemStepFailed or self.wallLimitStop:
                break

            if measureSpeed and self.comm.isMaster():
                startToMeasureSpeed = True
            if measureSpeed==False and append==True:
                measureSpeed=True
                numTimeSteps=0
            #
        if self.wallLimitStop:
            return self._finishAtWallLimit()
        logEvent("Finished calculating solution",level=3)
        # compute auxiliary quantities at last time step
        for index,model in enumerate(self.modelList):
            if hasattr(model.levelModelList[-1],'runAtEOS'):
                model.levelModelList[-1].runAtEOS()

        if(hasattr(self.pList[0].domain,"AdaptManager")):
        #Transfer solution to PUMI mesh for output
          self.pList[0].domain.AdaptManager.PUMIAdapter.transferFieldToPUMI(b"coordinates",
            self.modelList[0].levelModelList[0].mesh.nodeArray)

          for m in self.modelList:
            for lm in m.levelModelList:
              coef = lm.coefficients
              if coef.vectorComponents is not None:
                vector=numpy.zeros((lm.mesh.nNodes_global,3),'d')
                for vci in range(len(coef.vectorComponents)):
                  vector[:,vci] = lm.u[coef.vectorComponents[vci]].dof[:]
                self.pList[0].domain.AdaptManager.PUMIAdapter.transferFieldToPUMI(
                   coef.vectorName.encode('utf-8'), vector)
                #Transfer dof_last
                for vci in range(len(coef.vectorComponents)):
                  vector[:,vci] = lm.u[coef.vectorComponents[vci]].dof_last[:]
                self.pList[0].domain.AdaptManager.PUMIAdapter.transferFieldToPUMI(
                     coef.vectorName.encode('utf-8')+b"_old", vector)
                #Transfer dof_last_last
                for vci in range(len(coef.vectorComponents)):
                  vector[:,vci] = lm.u[coef.vectorComponents[vci]].dof_last_last[:]
                self.pList[0].domain.AdaptManager.PUMIAdapter.transferFieldToPUMI(
                     coef.vectorName.encode('utf-8')+b"_old_old", vector)
                del vector

              for ci in range(coef.nc):
                if coef.vectorComponents is None or \
                  ci not in coef.vectorComponents:
                  scalar=numpy.zeros((lm.mesh.nNodes_global,1),'d')
                  scalar[:,0] = lm.u[ci].dof[:]
                  self.pList[0].domain.AdaptManager.PUMIAdapter.transferFieldToPUMI(
                      coef.variableNames[ci].encode('utf-8'), scalar)
                  #Transfer dof_last
                  scalar[:,0] = lm.u[ci].dof_last[:]
                  self.pList[0].domain.AdaptManager.PUMIAdapter.transferFieldToPUMI(
                     coef.variableNames[ci].encode('utf-8')+b"_old", scalar)
                  #Transfer dof_last_last
                  scalar[:,0] = lm.u[ci].dof_last_last[:]
                  self.pList[0].domain.AdaptManager.PUMIAdapter.transferFieldToPUMI(
                     coef.variableNames[ci].encode('utf-8')+b"_old_old", scalar)
                  del scalar

          self.pList[0].domain.AdaptManager.PUMIAdapter.writeMesh(b"finalMesh.smb")
          if((self.PUMIcheckpointer.frequency>0) ):
            self.modelListOld = self.modelList
            self.PUMIcheckpointer.checkpoint(self.systemStepController.t_system_last)

        for index,model in enumerate(self.modelList):
            self.finalizeViewSolution(model)
            self.closeArchive(model,index)

        return systemStepFailed
    def _finishAtWallLimit(self):
        """The run has stopped at a step boundary for its wall limit: make the last frame a checkpoint, close the
        archives and return (parun then exits with WallLimit.CHECKPOINT_EXIT_STATUS). No end-of-simulation work:
        the run is not over.

        The frame of this time is the one the stop left: ``archiveSolution`` writes the solver state with it
        (``wallLimitStop`` makes every frame due it), so a ``parun -H`` of the next leg reads that frame, whose
        stamp matches, and continues exactly. The per-step archive flags wrote their frame before the stop was
        decided, so a model whose last frame has no state gets it here."""
        import time
        t = self.systemStepController.t_system_last
        started = time.time()
        written = 0
        for index, model in enumerate(self.modelList):
            if self.archiveFlag == ArchiveFlags.UNDEFINED:
                continue
            if self._stateFrame.get(model.name) != self.tCount:
                self.archiveSolverState(model, index, self.tCount)
                self._stateFrame[model.name] = self.tCount
            written += 1
        if self.archiveFlag == ArchiveFlags.UNDEFINED:
            logEvent("WARNING: stopped at t=%g for the wall limit, but this run writes no archive: there is "
                     "nothing to continue from" % (t,), level=0)
        else:
            logEvent("Wall limit: checkpoint at t=%g, frame %d of %d models, solver state included (%.3g s "
                     "of it written after the frames); continue it with parun -H --hotStartMode continue on "
                     "the same number of ranks" % (t, self.tCount, written, time.time() - started), level=0)
        for index, model in enumerate(self.modelList):
            self.finalizeViewSolution(model)
            self.closeArchive(model, index)
        self._writeCheckpointMarker(t)
        return False

    def _writeCheckpointMarker(self, t):
        """``<name>.checkpoint`` in the working directory, written by rank 0 once every rank has closed its archive:
        the file a job script tests (the launcher's exit status can be 143 where the ranks exit 75). A barrier
        after the write keeps every rank from exiting, and the launcher from killing rank 0, before the file is there.
        Collective. Not written when the run has no archive: there is nothing to continue from."""
        if self.archiveFlag == ArchiveFlags.UNDEFINED:
            return
        self.comm.barrier()
        if self.comm.isMaster():
            path = WallLimit.marker_path(self.so.name)
            WallLimit.write_marker(path, t, self.tCount, self.comm.size())
            logEvent("Wall limit: wrote %s (t=%g, frame %d); a job script can test for it, whatever the launcher's "
                     "exit status" % (path, t, self.tCount), level=0)
        self.comm.barrier()

    #
    #try to make preStep and postStep just manipulate "current values" and let the step controllers manage the history setting
    ##intermodel transfer before a solution step
    def preStep(self,model):
        for level,levelModel in enumerate(model.levelModelList):
            preCopy = levelModel.coefficients.preStep(model.stepController.t_model,firstStep=self.firstStep)
            if (preCopy is not None and ('copy_uList') in preCopy and preCopy['copy_uList'] == True):
                for u_ci_lhs,u_ci_rhs in zip(list(levelModel.u.values()),list(self.modelList[preCopy['uList_model']].levelModelList[level].u.values())):
                    u_ci_lhs.dof[:] = u_ci_rhs.dof
                levelModel.setFreeDOF(model.uList[level])
            if preCopy is not None and ('clear_uList') in preCopy and preCopy['clear_uList'] == True:
                for u_ci_lhs in list(levelModel.u.values()):
                    u_ci_lhs.dof[:] = 0.0
                levelModel.setFreeDOF(model.uList[level])
            if preCopy is not None and ('reset_uList') in preCopy and preCopy['reset_uList'] == True:
                levelModel.setFreeDOF(model.uList[level])
                levelModel.getResidual(model.uList[level],model.rList[level])

    ##intermodel transfer after a step
    def postStep(self,model):
        for level,levelModel in enumerate(model.levelModelList):
            if getattr(levelModel.coefficients, "zeroMean", False):
                # a pressure fixed only up to a constant: zero integral mean, before any model reads it, in the dofs
                # and in the solver's unknowns the next solve starts from (all of them free: no Dirichlet condition)
                mean = PressureNormalization.zero_mean(levelModel)
                if mean:
                    model.uList[level] -= mean
            postCopy = levelModel.coefficients.postStep(model.stepController.t_model,firstStep=self.firstStep)
            if postCopy is not None and ('copy_uList') in postCopy and postCopy['copy_uList'] == True:
                for u_ci_lhs,u_ci_rhs in zip(list(self.modelList[postCopy['uList_model']].levelModelList[level].u.values()),list(model.levelModelList[level].u.values())):
                    u_ci_lhs.dof[:] = u_ci_rhs.dof
                self.modelList[postCopy['uList_model']].levelModelList[level].setFreeDOF(self.modelList[postCopy['uList_model']].uList[level])

    def setWeakDirichletConditions(self,model):
        if model.weakDirichletConditions is not None:
            for levelModel in model.levelModelList:
                levelModel.dirichletNodeSetList={}
                levelModel.dirichletGlobalNodeSet={}
                levelModel.dirichletValues={}
            for ci in model.weakDirichletConditions:
                for levelModel in model.levelModelList:
                    model.weakDirichletConditions[ci](levelModel)

    def restrictFromFineMesh(self,model):
        for level in range(len(model.levelModelList)-1,0,-1):
            for cj in range(model.levelModelList[-1].coefficients.nc):
                model.meshTransfers.interp_bcListDict[cj][level].matvec(model.levelModelList[level].u[cj].dof,
                                                                                 model.levelModelList[level-1].u[cj].dof)
            model.levelModelList[level-1].setFreeDOF(model.uList[level-1])
            model.levelModelList[level-1].calculateCoefficients()

    ##save model's initial solution values to archive
    def archiveInitialSolution(self,model,index):
        if True if self.fastArchive == False else 'clsvof' in model.name:
            if self.archiveFlag == ArchiveFlags.UNDEFINED:
                return
            logEvent("Writing initial mesh for  model = "+model.name,level=3)
            logEvent("Writing initial conditions for  model = "+model.name,level=3)
            #the archive owns its domain (Archiver.ArchiveDomain) from
            #construction; the writers add their collections to it
            if self.so.useOneArchive:
                model.levelModelList[-1].archiveFiniteElementSolutions(self.ar[index],self.tnList[0],self.tCount,initialPhase=True,
                                                                       writeVectors=True,meshChanged=True,femSpaceWritten=self.femSpaceWritten,
                                                                       writeVelocityPostProcessor=self.opts.writeVPP)
            else:
                model.levelModelList[-1].archiveFiniteElementSolutions(self.ar[index],self.tnList[0],self.tCount,initialPhase=True,
                                                                       writeVectors=True,meshChanged=True,femSpaceWritten={},
                                                                       writeVelocityPostProcessor=self.opts.writeVPP)
            model.levelModelList[-1].archiveAnalyticalSolutions(self.ar[index],self.pList[index].analyticalSolution,
                                                                self.tnList[0],
                                                                self.tCount)
            stateTime = None
            if self._solverStateDue(self.tCount):
                import time
                started = time.time()
                self.archiveSolverState(model,index,self.tCount)
                stateTime = time.time() - started
                self._stateTimes[model.name] = max(self._stateTimes.get(model.name, 0.0), stateTime)
                self._stateFrame[model.name] = self.tCount
            #the line archiveSolution logs for the other frames
            logEvent("Archive: frame %d of model %s at t=%g (initial)%s" % (
                self.tCount, model.name, self.tnList[0],
                "" if stateTime is None else ", solver state in %.3g s" % stateTime), level=1)
            #could just pull the code and flags out from SimTools rathter than asking it to parse them
            #uses values in simFlags['storeQuantities']
            #q dictionary
            if self.archive_q[index] == True:
                scalarKeys = model.simTools.getScalarElementStorageKeys(model,self.tnList[0])
                vectorKeys = model.simTools.getVectorElementStorageKeys(model,self.tnList[0])
                tensorKeys = model.simTools.getTensorElementStorageKeys(model,self.tnList[0])
                model.levelModelList[-1].archiveElementQuadratureValues(self.ar[index],self.tnList[0],self.tCount,
                                                                        scalarKeys=scalarKeys,vectorKeys=vectorKeys,tensorKeys=tensorKeys,
                                                                        initialPhase=True,meshChanged=True)
            if self.archive_ebq_global[index] == True:
                #ebq_global dictionary
                scalarKeys = model.simTools.getScalarElementBoundaryStorageKeys(model,self.tnList[0])
                vectorKeys = model.simTools.getVectorElementBoundaryStorageKeys(model,self.tnList[0])
                tensorKeys = model.simTools.getTensorElementBoundaryStorageKeys(model,self.tnList[0])
                model.levelModelList[-1].archiveElementBoundaryQuadratureValues(self.ar[index],self.tnList[0],self.tCount,
                                                                                scalarKeys=scalarKeys,vectorKeys=vectorKeys,tensorKeys=tensorKeys,
                                                                                initialPhase=True,meshChanged=True)
            if self.archive_ebqe[index] == True:
                #ebqe dictionary
                scalarKeys = model.simTools.getScalarExteriorElementBoundaryStorageKeys(model,self.tnList[0])
                vectorKeys = model.simTools.getVectorExteriorElementBoundaryStorageKeys(model,self.tnList[0])
                tensorKeys = model.simTools.getTensorExteriorElementBoundaryStorageKeys(model,self.tnList[0])
                model.levelModelList[-1].archiveExteriorElementBoundaryQuadratureValues(self.ar[index],self.tnList[0],self.tCount,
                                                                                        scalarKeys=scalarKeys,vectorKeys=vectorKeys,tensorKeys=tensorKeys,
                                                                                        initialPhase=True,meshChanged=True)
            #Fields the model's coefficients declare for themselves. Replaces
            #six hand-rolled try/except-pass blocks; see proteus.ArchiveFields.
            model.levelModelList[-1].archiveDeclaredFields(self.ar[index],
                                                           self.tnList[0],
                                                           self.tCount,
                                                           model_name=model.name)
            #for nonlinear POD
            if self.archive_pod_residuals[index] == True:
                res_space = {}; res_mass = {}
                for ci in range(model.levelModelList[-1].coefficients.nc):
                    res_space[ci] = numpy.zeros(model.levelModelList[-1].u[ci].dof.shape,'d')
                    model.levelModelList[-1].getSpatialResidual(model.levelModelList[-1].u[ci].dof,res_space[ci])
                    res_mass[ci] = numpy.zeros(model.levelModelList[-1].u[ci].dof.shape,'d')
                    model.levelModelList[-1].getMassResidual(model.levelModelList[-1].u[ci].dof,res_mass[ci])
                model.levelModelList[-1].archiveFiniteElementResiduals(self.ar[index],self.tnList[0],self.tCount,res_space,res_name_base='spatial_residual')
                model.levelModelList[-1].archiveFiniteElementResiduals(self.ar[index],self.tnList[0],self.tCount,res_mass,res_name_base='mass_residual')
            if not self.opts.cacheArchive:
                if not self.so.useOneArchive:
                    self.ar[index].sync()
                else:
                    if index == len(self.ar) - 1:
                        self.ar[index].sync()

    #: HDF5 group, in the solution archive, holding the solver's lagged
    #: state (shock capturing) for each archived step: ``<group>/<tCount>/<model>``.
    SOLVER_STATE_GROUP = "solver_state"

    #: the lagged objects of a level model whose state a hot start restores
    SOLVER_STATE_OWNERS = ("shockCapturing", "stabilization", "timeIntegration", "coefficients")

    def _solver_state_group_path(self, model, owner=None):
        path = "%s/%s" % (self.SOLVER_STATE_GROUP, model.name)
        return path if owner is None else "%s/%s" % (path, owner)

    def _solver_state_owners(self, model):
        lm = model.levelModelList[-1]
        for owner in self.SOLVER_STATE_OWNERS:
            obj = getattr(lm, owner, None)
            if obj is not None and hasattr(obj, "state"):
                yield owner, obj
        controller = getattr(model, "stepController", None)
        if controller is not None and hasattr(controller, "state"):
            # the model's step controller: the linear initial-guess predictor's history (C14 round 4)
            yield "stepController", controller
        if model is self.modelList[0]:
            # one system step for all the models: kept with the first
            yield "systemStep", _SystemStep(self.systemStepController)
        yield "coupledFields", _CoupledFields(self, lm)
        yield "unknowns", _SolverUnknowns(model)

    def _solver_state_fingerprint(self, model, index):
        """What the rank-local lag arrays are tied to: the number of ranks and this rank's
        piece of the mesh. The arrays live at the quadrature points of the rank's elements
        (ghosts included), which have no global numbering, so they can only be read back by
        the same partition. The last entry is the rank's connectivity: a mesh whose topology changed
        (an adapted mesh, which can keep its counts and numbering through edge swaps) has quadrature
        points that are not the archived ones, and its state is refused (_stateFingerprintMatches)."""
        import hashlib
        mesh = model.levelModelList[-1].mesh
        def digest(a):
            return int.from_bytes(hashlib.sha256(numpy.ascontiguousarray(a).tobytes()).digest()[:7], "big")
        return numpy.array([self.ar[index].size, mesh.nElements_global, mesh.nNodes_global,
                            digest(mesh.elementNumbering_subdomain2global),
                            digest(mesh.nodeNumbering_subdomain2global),
                            digest(mesh.elementNodesArray)], dtype='int64')

    def _checkHotStartMesh(self, index, model, tCount):
        """Refuse a hot start from step ``tCount`` whose archived mesh is not this run's (collective).

        A static mesh is archived once and every later step names those arrays; a mesh whose topology changed
        during the archived run (an adapted or redistributed mesh) has its arrays written again at the change,
        and a restart, which builds the initial mesh, cannot read the fields or the solver state of a step after
        it. Raises on every rank, naming the counts, rather than letting the read fail on a shape (per-rank
        arrays) or read the wrong rows (global arrays). PUMI runs restart through their own Checkpointer and
        are not checked."""
        if isinstance(self.pList[0].domain, Domain.PUMIDomain) or hasattr(self.pList[0].domain, "AdaptManager"):
            return
        ar = self.ar[index]
        if not ar.writesDatasets:
            return
        why = ar.frame_mesh_mismatch(tCount, model.levelModelList[-1].mesh)
        reasons = [r for r in ar.comm.comm.tompi4py().allgather(why) if r]
        if reasons:
            raise RuntimeError("Hot start of model %s from step %d: %s. The mesh's topology changed during the "
                               "archived run (an adapted or redistributed mesh), so the fields and the solver state "
                               "of this step are not this mesh's; hot start from a step before the change"
                               % (model.name, tCount, reasons[0]))

    _PARTITION_MISMATCH = "it was written by a different partition"

    #: the entries of a solver state fingerprint written before the connectivity was added (2026-11-24)
    _FINGERPRINT_PARTITION = 5

    @classmethod
    def _stateFingerprintMatches(cls, archived, current):
        """Whether an archived solver state fingerprint is this partition's and this mesh's: ``(True, None)``, or
        ``(False, why)``. A fingerprint written before the connectivity was part of it is compared on what it
        holds (the rank count and the partition)."""
        archived = numpy.asarray(archived).reshape(-1)
        n = cls._FINGERPRINT_PARTITION
        if not numpy.array_equal(archived[:n], current[:n]):
            return False, cls._PARTITION_MISMATCH
        if len(archived) > n and not numpy.array_equal(archived, current):
            return False, ("it was written on a mesh with another connectivity (the mesh's topology changed in the "
                           "archived run, as an adapted mesh's does): its quadrature-point arrays are not this mesh's")
        return True, None

    @staticmethod
    def _normalize_archived_policy(policy):
        """An archived step policy with the module paths a state written before C49 R1 carries (proteus.kernels.NCLS.RKEV,
        proteus.kernels.Richards...) read as the current ones (proteus.kernels.NCLS.RKEV, ...). Read side only: the
        policy written now carries the current paths."""
        return {k: _current_module_path(v) if isinstance(v, str) else v for k, v in policy.items()}

    def _hot_start_policy(self, model, index):
        """The step policy a ``continue`` hot start must find unchanged: the
        time integrator and its order, the step controllers, the shock
        capturing and subgrid error classes with their lag flags, and the
        settings that choose the step size (dt is part of the policy: a
        multistep history is only valid for the steps that built it)."""
        lm = model.levelModelList[-1]
        n = self.nList[index]
        def cls(obj):
            return None if obj is None else "%s.%s lag=%s" % (type(obj).__module__, type(obj).__name__,
                                                               getattr(obj, "lagRequested", getattr(obj, "lag", None)))
        def tol(d):
            return None if d is None else {str(k): float(v) for k, v in sorted(d.items())}
        return {"timeIntegration": "%s.%s order=%s" % (type(lm.timeIntegration).__module__,
                                                       type(lm.timeIntegration).__name__,
                                                       getattr(lm.timeIntegration, "targetTimeOrder", getattr(lm.timeIntegration, "timeOrder", None))),
                "stepController": type(model.stepController).__name__,
                "systemStepController": type(self.systemStepController).__name__,
                "shockCapturing": cls(getattr(lm, "shockCapturing", None)),
                "stabilization": cls(getattr(lm, "stabilization", None)),
                "DT": getattr(n, "DT", None),
                "runCFL": getattr(n, "runCFL", None),
                "atol_u": tol(getattr(n, "atol_u", None)),
                "rtol_u": tol(getattr(n, "rtol_u", None)),
                "dt_min": getattr(n, "dt_min", None)}

    def archiveSolverState(self, model, index, tCount):
        """Write the lag state a hot start needs to continue this step exactly.

        Only the part of the numerical state that a restart cannot rebuild
        from the solution: what the model's shock capturing, subgrid error and
        time integrator carry from one step to the next (their ``state()``:
        scalars and arrays).

        It is one section, ``solver_state/<model>``, rewritten at every archived
        step (the datasets are replaced in place, so the file does not grow with
        the number of steps) and stamped with the step it belongs to, written
        last: a hot start from any other step, or from a file whose last write
        was interrupted, finds a stamp that does not match and restarts instead.

        Every rank writes its own copy of each item, keyed ``<owner>/<s|a>.<key>``:
        the scalars are the same on every rank, the arrays are the rank's own (at
        its elements' quadrature points) and are only read back by the same
        partition, which a fingerprint next to them checks. The ranks' items go
        into one set of records (``Archiver.create_rank_records``), three datasets
        whatever the number of ranks and items, and the stamp, ``<model>/step``,
        is one more. Collective, like the rest of the archive: all ranks call it
        in the same order.
        """
        ar = self.ar[index]
        if ar.inline or ar.dataItemFormat != "HDF":
            return
        if self.stateMode == "dofs" and model.name not in self._dofsModeNoted:
            self._dofsModeNoted.add(model.name)
            if not _CoupledFields(self, model.levelModelList[-1]).rebuilt():
                logEvent("Archive: --state-mode dofs leaves nothing out of the solver state of model %s (kernel %s is not "
                         "in _CoupledFields._REBUILT_BY_MODULE: no deck measured it): its state is the full state"
                         % (model.name, type(model.levelModelList[-1].coefficients).__module__), level=0)
        base = self._solver_state_group_path(model)
        items = []
        states, hints = [], {}
        for owner, obj in self._solver_state_owners(model):
            st = obj.state()
            if st is None:
                continue
            states.append((owner, st))
            hints[owner] = getattr(obj, "state_spaces", lambda: {})()
            for key, value in st.items():
                if isinstance(value, numpy.ndarray):
                    items.append(("%s/a.%s" % (owner, key), value))
                else:
                    items.append(("%s/s.%s" % (owner, key), numpy.atleast_1d(numpy.asarray(value))))
        #one order on every rank: a state's keys follow its dicts' insertion order, which can differ between
        #ranks (RANS2P's numericalFlux.ebqe gets ('u', 0)..('u', 3) in an order set by the process's string
        #hash seed), and the keys must match rank for rank below
        items += self._repartitionItems(model, ar, states, hints)
        items = [("fingerprint", self._solver_state_fingerprint(model, index))] + sorted(items, key=lambda i: i[0])
        import json
        items.append(("policy", numpy.frombuffer(
            json.dumps(self._hot_start_policy(model, index), sort_keys=True, default=str).encode(), dtype='uint8')))
        #the stamp goes first, as "no step": a write interrupted from here on leaves a section no hot start reads
        stamp = "%s/%s" % (base, self.SOLVER_STATE_STAMP)
        self._writeSolverStateStamp(ar, stamp, -1)
        if not ar.create_rank_records("%s/%s" % (base, self.SOLVER_STATE_RECORDS), items):
            logEvent("Archive: the ranks have different solver state to write at step %d of model %s; "
                     "none is written and a hot start from this step rebuilds it" % (tCount, model.name), level=0)
            return
        # the box of each rank's nodes, in a records dataset of its own that a hot start on another partition reads
        # whole (one read, where a header is one read per old rank): it skips the old ranks that share no element
        from . import StateRepartition as SR
        ar.create_rank_records("%s/%s" % (base, self.SOLVER_STATE_BOUNDS),
                               [("m1/bounds", SR.bounds(model.levelModelList[-1]))])
        self._writeSolverStateStamp(ar, stamp, tCount)

    def _repartitionItems(self, model, ar, states, hints):
        """The records a hot start on another partition needs next to the state (C14 mode M1,
        ``StateRepartition``): the space of every array, this rank's elements and exterior faces by their input
        numbering, and the dofs in element-local layout. Collective. When the state of this model cannot be moved
        (an array fits no space, the ranks classify differently, a scalar differs between ranks) it is one item
        saying why, and the same-partition read is unaffected."""
        from . import StateRepartition as SR
        import zlib, json
        from mpi4py import MPI
        lm = model.levelModelList[-1]
        comm = ar.comm.comm.tompi4py()
        reason, spaces, layouts = None, None, {}
        header = []
        try:
            spaces, layouts = SR.classify(lm, states, hints.get)
            header = SR.header(lm, spaces)
        except SR.Ineligible as e:
            reason = str(e)
        code = zlib.crc32(json.dumps(sorted(spaces.items())).encode()) if reason is None else -1
        lo, hi = comm.allreduce(code, op=MPI.MIN), comm.allreduce(code, op=MPI.MAX)
        if lo != hi or lo < 0:
            reasons = [r for r in comm.allgather(reason) if r]
            reason = reasons[0] if reasons else "the ranks classify the arrays of the state differently"
        elif not SR.scalars_agree(spaces, states, comm):
            reason = "a scalar of the state differs between ranks (a global value that is not)"
        if reason is not None:
            logEvent("Archive: the solver state of model %s cannot be moved to another partition (%s); a hot "
                     "start on the same partition is not affected" % (model.name, reason), level=0)
            return [SR.refusal_item(reason)]
        return header + sorted(layouts.items())

    #: the datasets of a model's solver state section: the ranks' records and the step they belong to
    SOLVER_STATE_RECORDS = "records"
    SOLVER_STATE_BOUNDS = "bounds"
    SOLVER_STATE_STAMP = "step"

    @staticmethod
    def _writeSolverStateStamp(ar, name, tCount):
        """The step a solver state section belongs to (-1: none), the same on every rank: one dataset in the
        file (one per rank file with per-rank files), written by master (collective)."""
        value = numpy.array([tCount], dtype='int64')
        if ar.driver == "mpio":
            dataset = ar._dataset(name, value.shape, value.dtype)
            if ar.rank == 0:
                dataset[...] = value
        elif ar.hdfFile is not None:
            ar._store(name, value)

    def _readSolverState(self, model, index):
        """This rank's archived solver state of ``model``: ``(step, {key: array})``, keyed as
        ``archiveSolverState`` writes them (``fingerprint``, ``policy``, ``<owner>/<s|a>.<key>``), or
        ``(None, {})`` when the archive holds none for this rank. Reads the layout of the archives written
        before the records too, one dataset per rank and item (``<key>_p<rank>``). Not collective."""
        ar = self.ar[index]
        hdf = ar.hdfFile
        base = self._solver_state_group_path(model)
        records = "%s/%s" % (base, self.SOLVER_STATE_RECORDS)
        if ar.has_rank_records(records):
            stamp = "%s/%s" % (base, self.SOLVER_STATE_STAMP)
            mine = ar.read_rank_records(records)
            if mine is None or stamp not in hdf:
                return None, {}
            step = int(hdf[stamp][...][0])
            return (step, dict(mine)) if step >= 0 else (None, {})
        suffix = "_p%d" % ar.rank
        if "%s/step%s" % (base, suffix) not in hdf:
            return None, {}
        step = int(hdf["%s/step%s" % (base, suffix)][...][0])
        state = {"fingerprint": hdf["%s/fingerprint%s" % (base, suffix)][...]}
        if "%s/policy%s" % (base, suffix) in hdf:
            state["policy"] = hdf["%s/policy%s" % (base, suffix)][...]
        import h5py
        for owner in hdf[base]:
            group = hdf[base][owner]
            if not isinstance(group, h5py.Group):
                continue
            for name in group:
                if name.endswith(suffix):
                    state["%s/%s" % (owner, name[:-len(suffix)])] = group[name][...]
        return step, state

    def saveSystemStepState(self):
        """Keep what each model starts this system step with, for a retry: the dofs of every level model, the
        state() of its lagged objects (SOLVER_STATE_OWNERS, the contract a hot start restores) and the fields other
        models read from it (COUPLED_FIELD_NAMES)."""
        self._systemStepState = []
        # q['dV_last'] (postStep copies dV to it): on a moving mesh the failed attempt's copy is not the step's start
        self._systemStepDVLast = [[lm.q['dV_last'].copy() if isinstance(getattr(lm, 'q', None), dict) and 'dV_last' in lm.q else None
                                   for lm in m.levelModelList] for m in self.modelList]
        for m in self.modelList:
            levels = []
            for level, lm in enumerate(m.levelModelList):
                owners = {}
                for owner in self.SOLVER_STATE_OWNERS:
                    obj = getattr(lm, owner, None)
                    if obj is not None and hasattr(obj, "state"):
                        owners[owner] = copy.deepcopy(obj.state())
                # the solver's unknowns are kept as they are, not rebuilt from the dofs: a model's Newton starts
                # from them, and they need not equal its dofs at the start of a step (RDLS's do not: the dofs
                # are changed after its last solve)
                levels.append(([lm.u[ci].dof.copy() for ci in range(lm.coefficients.nc)], owners,
                               {k: v.copy() for k, v in self._coupledFields(lm)}, m.uList[level].copy()))
            self._systemStepState.append(levels)
        # where each model's last step ended: SO_base.modelStepTaken (Sequential_MinModelStep, the default system
        # controller) moves it to the end of the system step as soon as the model's step is taken
        self._systemStepModelTimes = [getattr(m.stepController, "t_model_last", None) for m in self.modelList]

    #: the quadrature-point and face fields that one model reads from another (RANS2P reads VOF's and NCLS's
    #: ('u', 0) and ('grad(u)', 0), the transport models read the flow model's ('velocity', 0), ...); they are
    #: refreshed only by their own model's next residual, so a retry restores them with the dofs
    COUPLED_FIELD_NAMES = ('u', 'grad(u)', 'H(u)', 'm', 'velocity')

    def _coupledFields(self, lm):
        stores = [(name, getattr(lm, name, None)) for name in ('q', 'ebq', 'ebqe')]
        nf = getattr(lm, 'numericalFlux', None)
        if nf is not None:
            stores.append(('numericalFlux.ebqe', getattr(nf, 'ebqe', None)))
        for name, store in stores:
            if not isinstance(store, dict):
                continue
            for key, v in store.items():
                if (isinstance(key, tuple) and len(key) == 2 and key[0] in self.COUPLED_FIELD_NAMES
                        and isinstance(v, numpy.ndarray)):
                    yield (name, key), v

    def restoreSystemStepState(self):
        """Put every model back to the state saveSystemStepState kept, before a failed system step is retried.

        Without it the retry started from the failed attempt: its dofs were the initial guess (CLSVOF builds its
        normals at t_n from that guess), the dof history was shifted a second time, a model that had finished
        in the failed attempt kept the lags its postStep had moved forward, and the next model read the failed
        attempt's fields at the quadrature points (RANS2P reads VOF's and NCLS's)."""
        for m, dVs in zip(self.modelList, self._systemStepDVLast):
            for lm, dV in zip(m.levelModelList, dVs):
                if dV is not None:
                    lm.q['dV_last'][:] = dV
        for m, levels in zip(self.modelList, self._systemStepState):
            for level, (lm, (dofs, owners, fields, unknowns)) in enumerate(zip(m.levelModelList, levels)):
                for ci in range(lm.coefficients.nc):
                    lm.u[ci].dof[:] = dofs[ci]
                for k, v in self._coupledFields(lm):
                    if k in fields:
                        v[:] = fields[k]
                m.uList[level][:] = unknowns
                for owner, st in owners.items():
                    if st is not None:
                        getattr(lm, owner).set_state(copy.deepcopy(st))
        # a model that had finished in the failed attempt kept its end as the end of its last step, and the retry,
        # stepping to an earlier time, skipped it (and every later step of it lagged one step behind)
        for m, t in zip(self.modelList, getattr(self, "_systemStepModelTimes", ())):
            if t is not None:
                m.stepController.t_model_last = t
        # the step the controller cut to for this retry (choose_dt_system ran before this restore): the time
        # integrators' restored state carries the failed attempt's step (FLCBDF's h with it), and every retry
        # repeated the step that had failed
        for m in self.modelList:
            m.stepController.set_dt_allLevels()
        self.endSystemStep(accepted=False)
        logEvent("restored the models to the start of the system step for the retry", level=3)

    def _checkStepTimes(self, model=None, retry=False):
        """Return True, or raise StepTimeError on every rank when a time the stepping loop is about to use is not
        finite or the system time does not move forward.

        The stepping loop is the one place every system step controller (SplitOperator) and model step controller
        (StepControl) passes through, so the check is here rather than in each controller's choose_dt_system,
        stepExact_system and retry methods. Checked before every system step (the loop's condition), after a
        retry cut the step (``retry``), and before each step of ``model``: the system controller's t_system_last,
        t_system and dt_system, and the model's t_model_last, t_model, dt_model and substeps. The accepted system
        time may not decrease, and a system step that has not reached tn must end later than it starts; otherwise
        the loop repeats the step forever or walks backwards. The times agree across ranks in a sound run, but a
        nan need not reach every rank alike (MPI's MIN of a nan is implementation-defined), so the ranks gather what
        they found: one allgather of a short string per check, a few per system step.
        """
        sc = self.systemStepController
        found = []

        def show(value):
            try:
                return repr(float(value))
            except (TypeError, ValueError):
                try:
                    return "[%s]" % ", ".join(repr(float(v)) for v in value)
                except (TypeError, ValueError):
                    return repr(value)

        def finite(name, value):
            try:
                ok = bool(numpy.all(numpy.isfinite(value)))
            except TypeError:
                ok = False
            if not ok:
                found.append("%s=%s" % (name, show(value)))
            return ok
        system_ok = all([finite("t_system_last", sc.t_system_last), finite("t_system", sc.t_system),
                         finite("dt_system", sc.dt_system)])
        if model is not None:
            mc = model.stepController
            for name in ("t_model_last", "t_model", "dt_model", "substeps"):
                if hasattr(mc, name):
                    finite("%s.%s" % (model.name, name), getattr(mc, name))
        if system_ok:
            if (model is None and not retry and self._acceptedSystemTime is not None and
                    sc.t_system_last < self._acceptedSystemTime):
                found.append("the system time went back from %s to %s" % (show(self._acceptedSystemTime),
                                                                           show(sc.t_system_last)))
            if sc.t_system_last < self.tn and not sc.t_system > sc.t_system_last:
                found.append("the system step does not move forward: t_system=%s, t_system_last=%s, dt_system=%s"
                             % (show(sc.t_system), show(sc.t_system_last), show(sc.dt_system)))
        message = None
        if found:
            where = "system step %d" % (self.nSolveSteps + 1,)
            if self._systemStepRetries:
                where += " (retry %d)" % (self._systemStepRetries,)
            if model is not None:
                where += ", model %s" % (model.name,)
            models = ", ".join("%s t_model_last=%s dt_model=%s" % (m.name,
                                                                 show(getattr(m.stepController, "t_model_last", None)),
                                                                 show(getattr(m.stepController, "dt_model", None)))
                               for m in self.modelList)
            message = "%s: %s [models: %s]" % (where, "; ".join(found), models)
        messages = self.comm.mpi4py_comm.allgather(message)
        if any(messages):
            text = "; ".join(m if len(messages) == 1 else "rank %d: %s" % (r, m)
                             for r, m in enumerate(messages) if m)
            text = "Stopping: a time step went non-finite or backwards, %s" % (text,)
            logEvent(text, level=0)
            raise StepTimeError(text)
        if model is None and not retry:
            self._acceptedSystemTime = sc.t_system_last
        return True

    def endSystemStep(self, accepted):
        """Tell every model's coefficients whether the attempt is taken: the history rows their postStep queued
        (TC_base.deferWrite) are written for an accepted step and dropped for one that is retried."""
        for m in self.modelList:
            for lm in m.levelModelList:
                hook = getattr(lm.coefficients, "systemStepAccepted" if accepted else "systemStepDiscarded", None)
                if hook is not None:
                    hook()

    def _warnSolverStateRefused(self):
        """One warning, on the first rank, when a continue hot start could not restore some model's solver state
        and so goes on as a restart (restoreSolverStates restores all models or none, so every model is rebuilt): the run then differs from the uninterrupted one, which the per-model log
        lines alone made easy to miss (a hot start through the global mesh path re-partitions with the graph
        partitioner, and an unpinned partitioner need not reproduce the archived partition)."""
        if not self._solverStateRefused:
            return
        reasons = sorted(set(why for _, why in self._solverStateRefused))
        message = ("hot start (continue): the solver state of %s was refused (%s), so no model's state is restored "
                   "(the state of the models is one state of the system) and the run continues as a restart "
                   "and will differ from the uninterrupted run; restart on the archived partition (same ranks; "
                   "the per-rank mesh views, or -mat_partitioning_type current) to continue exactly, or use "
                   "--hotStartMode restart to ask for a restart"
                   % (", ".join(name for name, _ in self._solverStateRefused), "; ".join(reasons)))
        logEvent("WARNING: " + message, level=0)
        if self.comm.isMaster():
            import warnings
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    def _restoreHdivVelocity(self, model, index, tCount):
        """Hot start: the post-processed velocity of ``model``'s algorithms that has an H(div) representation
        (``velocityPostProcessor.vpp_algorithms``, RT0/BDM1) is the archived field of frame ``tCount``, a
        ``FiniteElementFunction`` on the H(div) space of this run's mesh with the archived dofs
        (``Archiver.readHdivField(space=...)``, bit for bit), so that ``velocityFunction(ci)`` answers it at the
        restart instant, before the first post-processing recomputes it from the solution (which is what a frame without
        the H(div) dofs, a run without ``--writeVelocityPostProcessor`` or a field of another partition leaves it to).
        The field is put into the algorithm's cache by ``setVelocityFunction`` when it has one; a PostProcessingTools
        without it is given the field through the attributes ``velocityFunction`` reads (the request to its owner)."""
        from . import FemTools
        ar = self.ar[index]
        hdf = getattr(ar, "hdfFile", None)
        if hdf is None or not getattr(ar, "writesDatasets", False):
            return
        for lm in model.levelModelList[-1:]:
            for alg in getattr(getattr(lm, "velocityPostProcessor", None), "vpp_algorithms", []):
                family = getattr(alg, "hdivFamily", None)
                if family is None or not getattr(alg, "archiveHdivDOFs", False) or \
                        lm.mesh.nNodes_element != lm.nSpace_global + 1:
                    continue
                rank = None if ar.global_sync else ar.rank
                for ci in alg.vtComponents:
                    name = "velocity_vpp_%s_hdiv_%s" % (ci, family)
                    dataset = ("%s_t%d" % (name, tCount)) if rank is None else ("%s_p%d_t%d" % (name, rank, tCount))
                    found = int(dataset in hdf)
                    if not self.comm.globalMin(found):
                        logEvent("Hot start: frame %d has no H(div) velocity %s on every rank (written with "
                                 "--writeVelocityPostProcessor?): the velocity is recomputed from the solution"
                                 % (tCount, name), level=1)
                        continue
                    if not hasattr(alg, "_hdivSpace") or getattr(alg, "_hdivSpaceMesh", None) != alg._meshDigest(lm.mesh):
                        alg._hdivSpace = FemTools.Hdiv_AffineOnSimplex(lm.mesh, lm.nSpace_global, family)
                        alg._hdivSpaceMesh = alg._meshDigest(lm.mesh)
                    try:
                        f = Archiver.readHdivField(hdf, name, tCount, family, rank=rank, space=alg._hdivSpace)
                        failure = None
                    except ValueError as e:
                        failure = str(e)
                    if self.comm.globalMax(int(failure is not None)):
                        logEvent("Hot start: the H(div) velocity %s of frame %d is not read (%s): it is recomputed "
                                 "from the solution" % (name, tCount, failure or "another rank refused it"), level=0)
                        continue
                    f.name = "velocity_%d" % ci
                    if hasattr(alg, "setVelocityFunction"):
                        alg.setVelocityFunction(ci, f)
                    else:
                        if not hasattr(alg, "_hdivVelocity"):
                            alg._hdivVelocity = {}
                        alg._hdivVelocity[ci] = f

    def restoreArchivedDofs(self, model, index):
        """Continue hot start: put back the dofs read from the archive, the ones the archived step ended with.

        Between the read and the first step the hot start evaluates every model's residual once (to compute
        the coefficients) and runs the spin-up, and either may change a model's dofs, which the uninterrupted
        run never did at that instant: RDLS's residual freezes its interface dofs to the level set's current
        dofs (the mass-corrected ones, where the uninterrupted run still holds RDLS's own last solution, from
        which its next preStep builds the normal reconstruction), and the spin-up solves its models again at
        the restart time (rising_bubble_rans3p's pressureInitial, solved at t=0 only in the uninterrupted run).
        The solver's unknowns (uList) are the unknowns owner's, put back in _applySolverState."""
        for lm, dofs in zip(model.levelModelList, self._archivedDofs.get(index, [])):
            for cj, dof in enumerate(dofs):
                lm.u[cj].dof[:] = dof

    def restoreSolverStates(self, tCount):
        """Hot start: put back what archiveSolverState wrote at ``tCount`` for every model, all or none.

        The state of the models is one state of the system: the next system step is archived with the first
        model, the dofs and unknowns and the lags of each model belong to the same step. A system with some
        models restored and others rebuilt from the restart state is neither the uninterrupted run nor a
        restart, so if any model's state is refused (another step, rank count or partition, on any rank) none
        is applied, the run goes on as a restart with one warning naming the refused models and saying that
        all were rebuilt. Returns whether the state was restored.
        """
        self._solverStateRefused = []
        self._solverStateRead = {}
        self._solverStateMoved = set()
        usable = [self._solverStateUsable(m, index, tCount) for index, m in enumerate(self.modelList)]
        if not all(usable) and self._dofsFromState:
            raise RuntimeError("Hot start of %s: the archived frame of the dofs cannot be read for this finite element "
                               "space (it has no readFunctionXdmf), so the dofs come from the archived solver state, "
                               "and the state of this step is not usable%s. Hot start (continue) from a step whose "
                               "state was written by this partition (or another one the state can be moved to)."
                               % (", ".join(sorted(self._dofsFromState)),
                                  "" if self.hotStartMode == "continue" else " in mode restart, which does not read it"))
        if not all(usable):
            self._solverStateRead = {}
            if self.hotStartMode == "continue":
                self._warnSolverStateRefused()
            return False
        for index, m in enumerate(self.modelList):
            self._applySolverState(m, index)
            if (m.name in self._solverStateMoved or m.name in self._dofsFromState) and index in self._archivedDofs:
                # moved to another partition: the frame was read through this partition's node numbering, which is
                # not the writing run's; the dofs the state carried (put back just now) are the archived ones
                lm = m.levelModelList[-1]
                self._archivedDofs[index][len(m.levelModelList) - 1] = [lm.u[cj].dof.copy()
                                                                       for cj in range(lm.coefficients.nc)]
        for index, m in enumerate(self.modelList):
            self.restoreArchivedDofs(m, index)
        return True

    def _solverStateUsable(self, model, index, tCount):
        """Whether the archive holds the solver state of ``tCount`` for ``model`` that this partition can read
        (collective). A refusal is recorded with its reason in ``_solverStateRefused``; a step policy that
        differs from the archived run's raises."""
        ar = self.ar[index]
        hdf = ar.hdfFile
        if ar.inline or ar.dataItemFormat != "HDF" or hdf is None:
            return False
        if self.hotStartMode == "restart":
            logEvent("Hot start (restart): the history of model %s is rebuilt from the restart state" % model.name,
                     level=0)
            return False
        from mpi4py import MPI
        comm = ar.comm.comm.tompi4py()
        import time
        readStarted = time.time()
        found, state = self._readSolverState(model, index)
        #a measured stand-in for the cost of writing this state, for the wall limit's checkpoint estimate
        self._stateReadTimes[model.name] = time.time() - readStarted
        #a changed step policy cannot continue the archived numerical state: stop, naming what differs
        differs = []
        if "policy" in state:
            import json
            then = self._normalize_archived_policy(json.loads(bytes(state["policy"]).decode()))
            now = json.loads(json.dumps(self._hot_start_policy(model, index), default=str))
            differs = ["%s: archived %s, now %s" % (k, then.get(k), now.get(k))
                       for k in sorted(set(then) | set(now)) if then.get(k) != now.get(k)]
        everyone = [d for d in comm.allgather(differs) if d]
        if everyone:
            raise RuntimeError("Hot start (continue) of model %s: the step policy differs from the archived "
                               "run's (%s); use hotStartMode='restart' (--hot-start-mode restart) to continue "
                               "the solution with a new policy and rebuild the history from it"
                               % (model.name, "; ".join(everyone[0])))
        mine, ranks, mismatch = 0, 1, None
        if found is not None:
            archived = state["fingerprint"]
            fingerprint = self._solver_state_fingerprint(model, index)
            matches, mismatch = self._stateFingerprintMatches(archived, fingerprint)
            mine = int(found == tCount and matches)
            ranks = int(archived[0] == fingerprint[0])
        #collective on every rank, whatever this rank found
        ranks = comm.allreduce(int(found is not None and ranks), op=MPI.MIN)
        if not comm.allreduce(mine, op=MPI.MIN):
            # the first reason any rank found (the partition, or the connectivity of an adapted mesh); collective,
            # so taken before the branches, which need not agree from rank to rank
            reasons = [r for r in comm.allgather(mismatch) if r]
            m1_why = None
            #another partition of the same mesh: the state is moved through the input numbering (C14 mode M1)
            if all(r == self._PARTITION_MISMATCH for r in reasons):
                moved, why = self._repartitionedState(model, index, tCount, comm)
                if moved is not None:
                    logEvent("Hot start (continue, M1): the solver state of model %s was written by %d rank(s) and "
                             "is moved to this partition of %d through the input mesh numbering"
                             % (model.name, ar.rank_records_count("%s/%s" % (self._solver_state_group_path(model),
                                                                              self.SOLVER_STATE_RECORDS)), ar.size),
                             level=0)
                    self._solverStateRead[model.name] = moved
                    self._solverStateMoved.add(model.name)
                    return True
                m1_why = why
            if m1_why:
                why = m1_why
            elif found is not None and found != tCount:
                why = ("frame %d carries the solution only: the archive holds the solver state of step %d only "
                       "(it is written at the final step, at a checkpoint and every --state-every N frames)"
                       % (tCount, found))
            elif not ranks:
                why = ("none was archived (a frame carries the solution only: the solver state is written at the "
                       "final step, at a checkpoint and every --state-every N frames), or it was written by a "
                       "different number of ranks or partition")
            else:
                why = reasons[0] if reasons else "it was written by a different partition"
            logEvent("Hot start: no solver state to restore at step %d for model %s (%s); "
                     "restarting its history from the restart state" % (tCount, model.name, why), level=0)
            self._solverStateRefused.append((model.name, why))
            return False
        self._solverStateRead[model.name] = state
        return True

    def _repartitionedState(self, model, index, tCount, comm):
        """The archived solver state of ``model`` moved to this partition, ``(state, None)``, or ``(None, why)`` when
        the archive cannot be moved (collective; every rank returns the same verdict).

        The state was written by another number of ranks or another partition of the same mesh. Each array carries
        its space (``StateRepartition``), the records carry every old rank's elements and exterior faces by their
        input numbering, and this rank takes from the old ranks the rows of its own elements and faces (owners'
        rows first), the scalars from old rank 0. The state keeps the keys ``_readSolverState`` returns."""
        from . import StateRepartition as SR
        import json
        ar = self.ar[index]
        hdf = ar.hdfFile
        base = self._solver_state_group_path(model)
        records = "%s/%s" % (base, self.SOLVER_STATE_RECORDS)
        stamp = "%s/%s" % (base, self.SOLVER_STATE_STAMP)
        why, spaces = None, None
        if hdf is None or not ar.has_rank_records(records) or stamp not in hdf:
            why = "none was archived"
        elif int(hdf[stamp][...][0]) != tCount:
            why = ("frame %d carries the solution only: the archive holds the solver state of step %d only (it is "
                   "written at the final step, at a checkpoint and every --state-every N frames)"
                   % (tCount, int(hdf[stamp][...][0])))
        else:
            first = dict(ar.read_rank_records(records, rank=0, keys=["m1/spaces"]) or [])
            if "m1/spaces" not in first:
                why = "it was written before the state could be moved to another partition"
            else:
                spaces = json.loads(bytes(first["m1/spaces"]).decode())
                if "refused" in spaces:
                    why = ("the archived state of this model cannot be moved to another partition: %s"
                           % spaces["refused"])
        lm = model.levelModelList[-1]
        moved, failure, timing, n_old = {}, None, None, 0
        if why is None:
            def read(r, keys):
                return dict(ar.read_rank_records(records, rank=r, keys=keys) or [])
            try:
                import time
                t0 = time.time()
                stats = {}
                elements = SR.input_elements(lm)
                t1 = time.time()
                n_old = ar.rank_records_count(records)
                boxes = ar.read_all_rank_records("%s/%s" % (base, self.SOLVER_STATE_BOUNDS), "m1/bounds")
                if boxes is not None and len(boxes) != n_old:
                    boxes = None
                moved = SR.redistribute(lm, n_old, read, spaces, model.uList[-1], elements, stats, boxes)
                total = time.time() - t0
                timing = [t1 - t0, stats["t_headers"], stats["t_arrays"], total, stats["headers"], stats["overlapping"]]
                scalars = read(0, [k for k, v in spaces.items() if v == "S"])
                for item, value in scalars.items():
                    moved[item] = value
            except SR.Ineligible as e:
                failure = str(e)
            except (KeyError, ValueError) as e:
                failure = "the archived records do not fit this model (%s: %s)" % (type(e).__name__, e)
        failures = [f for f in comm.allgather(failure) if f]
        if why is None and failures:
            why = failures[0]
        if why is None:
            #what the move cost, over the ranks (every rank got here): the slowest rank sets the hot start's time
            from mpi4py import MPI
            mine = numpy.array(timing, dtype='d')
            worst, whole = numpy.zeros_like(mine), numpy.zeros_like(mine)
            comm.Allreduce(mine, worst, op=MPI.MAX)
            comm.Allreduce(mine, whole, op=MPI.SUM)
            n = float(comm.Get_size())
            logEvent("Hot start: model %s state moved to this partition (%d ranks; slowest rank / mean): element keys "
                     "%.2f / %.2f s, headers of %d of %d old ranks %.2f / %.2f s, arrays of %d overlapping old ranks "
                     "%.2f / %.2f s, total %.2f / %.2f s"
                     % (model.name, comm.Get_size(), worst[0], whole[0] / n, worst[4], n_old, worst[1], whole[1] / n,
                        worst[5], worst[2], whole[2] / n, worst[3], whole[3] / n), level=0)
        if why is not None:
            return None, why
        state = {}
        for key, value in moved.items():
            state[key] = value
        return state, None

    def _applySolverState(self, model, index):
        """Put back the owners' archived state of ``model`` (checked usable by ``_solverStateUsable``)."""
        state = self._solverStateRead.pop(model.name, None)
        if state is None:
            state = self._readSolverState(model, index)[1]
        for owner, obj in self._solver_state_owners(model):
            if obj.state() is None or not hasattr(obj, "set_state"):
                continue
            prefix = owner + "/"
            st = {}
            for name, value in state.items():
                if not name.startswith(prefix):
                    continue
                kind, key = name[len(prefix):].split(".", 1)
                st[key] = value if kind == "a" else value.reshape(-1)[0].item()
            if not st and owner == "coupledFields":
                logEvent("Hot start: the coupled fields of model %s were not archived (--state-mode dofs): "
                         "rebuilt from the restored solution" % model.name, level=0)
                continue
            if not st:
                logEvent("Hot start: no lag state archived for %s of model %s; "
                         "restarting its history from the restart state" % (owner, model.name), level=0)
                continue
            obj.set_state(st)

    @staticmethod
    def _makeWallClock(opts):
        """The run's WallClock for ``--wall-limit``, or None. ``opts.wallStart`` is when parun started (so the
        limit counts the setup too), else now. A limit whose end the run cannot find (``scheduler`` outside a
        batch job) is said so on the log and does not stop the run."""
        import time
        limit = getattr(opts, 'wallLimit', None)
        if limit is None:
            return None
        start = getattr(opts, 'wallStart', None) or time.time()
        deadline, source = WallLimit.resolve_deadline(limit, start)
        if deadline is None:
            logEvent("WARNING: --wall-limit %s: no scheduler end time found (not in a SLURM or PBS job?); "
                     "the run has no wall limit" % (limit,), level=0)
            return None
        wallClock = WallLimit.WallClock(deadline, source)
        logEvent("Wall limit: stop at a step boundary with a checkpoint, by %s (%.0f s from now)"
                 % (source, wallClock.left()), level=0)
        return wallClock

    def _stateToFrameRatio(self, model):
        """How much longer ``model``'s solver state takes to write than its frame, estimated from sizes: the bytes
        of its state() items over the bytes of its dofs (at least 1). Used until a state write has been timed."""
        ratio = self._stateRatio.get(model.name)
        if ratio is None:
            state = 0
            for owner, obj in self._solver_state_owners(model):
                st = obj.state()
                if st is not None:
                    state += sum(numpy.asarray(v).nbytes for v in st.values())
            dofs = sum(lm.u[ci].dof.nbytes for lm in model.levelModelList[-1:] for ci in range(lm.coefficients.nc))
            ratio = self._stateRatio[model.name] = max(1.0, state / max(dofs, 1))
        return ratio

    #a collective write of the state is taken to cost up to this many times its read
    _STATE_WRITE_PER_READ = 2.0

    def _checkpointCost(self):
        """Seconds one checkpoint takes to write, from this run's own writes: for every model, its frame (the
        longest so far) and its solver state. A state write that has been timed counts as the longest one so far;
        before that (the default writes it at the end only) it is the time a hot start took to read that state
        (twice it), and in the first leg of a chain it is estimated from the sizes, as the *median* frame
        time of the model (the lower one of two: the first write of a file is the slow one) times
        ``_stateToFrameRatio``. The median, not the longest frame: one slow frame (a
        1.57 s stall among 0.1 s writes on Carpenter) made the estimate 18-77x the measured ~5 s, and on a
        24 h run at full width that would have reserved an hour."""
        total = 0.0
        for model in self.modelList:
            frame = self._frameTimes.get(model.name)
            if frame is None:
                continue
            state = self._stateTimes.get(model.name)
            if state is None and self._stateReadTimes.get(model.name):
                state = self._stateReadTimes[model.name] * self._STATE_WRITE_PER_READ
            if state is None:
                samples = sorted(self._frameSamples.get(model.name) or [frame])
                state = samples[(len(samples) - 1) // 2] * self._stateToFrameRatio(model)
            total += frame + state
        return total

    def _wallLimitReached(self):
        """At a system step boundary: whether the run must stop now to leave room for a checkpoint
        (``WallClock.due``: another step, at the longest one so far, and the checkpoint would pass the limit).
        Rank 0 decides and every rank gets its answer, so all stop at the same step. Collective; False at once,
        with no communication, in a run without a wall limit."""
        wallClock = self.wallClock
        if wallClock is None:
            return False
        wallClock.stepBoundary()
        wallClock.checkpointCost = self._checkpointCost()
        due = int(wallClock.due()) if self.comm.isMaster() else 0
        if not self.comm.globalMax(due):
            return False
        logEvent("Wall limit: %.0f s left of %s, and the next step (%.3g s at most) and a checkpoint (%.3g s) "
                 "need %.3g s: stopping at t=%g" % (wallClock.left(), wallClock.source, wallClock.longestStep,
                                                    wallClock.checkpointCost, wallClock.margin(),
                                                    self.systemStepController.t_system_last), level=0)
        return True

    def _atFinalStep(self, t):
        """Whether a frame written at time ``t`` is the run's last: the last interval's end, reached by steps
        that were all accepted."""
        final = self.tnList[-1]
        return (not getattr(self, "_systemStepFailed", False) and getattr(self, "tn", None) == final and
                t >= final - 1.0e-10 * max(1.0, abs(final)))

    def _solverStateDue(self, tCount, final=False, checkpoint=False):
        """Whether frame ``tCount`` carries the solver state: the final one, a checkpoint, and with
        ``--state-every N`` every N-th after the initial one (N, 2N, ...). The state is some 20 times the solution
        in size, and a hot start needs it only from the frame the run stopped at; at frame 0 it holds nothing a
        hot start from t0 needs (that is a fresh run), and it cost ~140 GB at t = 0 for 45DEG_R1 at 1,008 ranks."""
        return bool(final or checkpoint or (self.stateEvery > 0 and tCount > 0 and tCount % self.stateEvery == 0))

    ##save model's solution values to archive
    def archiveSolution(self,model,index,t=None,checkpoint=False,deferState=False):
        """Write the frame of ``model`` at ``t``: the solution, and the solver state when this frame is due it
        (``_solverStateDue``: the final step, a ``checkpoint``, every ``--state-every`` frames). A hot start from
        a frame that carries no state restarts from its solution. Collective.

        ``deferState``: a frame written in the middle of a system step (``EVERY_MODEL_STEP``) does not write the
        state it is due: the state of the system is the one the step leaves, after the step controller has taken
        the step into its history and chosen the next one, and ``_archiveDeferredStates`` writes it then, for the
        last such frame (the earlier ones of an iterated split operator carry the solution only)."""
        import time
        started = time.time()
        if t is None:
            t = self.systemStepController.t_system
        due = self._solverStateDue(self.tCount, final=self._atFinalStep(t),
                                   checkpoint=checkpoint or self.wallLimitStop)
        if deferState:
            (self._stateDeferred.add if due else self._stateDeferred.discard)(model.name)
            due = False
        stateTime = self._archiveSolution(model, index, t, due)
        frameTime = time.time() - started - (stateTime or 0.0)
        self._frameTimes[model.name] = max(self._frameTimes.get(model.name, 0.0), frameTime)
        samples = self._frameSamples.setdefault(model.name, [])
        samples.append(frameTime)
        del samples[:-101]
        if stateTime is not None:
            self._stateTimes[model.name] = max(self._stateTimes.get(model.name, 0.0), stateTime)
            self._stateFrame[model.name] = self.tCount
        if self.wallClock is not None:
            self.wallClock.archiving(time.time() - started)
        logEvent("Archive: frame %d of model %s at t=%g written in %.3g s%s" % (
            self.tCount, model.name, t, frameTime,
            "" if stateTime is None else ", solver state in %.3g s" % stateTime), level=1)

    def _archiveDeferredStates(self):
        """The solver state of the frames ``archiveSolution(deferState=True)`` held back, written at the end of the
        system step into the frame just written (it is stamped with ``tCount``, the frame it belongs to). Collective."""
        import time
        for index, model in enumerate(self.modelList):
            if model.name not in self._stateDeferred or self.archiveFlag == ArchiveFlags.UNDEFINED:
                continue
            started = time.time()
            self.archiveSolverState(model, index, self.tCount)
            stateTime = time.time() - started
            self._stateTimes[model.name] = max(self._stateTimes.get(model.name, 0.0), stateTime)
            self._stateFrame[model.name] = self.tCount
            if self.wallClock is not None:
                self.wallClock.archiving(stateTime)
            logEvent("Archive: solver state of frame %d of model %s written in %.3g s (at the end of the system "
                     "step)" % (self.tCount, model.name, stateTime), level=1)
        self._stateDeferred.clear()

    def _archiveSolution(self,model,index,t,withState):
        """archiveSolution's writes; returns the seconds the solver state took, None when it was not written.

        ``meshChanged=False``: the writers write a mesh array only when what it is made from changed since the
        archive last wrote it (``Archiver.mesh_step``, ``MeshTools.Mesh.archiveEpoch``), so a static mesh is
        in the file once and a moving mesh's nodes are written every frame. Passing True here, as this did
        until 2026-11-24, rewrote the whole mesh every frame (>55% of a bathyduck frame's bytes on Mike)."""
        stateTime = None
        if True if self.fastArchive == False else 'clsvof' in model.name:
            if self.archiveFlag == ArchiveFlags.UNDEFINED:
                return None
            logEvent("Writing mesh header for  model = "+model.name+" at time t="+str(t),level=3)
            logEvent("Writing solution for  model = "+model.name,level=3)
            if self.so.useOneArchive:
                if index==0:
                    self.femSpaceWritten={}
                model.levelModelList[-1].archiveFiniteElementSolutions(self.ar[index],t,self.tCount,
                                                                       initialPhase=False,
                                                                       writeVectors=True,meshChanged=False,femSpaceWritten=self.femSpaceWritten,
                                                                       writeVelocityPostProcessor=self.opts.writeVPP)
            else:
                model.levelModelList[-1].archiveFiniteElementSolutions(self.ar[index],t,self.tCount,
                                                                       initialPhase=False,
                                                                       writeVectors=True,meshChanged=False,femSpaceWritten={},
                                                                       writeVelocityPostProcessor=self.opts.writeVPP)
            model.levelModelList[-1].archiveAnalyticalSolutions(self.ar[index],self.pList[index].analyticalSolution,
                                                                t,
                                                                self.tCount)
            if withState:
                import time
                started = time.time()
                self.archiveSolverState(model,index,self.tCount)
                stateTime = time.time() - started
            #uses values in simFlags['storeQuantities']
            #q dictionary
            if self.archive_q[index] == True and self.fastArchive==False:
                scalarKeys = model.simTools.getScalarElementStorageKeys(model,t)
                vectorKeys = model.simTools.getVectorElementStorageKeys(model,t)
                tensorKeys = model.simTools.getTensorElementStorageKeys(model,t)
                model.levelModelList[-1].archiveElementQuadratureValues(self.ar[index],t,self.tCount,
                                                                        scalarKeys=scalarKeys,vectorKeys=vectorKeys,tensorKeys=tensorKeys,
                                                                        initialPhase=False,meshChanged=False)
            #ebq_global dictionary
            if self.archive_ebq_global[index] == True and self.fastArchive==False:
                scalarKeys = model.simTools.getScalarElementBoundaryStorageKeys(model,t)
                vectorKeys = model.simTools.getVectorElementBoundaryStorageKeys(model,t)
                tensorKeys = model.simTools.getTensorElementBoundaryStorageKeys(model,t)
                model.levelModelList[-1].archiveElementBoundaryQuadratureValues(self.ar[index],t,self.tCount,
                                                                                scalarKeys=scalarKeys,vectorKeys=vectorKeys,tensorKeys=tensorKeys,
                                                                                initialPhase=False,meshChanged=False)
            if self.archive_ebqe[index] == True and self.fastArchive==False:
                #ebqe dictionary
                scalarKeys = model.simTools.getScalarExteriorElementBoundaryStorageKeys(model,t)
                vectorKeys = model.simTools.getVectorExteriorElementBoundaryStorageKeys(model,t)
                tensorKeys = model.simTools.getTensorExteriorElementBoundaryStorageKeys(model,t)
                model.levelModelList[-1].archiveExteriorElementBoundaryQuadratureValues(self.ar[index],t,self.tCount,
                                                                                        scalarKeys=scalarKeys,vectorKeys=vectorKeys,tensorKeys=tensorKeys,
                                                                                        initialPhase=False,meshChanged=False)
            #Fields the model's coefficients declare for themselves. Replaces
            #six hand-rolled try/except-pass blocks; see proteus.ArchiveFields.
            if self.fastArchive==False:
                model.levelModelList[-1].archiveDeclaredFields(self.ar[index],
                                                               t,
                                                               self.tCount,
                                                               model_name=model.name)

            #for nonlinear POD
            if self.archive_pod_residuals[index] == True and self.fastArchive==False:
                res_space = {}; res_mass = {}
                for ci in range(model.levelModelList[-1].coefficients.nc):
                    res_space[ci] = numpy.zeros(model.levelModelList[-1].u[ci].dof.shape,'d')
                    model.levelModelList[-1].getSpatialResidual(model.levelModelList[-1].u[ci].dof,res_space[ci])
                    res_mass[ci] = numpy.zeros(model.levelModelList[-1].u[ci].dof.shape,'d')
                    model.levelModelList[-1].getMassResidual(model.levelModelList[-1].u[ci].dof,res_mass[ci])

                model.levelModelList[-1].archiveFiniteElementResiduals(self.ar[index],t,self.tCount,res_space,res_name_base='spatial_residual')
                model.levelModelList[-1].archiveFiniteElementResiduals(self.ar[index],t,self.tCount,res_mass,res_name_base='mass_residual')
            if not self.opts.cacheArchive:
                if not self.so.useOneArchive:
                    self.ar[index].sync()
                else:
                    if index == len(self.ar) - 1:
                        self.ar[index].sync()
        return stateTime

    ## clean up archive
    def closeArchive(self,model,index):
        if self.archiveFlag is None:
            return
        if self.so.useOneArchive:
            if index==0:
                logEvent("Closing solution archive for "+self.so.name)
                self.ar[index].close()
        else:
            logEvent("Closing solution archive for "+model.name)
            self.ar[index].close()

    def initializeViewSolution(self,model):
        """
        """
        model.viewer.preprocess(model,model.stepController.t_model_last)
        model.simTools.preprocess(model,model.stepController.t_model_last)

    ## run time visualization for modela
    def viewSolution(self,model,initialCondition=False):
        """

        """
        #mwf looking at last solns
        if (model.viewer.viewerType != 'matlab' or model.stepController.t_model_last <= self.tnList[0] or
            model.stepController.t_model_last >= self.tnList[-1]):
            model.viewer.processTimeLevel(model,model.stepController.t_model_last)
            model.simTools.processTimeLevel(model,model.stepController.t_model_last)


    ## clean up runtime visualization
    def finalizeViewSolution(self,model):
        model.viewer.postprocess(model,model.stepController.t_model_last)
        model.simTools.postprocess(model,model.stepController.t_model_last)
