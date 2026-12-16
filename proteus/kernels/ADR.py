"""
An optimized Advection-Diffusion-Reaction module
"""
import numpy as np
from proteus import cmeshTools
import os
import warnings
from math import fabs
import proteus
from proteus import  cfemIntegrals, Quadrature
from proteus.NonlinearSolvers import NonlinearEquation
from proteus.FemTools import (DOFBoundaryConditions,
                              FluxBoundaryConditions,
                              FiniteElementFunction,
                              C0_AffineLinearOnSimplexWithNodalBasis,
                              C0_AffineQuadraticOnSimplexWithNodalBasis)
from proteus.Comm import globalMax, globalSum
from proteus.Profiling import  memory
from proteus.Profiling import  logEvent as log
from proteus.Transport import OneLevelTransport
from proteus.TransportCoefficients import evaluateAtPoints
from proteus.TransportCoefficients import TC_base
from proteus.SubgridError import SGE_base
from proteus.ShockCapturing import  ShockCapturing_base
from proteus.kernels.cADR import *
from proteus import cArgumentsDict
import proteus.NumericalFlux
import proteus.Transport

class SubgridError(SGE_base):
    """
    SubgridError approximation for ADR equations

    .. inheritance-diagram:: SubgridError
       :parts: 2
    """

    def __init__(self,coefficients,nd):
        SGE_base.__init__(self,coefficients,nd,lag=False)
    def initializeElementQuadrature(self,mesh,t,cq):
        pass
    def updateSubgridErrorHistory(self,initializationPhase=False):
        pass
    def calculateSubgridError(self,q):
        pass

class ShockCapturing(ShockCapturing_base):
    """
    Residual-based shock capturing for ADR equations

    .. inheritance-diagram:: ShockCapturing
       :parts: 2
    """
    def __init__(self,coefficients,nd,shockCapturingFactor=0.25,lag=True,nStepsToDelay=None):
        ShockCapturing_base.__init__(self,coefficients,nd,shockCapturingFactor,lag)
        self.nStepsToDelay = nStepsToDelay
        self.nSteps=0
        if self.lag:
            log("ADR.ShockCapturing: lagging requested but must lag the first step; switching lagging off and delaying")
            self.nStepsToDelay=1
            self.lag=False
    def initializeElementQuadrature(self,mesh,t,cq):
        self.mesh=mesh
        self.numDiff=[]
        self.numDiff_last=[]
        for ci in range(self.nc):
            self.numDiff.append(cq[('numDiff',ci,ci)])
            self.numDiff_last.append(cq[('numDiff',ci,ci)])
    def updateShockCapturingHistory(self):
        self.nSteps += 1
        if self.lag:
            for ci in range(self.nc):
                self.numDiff_last[ci][:] = self.numDiff[ci]
        if self.lag == False and self.nStepsToDelay is not None and self.nSteps > self.nStepsToDelay:
            log("ADR.ShockCapturing: switched to lagged shock capturing")
            self.lag = True
            self.numDiff_last=[]
            for ci in range(self.nc):
                self.numDiff_last.append(self.numDiff[ci].copy())
        #log("VOF: max numDiff %e" % (globalMax(self.numDiff_last[0].max()),))

class NumericalFlux_IIPG(proteus.NumericalFlux.Advection_DiagonalUpwind_Diffusion_IIPG_exterior):
    def __init__(self,vt,getPointwiseBoundaryConditions,
                 getAdvectiveFluxBoundaryConditions,
                 getDiffusiveFluxBoundaryConditions):
        proteus.NumericalFlux.Advection_DiagonalUpwind_Diffusion_IIPG_exterior.__init__(self,vt,getPointwiseBoundaryConditions,
                                                                                        getAdvectiveFluxBoundaryConditions,
                                                                                        getDiffusiveFluxBoundaryConditions)

class NumericalFlux_SIPG(proteus.NumericalFlux.Advection_DiagonalUpwind_Diffusion_SIPG_exterior):
    def __init__(self,vt,getPointwiseBoundaryConditions,
                 getAdvectiveFluxBoundaryConditions,
                 getDiffusiveFluxBoundaryConditions):
        proteus.NumericalFlux.Advection_DiagonalUpwind_Diffusion_SIPG_exterior.__init__(self,vt,getPointwiseBoundaryConditions,
                                                                                        getAdvectiveFluxBoundaryConditions,
                                                                                        getDiffusiveFluxBoundaryConditions)

class NumericalFlux_NIPG(proteus.NumericalFlux.Advection_DiagonalUpwind_Diffusion_NIPG_exterior):
    def __init__(self,vt,getPointwiseBoundaryConditions,
                 getAdvectiveFluxBoundaryConditions,
                 getDiffusiveFluxBoundaryConditions):
        proteus.NumericalFlux.Advection_DiagonalUpwind_Diffusion_NIPG_exterior.__init__(self,vt,getPointwiseBoundaryConditions,
                                                                                        getAdvectiveFluxBoundaryConditions,
                                                                                        getDiffusiveFluxBoundaryConditions)

NumericalFlux = NumericalFlux_SIPG

class Coefficients(TC_base):
    r"""
    Coefficients of linear ADR equations

    Solves :math:`\nabla\cdot(\mathbf{v}u - a\nabla u) = f` with a diffusion tensor
    :math:`a(\mathbf{x})`, a source :math:`f(\mathbf{x})` and an optional velocity
    :math:`\mathbf{v}`. Two unfitted interfaces, described by signed distance functions on a
    background mesh that does not follow them, can be switched on separately or together:

    * ``embeddedBoundary``: a fluid--solid interface :math:`\Gamma_s` (CutFEM). The region
      ``embeddedBoundary_sdf < 0`` is solid and removed; cells entirely inside it are inactive.
      On :math:`\Gamma_s` a Dirichlet value is imposed weakly by Nitsche's method, or a Robin
      condition is applied. A ghost penalty on the interior edges of the active mesh that belong
      to a :math:`\Gamma_s`-cut cell keeps small cut cells stable.
    * ``immersedBoundary``: a fluid--fluid interface :math:`\Gamma_f` (immersed FEM). The
      diffusion coefficient is ``mua`` where ``immersedBoundary_sdf < 0`` and ``mub`` where it
      is positive. Cut cells use the two-branch IFEM basis, for :math:`P_1` and :math:`P_2`;
      prescribed solution and flux jumps are supported.

    With both switched on, a cell cut by both interfaces is a triply-cut cell; it is integrated
    with composite equivalent polynomials. The method and its verification are described in
    D. Nathawani and C. E. Kees, *Hybrid CutFEM-IFEM model for embedded and immersed interfaces
    with triply-cut cells for the 2D Poisson problem*. The drivers ``test/ci/ladr_3p_2d_p.py``
    (option ``paper=True`` selects the settings used there) and ``test/ci/ladr_fitted_2d_p.py``
    reproduce its tables.

    Callables that depend on position are called with keyword arguments ``x`` (a 3-vector) and
    ``t``; the two signed distance functions return ``(value, unit normal)``.

    .. inheritance-diagram:: Coefficients
       :parts: 2

    Parameters
    ----------
    aOfX : dict
        ``{ci: callable(x)}``: diffusion tensor (``nd`` x ``nd``) of each component. With
        ``immersedBoundary`` on, it must equal ``mua`` where ``immersedBoundary_sdf < 0`` and
        ``mub`` where it is positive, as in ``test/ci/ladr_3p_2d_p.py``.
    fOfX : dict
        ``{ci: callable(x)}``: source of each component.
    velocity : callable, optional
        Advection velocity :math:`\mathbf{v}(\mathbf{x})`; ``None`` for no advection.
    nc : int
        Number of components.
    nd : int
        Space dimension.
    mua : float
        Diffusion coefficient :math:`\mu_a` where ``immersedBoundary_sdf < 0``. Used by the IFEM
        basis and the terms on :math:`\Gamma_f`.
    mub : float
        Diffusion coefficient :math:`\mu_b` where ``immersedBoundary_sdf > 0``.
    jf : float
        Flux jump built into the IFEM basis. Keep 0: a prescribed flux jump is given by
        ``immersedBoundary_fluxJump`` and enters as a load plus a lift.
    embeddedBoundary : bool
        Switch on the CutFEM treatment of :math:`\Gamma_s`. Requires ``embeddedBoundary_sdf`` and
        ``embeddedBoundary_u``.
    embeddedBoundary_penalty : float
        Nitsche parameter :math:`\gamma_N`; the penalty term is scaled by :math:`\mu/h`. The paper
        uses :math:`10p^2`.
    embeddedBoundary_curved : bool
        Use the P2 level set as it is (a quadric on each tetrahedron) for the cut of the embedded solid, not the
        plane through the vertex values (C44 phase 1b). The Heaviside, the Dirac and the three normal-weighted
        Diracs of the cut come from the exact moments of the quadric (cutquadric.h), the elements are
        classified by the exact range of the quadric (so a cap through a face, an edge cut twice and a closed
        component are integrated, and counted in the log), and the Nitsche flux terms use the normal-weighted
        Dirac. Default off: the planar cut, as before. 3D P2 with ``embeddedBoundary`` alone.
    embeddedBoundary_ghost_penalty : float
        Ghost-penalty parameter :math:`\gamma_g`. The paper uses 0.15. In parallel, the ghost
        penalty and the SCIFEM edge terms need two layers of mesh overlap.
    embeddedBoundary_sdf : callable
        Signed distance to :math:`\Gamma_s`: positive in the fluid, negative in the solid.
    embeddedBoundary_u : callable
        Dirichlet value on :math:`\Gamma_s`.
    embeddedBoundary_u_inner : callable, optional
        Dirichlet value for the ``mua`` phase, given as a smooth function over a whole cell.
        On a triply-cut cell, one pointwise value would switch branch across :math:`\Gamma_f`;
        a smooth function per phase keeps the Nitsche terms exact. Default:
        ``embeddedBoundary_u``.
    embeddedBoundary_u_outer : callable, optional
        The same for the ``mub`` phase.
    embeddedBoundary_robin : bool
        Impose :math:`\mu\,\partial u/\partial n = -h\,(u - u_\infty)` on :math:`\Gamma_s`
        instead of the Dirichlet condition, with :math:`\mathbf{n}` pointing from the fluid into
        the solid.
    embeddedBoundary_robin_h : float
        Robin coefficient :math:`h`, the default for both phases.
    embeddedBoundary_robin_h_inner : float, optional
        Robin coefficient on the ``mua`` side. Default: ``embeddedBoundary_robin_h``.
    embeddedBoundary_robin_h_outer : float, optional
        Robin coefficient on the ``mub`` side. Default: ``embeddedBoundary_robin_h``.
    embeddedBoundary_robin_uInfinity_inner : callable
        Robin far-field value :math:`u_\infty` on the ``mua`` side.
    embeddedBoundary_robin_uInfinity_outer : callable
        Robin far-field value :math:`u_\infty` on the ``mub`` side.
    immersedBoundary : bool
        Switch on the IFEM treatment of :math:`\Gamma_f`. Requires ``immersedBoundary_sdf`` and
        ``immersedBoundary_u``.
    immersedBoundary_penalty : float
        Not used by the IFEM scheme.
    immersedSCIFEM_switch : float
        1.0 adds the symmetric consistency terms of SCIFEM (Ji, Chen and Li, 2014) on the edges
        cut by :math:`\Gamma_f`; 0.0 leaves them out. The paper uses 1.0.
    immersedSCIFEM_penalty : float
        Interior-penalty parameter :math:`\gamma_I` on the edges cut by :math:`\Gamma_f`,
        applied to each phase. The paper uses 0 for :math:`p=1` and 100 for :math:`p=2`.
    PG : bool
        Petrov-Galerkin: test with the standard basis functions instead of the IFEM ones on
        cells cut by :math:`\Gamma_f`. An alternative to the SCIFEM edge terms; the trial space
        is unchanged.
    immersedBoundary_sdf : callable
        Signed distance to :math:`\Gamma_f`: negative on the ``mua`` side, positive on the
        ``mub`` side. Its gradient is the interface normal :math:`\mathbf{n}`.
    immersedBoundary_u : callable
        Required when ``immersedBoundary`` is on, but not used by the IFEM scheme.
    immersedBoundary_fluxJump : callable, optional
        Scalar part :math:`J_f` of the prescribed flux jump
        :math:`[\mu\,\partial u/\partial n] = J_f + \mathbf{g}\cdot\mathbf{n}`, where
        :math:`[w] = w_b - w_a`. Default: no flux jump.
    immersedBoundary_fluxJumpVector : callable, optional
        Vector part :math:`\mathbf{g}` of the prescribed flux jump. Default: none.
    immersedBoundary_solutionJump : callable, optional
        Prescribed solution jump :math:`[u] = u_b - u_a`, sampled at the degrees of freedom and
        carried by a lift. Default: no jump.
    immersedBoundary_fluxJumpLift : bool
        Represent the flux jump by a lift added once to the trial function, in addition to the
        load term. Where the solution jump varies on a cell, the lift carries only the part of
        the flux jump that the solution-jump lift does not. False keeps only the load term.
    triplyCut_edgeFluidSide : bool
        On a triply-cut cell, integrate the consistency correction over the fluid part of each
        edge cut by :math:`\Gamma_f`. The paper uses ``True``. The environment variable
        ``ADR_TC_EDGE_FLUID`` also sets it, with a deprecation warning.
    triplyCut_edgeBoundaryOnly : bool
        Keep that correction only on edges on the outer boundary; SCIFEM handles the interior
        edges. The paper uses ``True``. The environment variable ``ADR_TC_EDGE_BOUNDARY_ONLY``
        also sets it, with a deprecation warning.
    analyticalSolution : dict, optional
        ``{0: AnalyticalSolution}``. When given, the :math:`L^2` and :math:`L^\infty` errors over
        the fluid are logged after each step, taking the exact solution of each phase from
        ``uOfX_inner`` and ``uOfX_outer`` if the object has them. If it also provides the exact
        gradient (``duOfX_inner`` and ``duOfX_outer``, or ``duOfX``), the broken :math:`H^1`
        seminorm and the :math:`H^1` error are logged too.
    l2proj, timeVaryingCoefficients, forceStrongDirichlet, useMetrics, sge_diffusion, sc_uref, sc_beta
        Options of the standard ADR model, unrelated to the interfaces.
    test : float
        Not used.
    """
    from proteus.ctransportCoefficients import L2projectEvaluate
    # staticmethod: Cython 3 functions bind self like Python functions (C47)
    L2projectEvaluate = staticmethod(L2projectEvaluate)
    def __init__(self,aOfX,fOfX,velocity=None,nc=1,nd=2,l2proj=None,
                 timeVaryingCoefficients=False,
                 forceStrongDirichlet=False,
                 useMetrics=0.0,
                 sge_diffusion=1.0,
                 sc_uref=1.0,
                 sc_beta=1.0,
                 mua=1.0,
                 mub=1.0,
                 jf=0.0,
                 embeddedBoundary=False,
                 embeddedBoundary_penalty=100.0,
                 embeddedBoundary_ghost_penalty=0.1,
                 embeddedBoundary_curved=False,
                 embeddedBoundary_sdf=None,
                 embeddedBoundary_u=None,
                 embeddedBoundary_u_inner=None,
                 embeddedBoundary_u_outer=None,
                 embeddedBoundary_robin=False,
                 embeddedBoundary_robin_h=1.0,
                 embeddedBoundary_robin_h_inner=None,
                 embeddedBoundary_robin_h_outer=None,
                 embeddedBoundary_robin_uInfinity_inner=None,
                 embeddedBoundary_robin_uInfinity_outer=None,
                 immersedBoundary=False,
                 immersedBoundary_penalty=100.0,
                 immersedSCIFEM_switch=0.0,
                 immersedSCIFEM_penalty=0.0,
                 PG=False,
                 immersedBoundary_sdf=None,
                 immersedBoundary_u=None,
                 immersedBoundary_fluxJump=None,
                 immersedBoundary_fluxJumpVector=None,
                 immersedBoundary_solutionJump=None,
                 immersedBoundary_fluxJumpLift=True,
                 triplyCut_edgeFluidSide=False,
                 triplyCut_edgeBoundaryOnly=False,
                 analyticalSolution=None,
                 test=1.0):
        self.test = test
        self.analyticalSolution = analyticalSolution
        self.embeddedBoundary=embeddedBoundary
        self.embeddedBoundary_penalty=embeddedBoundary_penalty
        self.embeddedBoundary_ghost_penalty=embeddedBoundary_ghost_penalty
        self.embeddedBoundary_curved=embeddedBoundary_curved
        self.embeddedBoundary_sdf=embeddedBoundary_sdf
        self.embeddedBoundary_u=embeddedBoundary_u
        # Per-phase weak-Dirichlet targets on the solid surface. On a triply-cut element the
        # solid boundary has a water piece and an air piece, and the equivalent-polynomial
        # quadrature is only exact against polynomials over the WHOLE element. A single
        # pointwise u_s switches branch across Gamma_f, so it is not a polynomial and the
        # moment fit does not apply. Each side instead gets its own branch, analytically
        # continued over the whole element, which makes (u_side - u_s_side) identically zero
        # for the exact solution and the Nitsche terms exact.
        self.embeddedBoundary_u_inner=embeddedBoundary_u_inner
        self.embeddedBoundary_u_outer=embeddedBoundary_u_outer
        # Robin (convective) alternative to the Nitsche-Dirichlet boundary above: instead of
        # weakly enforcing u = embeddedBoundary_u, impose the natural law
        #   mu * du/dn = -h * (u - u_infinity)      on Gamma_s,
        # where n is the fluid's own outward normal (into the solid). This is already a
        # natural boundary condition -- nothing is being constrained -- so unlike Dirichlet it
        # needs no consistency/symmetry/penalty construction, only a single reaction-like term
        # (see updateEmbeddedBoundaryRobinTerms in ADR.h).
        #
        # u_infinity gets its own fields (embeddedBoundary_robin_uInfinity*), separate from the
        # Dirichlet data embeddedBoundary_u/_u_inner/_u_outer.
        #
        # h itself is taken as a phase constant (the physically standard treatment of a
        # convective coefficient), not a spatially varying field: embeddedBoundary_robin_h_inner
        # is used on the mua (water) side and _h_outer on the mub (air) side, selected the same
        # way mua/mub themselves are (D_s_a/D_s_b on a triply-cut element, icase_f's sign
        # elsewhere); both default to the single embeddedBoundary_robin_h if not given.
        # embeddedBoundary_robin_uInfinity_inner/_outer are selected the same way, but (unlike
        # h) have no single-field fallback -- see the note just above __init__'s assignment.
        self.embeddedBoundary_robin=embeddedBoundary_robin
        self.embeddedBoundary_robin_h=embeddedBoundary_robin_h
        self.embeddedBoundary_robin_h_inner = (embeddedBoundary_robin_h_inner
            if embeddedBoundary_robin_h_inner is not None else embeddedBoundary_robin_h)
        self.embeddedBoundary_robin_h_outer = (embeddedBoundary_robin_h_outer
            if embeddedBoundary_robin_h_outer is not None else embeddedBoundary_robin_h)
        # No single "generic" uInfinity: a Robin target is only ever consumed per-phase -- via
        # D_s_a/D_s_b on a triply-cut element, via icase_f's sign otherwise -- exactly like
        # h_inner/h_outer above, so there is nothing for a combined field to do.
        self.embeddedBoundary_robin_uInfinity_inner = embeddedBoundary_robin_uInfinity_inner
        self.embeddedBoundary_robin_uInfinity_outer = embeddedBoundary_robin_uInfinity_outer
        if self.embeddedBoundary:
            assert(self.embeddedBoundary_sdf is not None)
            assert(self.embeddedBoundary_u is not None)
        self.immersedBoundary=immersedBoundary
        self.immersedBoundary_penalty=immersedBoundary_penalty
        self.immersedSCIFEM_switch=immersedSCIFEM_switch
        self.immersedSCIFEM_penalty=immersedSCIFEM_penalty
        self.PG=PG
        self.immersedBoundary_sdf=immersedBoundary_sdf
        self.immersedBoundary_u=immersedBoundary_u
        # Prescribed interface jump data, supplied by the physics file instead of
        # being hardcoded per test number in ADR.h:
        #   flux jump      [beta du/dn] = immersedBoundary_fluxJump(x,t)
        #                                 + immersedBoundary_fluxJumpVector(x,t) . n
        #   solution jump  [u]          = immersedBoundary_solutionJump(x,t)
        # All default to zero, i.e. a continuous interface with continuous flux.
        self.immersedBoundary_fluxJump=immersedBoundary_fluxJump
        # Triply-cut cells (both embeddedBoundary and immersedBoundary on; Gamma_s meets Gamma_f inside
        # the cell). Two choices, formerly the environment variables ADR_TC_EDGE_FLUID and
        # ADR_TC_EDGE_BOUNDARY_ONLY; the hybrid CutFEM-IFEM manuscript uses (True, True) together
        # with immersedSCIFEM_switch=1.
        #   triplyCut_edgeFluidSide: take the one-sided Gamma_f edge correction from the fluid side
        #     (flips its sign in residual and Jacobian).
        #   triplyCut_edgeBoundaryOnly: keep that correction only on exterior edges; SCIFEM's two-sided
        #     consistency term handles the interior ones.
        # The old environment variables still work and override these arguments, with a warning.
        self.triplyCut_edgeFluidSide = bool(triplyCut_edgeFluidSide)
        self.triplyCut_edgeBoundaryOnly = bool(triplyCut_edgeBoundaryOnly)
        for _env, _attr, _val in (("ADR_TC_EDGE_FLUID", "triplyCut_edgeFluidSide", True),
                                  ("ADR_TC_EDGE_BOUNDARY_ONLY", "triplyCut_edgeBoundaryOnly", True)):
            if _env in os.environ:
                warnings.warn("ADR: environment variable {0} is deprecated; pass {1}={2} to "
                              "ADR.Coefficients instead".format(_env, _attr, _val), DeprecationWarning)
                setattr(self, _attr, _val)
        self.immersedBoundary_fluxJumpVector=immersedBoundary_fluxJumpVector
        self.immersedBoundary_solutionJump=immersedBoundary_solutionJump
        # Flux-jump lift: the IFE basis is built for a homogeneous flux jump, and a prescribed
        # [beta du/dn] = J_f is represented by adding J_f*psi once to the trial function (psi: the
        # basis constructor's solution with zero nodal values and unit flux jump), like the
        # solution-jump lift. The load term -int J_f v stays. False reproduces the load-only scheme.
        self.immersedBoundary_fluxJumpLift=immersedBoundary_fluxJumpLift
        if self.immersedBoundary:
            assert(self.immersedBoundary_sdf is not None)
            assert(self.immersedBoundary_u is not None)
        self.useMetrics = useMetrics
        self.sge_diffusion = float(sge_diffusion)
        self.forceStrongDirichlet=forceStrongDirichlet
        self.aOfX = aOfX
        self.fOfX = fOfX
        self.velocity=velocity
        self.mua = mua
        self.mub = mub
        self.jf = jf
        self.nd = nd
        self.l2proj = l2proj
        self.timeVaryingCoefficients=timeVaryingCoefficients
        self.sc_uref=sc_uref
        self.sc_beta=sc_beta
        mass = {}
        advection = {}
        diffusion = {}
        potential = {}
        reaction  = {}
        hamiltonian = {}
        for i in range(nc):
            diffusion[i] = {i : {i:'constant'}}
            reaction[i]  = {i : 'constant'}
            advection[i] = {i : 'linear'} #now include for gravity type terms
            potential[i] = {i : 'u'}
        #end i
        sdInfo = {(0,0):(np.arange(start=0,stop=self.nd**2+1,step=self.nd,dtype='i'),
                         np.array([range(self.nd) for row in range(self.nd)],dtype='i'))}
        TC_base.__init__(self,
                         nc,
                         mass,
                         advection,
                         diffusion,
                         potential,
                         reaction,
                         hamiltonian,
                         variableNames=['u'],
                         sparseDiffusionTensors=sdInfo,
                         useSparseDiffusion=True,
                         movingDomain=False)
    def initializeSDF(self,femSpace):
        nodeArray = femSpace.mesh.nodeArray if (femSpace.order==1) else femSpace.dofMap.lagrangeNodesArray
        self.embeddedBoundary_sdf_nodes = 100*np.ones((nodeArray.shape[0],),'d')
        if self.embeddedBoundary:
            for nN in range(nodeArray.shape[0]):
                self.embeddedBoundary_sdf_nodes[nN], dummy_normal = self.embeddedBoundary_sdf(t=0.0,x=nodeArray[nN])
        # Nudge nodal values off the exact-zero band. equivalent_polynomials classifies any
        # |phi| <= 1e-8 as "node sits on the interface", which sends the element down a
        # degenerate branch where the Dirac is hard-set to zero -- silently dropping the solid
        # Nitsche condition on the one element that most needs it (edge == +1: the fluid element
        # whose edge IS the solid boundary). Pushing such nodes just inside the solid turns the
        # element into an ordinary, if thin, cut cell that the normal machinery handles. The
        # geometric change is ~1e-7, far below discretization error, and it is done once per node
        # so neighbouring elements always agree on where the interface is.
        _EPS_LS = 1.0e-8
        _degenerate = np.abs(self.embeddedBoundary_sdf_nodes) <= _EPS_LS
        if _degenerate.any():
            self.embeddedBoundary_sdf_nodes[_degenerate] = -10.0*_EPS_LS
        self.immersedBoundary_sdf_nodes = -100*np.ones((nodeArray.shape[0],),'d')
        if self.immersedBoundary:
            for nN in range(nodeArray.shape[0]):
                self.immersedBoundary_sdf_nodes[nN], dummy_normal = self.immersedBoundary_sdf(t=0.0,x=nodeArray[nN])
        # [u] at the DOF locations: the kernel builds JA/JB from per-node values, so the
        # jump must be sampled where the DOFs live, not at quadrature points.
        self.immersedBoundary_solutionJump_nodes = np.zeros((nodeArray.shape[0],),'d')
        if self.immersedBoundary and self.immersedBoundary_solutionJump is not None:
            for nN in range(nodeArray.shape[0]):
                self.immersedBoundary_solutionJump_nodes[nN] = self.immersedBoundary_solutionJump(t=0.0,x=nodeArray[nN])
        # Prescribed flux jump of each Gamma_f-cut cell, for the flux-jump lift: J_f at the midpoint
        # of the cell's Gamma_f segment (zero of the linear interpolant of the vertex values), the
        # vector part dotted with the segment normal (from phi<0 to phi>0). Exact for a constant J_f.
        nElements_f = femSpace.mesh.elementNodesArray.shape[0]
        self.immersedBoundary_fluxJump_element = np.zeros((nElements_f,),'d')
        if (self.immersedBoundary and self.immersedBoundary_fluxJumpLift and
                (self.immersedBoundary_fluxJump is not None or self.immersedBoundary_fluxJumpVector is not None)):
            l2g_f = femSpace.dofMap.l2g
            nd = femSpace.nSpace_global
            nv = nd + 1
            for eN in range(nElements_f):
                g = l2g_f[eN,:nv]
                phi = self.immersedBoundary_sdf_nodes[g]
                if not ((phi < 0.0).any() and (phi > 0.0).any()):
                    continue
                X = nodeArray[g]
                if nd == 2:
                    cuts = [X[i] + phi[i]/(phi[i] - phi[j])*(X[j] - X[i])
                            for i, j in ((0, 1), (1, 2), (2, 0)) if phi[i]*phi[j] < 0.0]
                    if len(cuts) != 2:
                        continue
                    xm = 0.5*(cuts[0] + cuts[1])
                else:
                    # Gamma_f in a tetrahedron is a triangle (1-3 split) or a quadrilateral (2-2); xm is the
                    # area centroid of the polygon of cut points (vertices on Gamma_f count as cut points).
                    # J_f is exact for a constant jump and for the mean value over the cut to first order.
                    neg = [i for i in range(4) if phi[i] < 0.0]
                    pos = [i for i in range(4) if phi[i] > 0.0]
                    def _cut(i, j):
                        return X[i] + phi[i]/(phi[i] - phi[j])*(X[j] - X[i])
                    if len(neg) == 2 and len(pos) == 2:
                        poly = [_cut(neg[0], pos[0]), _cut(neg[0], pos[1]), _cut(neg[1], pos[1]), _cut(neg[1], pos[0])]
                    else:
                        poly = [_cut(i, j) for i in neg for j in pos]
                        poly += [X[i] for i in range(4) if phi[i] == 0.0]
                    if len(poly) < 3:
                        continue
                    xm = np.zeros(3); area = 0.0
                    for t in range(1, len(poly) - 1):
                        ar = 0.5*np.linalg.norm(np.cross(poly[t] - poly[0], poly[t + 1] - poly[0]))
                        xm += ar*(poly[0] + poly[t] + poly[t + 1])/3.0
                        area += ar
                    if area <= 0.0:
                        continue
                    xm /= area
                J = 0.0
                if self.immersedBoundary_fluxJump is not None:
                    J += self.immersedBoundary_fluxJump(t=0.0,x=xm)
                if self.immersedBoundary_fluxJumpVector is not None:
                    A = (X[1:nv, :nd] - X[0, :nd])
                    grad = np.linalg.solve(A, phi[1:nv] - phi[0])
                    n = np.zeros(3); n[:nd] = grad/np.linalg.norm(grad)
                    J += np.dot(self.immersedBoundary_fluxJumpVector(t=0.0,x=xm), n)
                self.immersedBoundary_fluxJump_element[eN] = J
    def _diffusionDivergence(self, aOfX, x, out):
        """out[..., J] = sum_I d(a_IJ)/dx_I by central differences of aOfX: the diffusion term of the
        strong residual of the subgrid error, -div(a grad u) = -(a_IJ u_IJ + out_J u_J)."""
        rowptr, colind = self.sdInfo[(0,0)]
        colind = np.ravel(colind)
        a_plus = np.zeros(x.shape[:-1] + (rowptr[-1],), 'd')
        a_minus = np.zeros_like(a_plus)
        out[...] = 0.0
        for I in range(self.nd):
            h = 1.0e-6*max(1.0, float(np.max(np.abs(x[..., I]))))
            xp = x.copy(); xp[..., I] += h
            xm = x.copy(); xm[..., I] -= h
            evaluateAtPoints(aOfX, xp, a_plus)
            evaluateAtPoints(aOfX, xm, a_minus)
            for m in range(rowptr[I], rowptr[I+1]):
                out[..., colind[m]] += (a_plus[..., m] - a_minus[..., m])/(2.0*h)
    def initializeElementQuadrature(self,t,cq):
        nd = self.nd
        for ci in range(self.nc):
            if ('df',ci,ci) in cq:
                if self.velocity is not None:
                    cq[('df',ci,ci)][...,:] = self.velocity
                else:
                    cq[('df',ci,ci)].flat[:] = 0.0
            evaluateAtPoints(self.fOfX[ci], cq['x'], cq[('r',ci)], -1.0)
            evaluateAtPoints(self.aOfX[ci], cq['x'], cq[('a',ci,ci)])
            self._diffusionDivergence(self.aOfX[ci], cq['x'], cq['a_div'])
        cq['embeddedBoundary_sdf'] = 100*np.ones_like(cq[('u',0)])
        cq['embeddedBoundary_normal'] = np.ones_like(cq['x'])
        cq['embeddedBoundary_u'] = np.ones_like(cq[('u',0)])
        cq['embeddedBoundary_u_inner'] = np.ones_like(cq[('u',0)])
        cq['embeddedBoundary_u_outer'] = np.ones_like(cq[('u',0)])
        cq['embeddedBoundary_robin_uInfinity_inner'] = np.ones_like(cq[('u',0)])
        cq['embeddedBoundary_robin_uInfinity_outer'] = np.ones_like(cq[('u',0)])
        if self.embeddedBoundary:
            for eN in range(cq['embeddedBoundary_sdf'].shape[0]):
                for k in range(cq['embeddedBoundary_sdf'].shape[1]):
                    cq['embeddedBoundary_sdf'][eN,k],cq['embeddedBoundary_normal'][eN,k] = self.embeddedBoundary_sdf(t=0.0,x=cq['x'][eN,k])
                    cq['embeddedBoundary_u'][eN,k] = self.embeddedBoundary_u(t=0.0,x=cq['x'][eN,k])
                    if self.embeddedBoundary_u_inner is not None:
                        cq['embeddedBoundary_u_inner'][eN,k] = self.embeddedBoundary_u_inner(t=0.0,x=cq['x'][eN,k])
                    else:
                        cq['embeddedBoundary_u_inner'][eN,k] = cq['embeddedBoundary_u'][eN,k]
                    if self.embeddedBoundary_u_outer is not None:
                        cq['embeddedBoundary_u_outer'][eN,k] = self.embeddedBoundary_u_outer(t=0.0,x=cq['x'][eN,k])
                    else:
                        cq['embeddedBoundary_u_outer'][eN,k] = cq['embeddedBoundary_u'][eN,k]
                    if self.embeddedBoundary_robin:
                        if self.embeddedBoundary_robin_uInfinity_inner is not None:
                            cq['embeddedBoundary_robin_uInfinity_inner'][eN,k] = \
                                self.embeddedBoundary_robin_uInfinity_inner(t=0.0,x=cq['x'][eN,k])
                        if self.embeddedBoundary_robin_uInfinity_outer is not None:
                            cq['embeddedBoundary_robin_uInfinity_outer'][eN,k] = \
                                self.embeddedBoundary_robin_uInfinity_outer(t=0.0,x=cq['x'][eN,k])
        cq['immersedBoundary_sdf'] = -100*np.ones_like(cq[('u',0)])
        cq['immersedBoundary_normal'] = -np.ones_like(cq['x'])
        cq['immersedBoundary_u'] = np.ones_like(cq[('u',0)])
        if self.immersedBoundary:
            for eN in range(cq['immersedBoundary_sdf'].shape[0]):
                for k in range(cq['immersedBoundary_sdf'].shape[1]):
                    cq['immersedBoundary_sdf'][eN,k],cq['immersedBoundary_normal'][eN,k] = self.immersedBoundary_sdf(t=0.0,x=cq['x'][eN,k])
                    cq['immersedBoundary_u'][eN,k] = self.immersedBoundary_u(t=0.0,x=cq['x'][eN,k])
        # Exact solution at quadrature points, reused from the analyticalSolution
        # supplied by the physics (p) file instead of being redefined in C++.
        # Cut elements need both the "inner"/"outer" branch values at the same
        # physical point, so uOfX_inner/uOfX_outer (raw branch formulas) are
        # queried directly when the analytical solution class provides them.
        cq['immersedBoundary_fluxJump'] = np.zeros_like(cq[('u',0)])
        cq['immersedBoundary_fluxJumpVector'] = np.zeros_like(cq['x'])
        if self.immersedBoundary:
            for eN in range(cq['x'].shape[0]):
                for k in range(cq['x'].shape[1]):
                    xk = cq['x'][eN,k]
                    if self.immersedBoundary_fluxJump is not None:
                        cq['immersedBoundary_fluxJump'][eN,k] = self.immersedBoundary_fluxJump(t=0.0,x=xk)
                    if self.immersedBoundary_fluxJumpVector is not None:
                        cq['immersedBoundary_fluxJumpVector'][eN,k] = self.immersedBoundary_fluxJumpVector(t=0.0,x=xk)
        cq[('u_exact_inner',0)] = np.zeros_like(cq[('u',0)])
        cq[('u_exact_outer',0)] = np.zeros_like(cq[('u',0)])
        if self.analyticalSolution is not None and self.analyticalSolution.get(0) is not None:
            ans0 = self.analyticalSolution[0]
            has_split = hasattr(ans0,'uOfX_inner') and hasattr(ans0,'uOfX_outer')
            for eN in range(cq['x'].shape[0]):
                for k in range(cq['x'].shape[1]):
                    xk = cq['x'][eN,k]
                    if has_split:
                        cq[('u_exact_inner',0)][eN,k] = ans0.uOfX_inner(xk)
                        cq[('u_exact_outer',0)][eN,k] = ans0.uOfX_outer(xk)
                    else:
                        cq[('u_exact_inner',0)][eN,k] = ans0.uOfX(xk)
                        cq[('u_exact_outer',0)][eN,k] = cq[('u_exact_inner',0)][eN,k]
        # Exact gradient of each phase, for the H1 error, when the analytical solution provides it
        # (duOfX_inner/duOfX_outer, or a single duOfX); otherwise the H1 error is not reported.
        nq_shape = cq[('u',0)].shape
        cq[('grad_u_exact_inner',0)] = np.zeros(nq_shape + (self.nd,),'d')
        cq[('grad_u_exact_outer',0)] = np.zeros(nq_shape + (self.nd,),'d')
        self.hasExactGradient = False
        if self.analyticalSolution is not None and self.analyticalSolution.get(0) is not None:
            ans0 = self.analyticalSolution[0]
            if hasattr(ans0,'duOfX_inner') and hasattr(ans0,'duOfX_outer'):
                du_in, du_out = ans0.duOfX_inner, ans0.duOfX_outer
            elif hasattr(ans0,'duOfX'):
                du_in = du_out = ans0.duOfX
            else:
                du_in = du_out = None
            if du_in is not None:
                self.hasExactGradient = True
                for eN in range(cq['x'].shape[0]):
                    for k in range(cq['x'].shape[1]):
                        xk = cq['x'][eN,k]
                        cq[('grad_u_exact_inner',0)][eN,k,:] = np.asarray(du_in(xk))[:self.nd]
                        cq[('grad_u_exact_outer',0)][eN,k,:] = np.asarray(du_out(xk))[:self.nd]

    def initializeElementBoundaryQuadrature(self,t,cebq,cebq_global):
        nd = self.nd
        for c in [cebq,cebq_global]:
            for ci in range(self.nc):
                if ('df',ci,ci) in c:
                    if self.velocity is not None:
                        c[('df',ci,ci)][...,:] = self.velocity
                    else:
                        c[('df',ci,ci)].flat[:] = 0.0
                if ('r',ci) in c and ('a',ci,ci)in c:
                    evaluateAtPoints(self.fOfX[ci], c['x'], c[('r',ci)], -1.0)
                    evaluateAtPoints(self.aOfX[ci], c['x'], c[('a',ci,ci)])

    def initializeGlobalExteriorElementBoundaryQuadrature(self,t,cebqe):
        nd = self.nd
        for c in [cebqe]:
            for ci in range(self.nc):
                if ('df',ci,ci)in c:
                    if self.velocity is not None:
                        c[('df',ci,ci)][...,:] = self.velocity
                    else:
                        c[('df',ci,ci)].flat[:] = 0.0
                if ('r',ci) in c and ('a',ci,ci) in c:
                    evaluateAtPoints(self.fOfX[ci], c['x'], c[('r',ci)], -1.0)
                    evaluateAtPoints(self.aOfX[ci], c['x'], c[('a',ci,ci)])

    def evaluate(self,t,c):
        if self.timeVaryingCoefficients:
            nd = self.nd
            for ci in range(self.nc):
                if self.velocity is not None:
                    c[('df',ci,ci)][...,:] = self.velocity
                else:
                    c[('df',ci,ci)].flat[:] = 0.0
                evaluateAtPoints(self.fOfX[ci], c['x'], c[('r',ci)], -1.0)
                evaluateAtPoints(self.aOfX[ci], c['x'], c[('a',ci,ci)])

#: the trial spaces the cut-cell kernels are written for: nodal Lagrange P1 and P2 on simplices
CUT_CELL_SPACES = (C0_AffineLinearOnSimplexWithNodalBasis, C0_AffineQuadraticOnSimplexWithNodalBasis)


def _requireNodalLagrangeSimplex(c, femSpace):
    """Refuse a cut-cell feature on a trial space that is not nodal Lagrange P1 or P2 on simplices.

    ADR.h takes the polynomial order from the element's dof count (``pOrder``: nSpace + 1 dofs is P1,
    (nSpace + 1)(nSpace + 2)/2 is P2), and the cut-cell terms (the level sets as nodal values at the dofs, the
    two-sided IFEM basis, the equivalent-polynomial fits, the Nitsche, ghost-penalty and SCIFEM faces) rest on the
    dofs being the vertices (P1) and vertices then edge midpoints (P2). A space with the same dof count that is not
    that, such as the nonconforming P1 (dofs at the face midpoints) or a Bernstein P2, would run those terms on the
    wrong nodal values and return a wrong answer without an error. The plain advection-diffusion-reaction terms
    do not read the dof count and run on any space the kernel is instantiated for, so this checks only when
    ``embeddedBoundary`` or ``immersedBoundary`` is on.
    """
    if not (getattr(c, 'embeddedBoundary', False) or getattr(c, 'immersedBoundary', False)):
        return
    if not isinstance(femSpace, CUT_CELL_SPACES):
        raise NotImplementedError(
            "ADR: embeddedBoundary / immersedBoundary need nodal Lagrange P1 or P2 on simplices "
            "(C0_AffineLinearOnSimplexWithNodalBasis or C0_AffineQuadraticOnSimplexWithNodalBasis), not %s: the kernel reads "
            "the polynomial order from the dof count and the level sets at the dofs"
            % type(femSpace).__name__)


def _requireSupportedDimension(c, nSpace, pOrder=1):
    """Refuse a cut-cell feature in any dimension but 2.

    The two-sided IFEM basis, the cut-face terms (Nitsche, ghost penalty, SCIFEM, the triply-cut edge
    correction) and the composite triply-cut fit are triangle-only, and ADR.h's asserts are compiled out
    (-DNDEBUG), so in 3D they would compute garbage, not stop. The C++ kernel makes the same check
    (ADR.h, requireSupportedDimension); this one fails at setup with the same message. The phase numbers
    are the C44 plan's (PROTEUS_CAMPAIGN_ROSTER.md).
    """
    if getattr(c, 'embeddedBoundary_curved', False):
        if not c.embeddedBoundary:
            raise NotImplementedError("ADR: embeddedBoundary_curved needs embeddedBoundary")
        if nSpace != 3:
            raise NotImplementedError("ADR: embeddedBoundary_curved is implemented on tetrahedra only (curved cuts in 2D "
                                      "are not part of C44 phase 1b)")
        if pOrder != 2:
            raise NotImplementedError("ADR: embeddedBoundary_curved needs a P2 space (the level set is the P2 "
                                      "interpolant; P1 cuts are planar)")
        if c.immersedBoundary or c.embeddedBoundary_robin:
            raise NotImplementedError("ADR: embeddedBoundary_curved is implemented for the embedded solid alone (not "
                                      "with immersedBoundary or embeddedBoundary_robin)")
    if nSpace == 2:
        return
    needs = []
    if c.embeddedBoundary_robin:
        needs.append(("embeddedBoundary_robin (Robin condition on the cut solid surface)", 1))
    if c.immersedBoundary and pOrder != 1:
        needs.append(("immersedBoundary with P2 (the two-sided P2 basis on tetrahedra)", 2))
    if c.PG:
        needs.append(("PG (Petrov-Galerkin test with the IFEM basis)", 2))
    if c.embeddedBoundary and c.immersedBoundary:
        needs.append(("embeddedBoundary together with immersedBoundary (triply-cut elements: composite fit, edge correction)", 3))
    if needs:
        raise NotImplementedError(
            "ADR: not implemented in {0}D (the cut-cell machinery is 2D only): {1}. Planned for C44 phase {2}. "
            "Plain ADR (no embedded or immersed boundary) runs in 3D.".format(
                nSpace, "; ".join(n for n, _ in needs), max(p for _, p in needs)))


class LevelModel(proteus.Transport.OneLevelTransport):
    """
    Optimized LevelModel for ADR equations

    .. inheritance-diagram:: LevelModel
       :parts: 2
    """
    nCalls=0
    def __init__(self,
                 uDict,
                 phiDict,
                 testSpaceDict,
                 matType,
                 dofBoundaryConditionsDict,
                 dofBoundaryConditionsSetterDict,
                 coefficients,
                 elementQuadrature,
                 elementBoundaryQuadrature,
                 fluxBoundaryConditionsDict=None,
                 advectiveFluxBoundaryConditionsSetterDict=None,
                 diffusiveFluxBoundaryConditionsSetterDictDict=None,
                 stressTraceBoundaryConditionsSetterDict=None,
                 stabilization=None,
                 shockCapturing=None,
                 conservativeFluxDict=None,
                 numericalFluxType=None,
                 TimeIntegrationClass=None,
                 massLumping=False,
                 reactionLumping=False,
                 options=None,
                 name='defaultName',
                 reuse_trial_and_test_quadrature=True,
                 sd = True,
                 movingDomain=False):
        if coefficients.embeddedBoundary or coefficients.immersedBoundary:
            self.hasCutCells=True
        self._cutCellsAtConstruction = (bool(coefficients.embeddedBoundary), bool(coefficients.immersedBoundary))
        # Tells the C++ layer to (re)build its per-element cache of the
        # equivalent-polynomial/IFEM reconstruction (cut classification, basis
        # coefficients, H/ImH/D, VA/VB) on the next residual/Jacobian call, then
        # reuse it until this is set True again. Starts True so the cache is
        # built on first use. For a steady problem with a fixed interface this
        # never needs to be set again. For a future moving-interface/unsteady
        # problem, call invalidateIFEMGeometry() whenever the embedded/immersed
        # sdf is re-evaluated (e.g. at the start of each new time step).
        self.recompute_ifem_geometry = True
        from proteus import Comm
        #
        #set the objects describing the method and boundary conditions
        #
        self.movingDomain=movingDomain
        self.tLast_mesh=None
        #
        self.name=name
        self.sd=sd
        self.Hess=False
        self.lowmem=True
        self.timeTerm=True#allow turning off  the  time derivative
        #self.lowmem=False
        self.testIsTrial=True
        self.phiTrialIsTrial=True
        self.u = uDict
        self.ua = {}#analytical solutions
        self.phi  = phiDict
        self.dphi={}
        self.matType = matType
        self.reuse_test_trial_quadrature = reuse_trial_and_test_quadrature#True#False
        if self.reuse_test_trial_quadrature:
            for ci in range(1,coefficients.nc):
                assert self.u[ci].femSpace.sameSpaceAs(self.u[0].femSpace), "to reuse_test_trial_quad all femSpaces must be the same!"
        ## Simplicial Mesh
        self.mesh = self.u[0].femSpace.mesh #assume the same mesh for  all components for now
        # class of the solid cut in each element (cutquadric.CutLabel), written by the kernel when
        # embeddedBoundary_curved is on; counted in the log whenever the geometry is recomputed
        self.embeddedBoundary_cut_label = np.zeros((self.mesh.nElements_global,), 'i')
        self.testSpace = testSpaceDict
        self.dirichletConditions = dofBoundaryConditionsDict
        self.dirichletNodeSetList=None #explicit Dirichlet  conditions for now, no Dirichlet BC constraints
        self.coefficients = coefficients
        # The ghost-penalty and SCIFEM face terms couple the vertex opposite a face in one element to
        # the face's other element. With full-overlap assembly a rank owns such a row only if that
        # other element is local too, which needs two layers of overlap; with one, the face looks
        # exterior on the rank that owns the row and its contribution is lost.
        _c = coefficients
        _requireNodalLagrangeSimplex(_c, self.u[0].femSpace)
        _requireSupportedDimension(_c, self.u[0].femSpace.nSpace_global, self.u[0].femSpace.order)
        _faceTerms = ((_c.embeddedBoundary and _c.embeddedBoundary_ghost_penalty != 0.0) or
                      (_c.immersedBoundary and (_c.immersedSCIFEM_switch != 0.0 or _c.immersedSCIFEM_penalty != 0.0)))
        _layers = getattr(self.mesh, 'nLayersOfOverlap', None)
        if _faceTerms and Comm.get().size() > 1 and _layers is not None and _layers < 2:
            raise ValueError("ADR: the ghost-penalty/SCIFEM face terms need two layers of mesh overlap in "
                             "parallel, but the mesh has {0}. Set MeshTools.getMeshOptions(domain)."
                             "nLayersOfOverlapForParallel = 2 in the p module and nLayersOfOverlapForParallel = 2 "
                             "in the n module.".format(_layers))
        self.coefficients.initializeSDF(self.u[0].femSpace)
        # Level sets as ordinary finite element functions, purely so they land in the
        # h5/xmf archive next to the solution and can be contoured in ParaView. The
        # nodal sdf arrays built by initializeSDF are already indexed the same way as
        # the DOFs of this space, so they can be used as dof arrays directly.
        self.levelSetFunctions = []
        for _name, _dof, _active in [
                ('phi_s', self.coefficients.embeddedBoundary_sdf_nodes,
                 self.coefficients.embeddedBoundary),
                ('phi_f', self.coefficients.immersedBoundary_sdf_nodes,
                 self.coefficients.immersedBoundary)]:
            if _active:
                self.levelSetFunctions.append(
                    FiniteElementFunction(self.u[0].femSpace,
                                                   dof=_dof,
                                                   name=_name))
        self.nc = self.coefficients.nc
        self.stabilization = stabilization
        self.shockCapturing = shockCapturing
        self.conservativeFlux = conservativeFluxDict #no velocity post-processing for now
        self.fluxBoundaryConditions=fluxBoundaryConditionsDict
        self.advectiveFluxBoundaryConditionsSetterDict=advectiveFluxBoundaryConditionsSetterDict
        self.diffusiveFluxBoundaryConditionsSetterDictDict = diffusiveFluxBoundaryConditionsSetterDictDict
        #determine whether  the stabilization term is nonlinear
        self.stabilizationIsNonlinear = False
        #cek come back
        if self.stabilization is not None:
            for ci in range(self.nc):
                if ci in coefficients.mass:
                    for flag in coefficients.mass[ci].values():
                        if flag == 'nonlinear':
                            self.stabilizationIsNonlinear=True
                if  ci in coefficients.advection:
                    for  flag  in coefficients.advection[ci].values():
                        if flag == 'nonlinear':
                            self.stabilizationIsNonlinear=True
                if  ci in coefficients.diffusion:
                    for diffusionDict in coefficients.diffusion[ci].values():
                        for  flag  in diffusionDict.values():
                            if flag != 'constant':
                                self.stabilizationIsNonlinear=True
                if  ci in coefficients.potential:
                     for flag in coefficients.potential[ci].values():
                        if  flag == 'nonlinear':
                            self.stabilizationIsNonlinear=True
                if ci in coefficients.reaction:
                    for flag in coefficients.reaction[ci].values():
                        if  flag == 'nonlinear':
                            self.stabilizationIsNonlinear=True
                if ci in coefficients.hamiltonian:
                    for flag in coefficients.hamiltonian[ci].values():
                        if  flag == 'nonlinear':
                            self.stabilizationIsNonlinear=True
        #determine if we need element boundary storage
        self.elementBoundaryIntegrals = {}
        for ci  in range(self.nc):
            self.elementBoundaryIntegrals[ci] = ((self.conservativeFlux is not None) or
                                                 (numericalFluxType is not None) or
                                                 (self.fluxBoundaryConditions[ci] == 'outFlow') or
                                                 (self.fluxBoundaryConditions[ci] == 'mixedFlow') or
                                                 (self.fluxBoundaryConditions[ci] == 'setFlow'))
        #
        #calculate some dimensions
        #
        self.nSpace_global    = self.u[0].femSpace.nSpace_global #assume same space dim for all variables
        self.nDOF_trial_element     = [u_j.femSpace.max_nDOF_element for  u_j in self.u.values()]
        self.nDOF_phi_trial_element     = [phi_k.femSpace.max_nDOF_element for  phi_k in self.phi.values()]
        self.n_phi_ip_element = [phi_k.femSpace.referenceFiniteElement.interpolationConditions.nQuadraturePoints for  phi_k in self.phi.values()]
        self.nDOF_test_element     = [femSpace.max_nDOF_element for femSpace in self.testSpace.values()]
        self.nFreeDOF_global  = [dc.nFreeDOF_global for dc in self.dirichletConditions.values()]
        self.nVDOF_element    = sum(self.nDOF_trial_element)
        self.nFreeVDOF_global = sum(self.nFreeDOF_global)
        #
        NonlinearEquation.__init__(self,self.nFreeVDOF_global)
        #
        #build the quadrature point dictionaries from the input (this
        #is just for convenience so that the input doesn't have to be
        #complete)
        #
        elementQuadratureDict={}
        elemQuadIsDict = isinstance(elementQuadrature,dict)
        if elemQuadIsDict: #set terms manually
            for I in self.coefficients.elementIntegralKeys:
                if I in elementQuadrature:
                    elementQuadratureDict[I] = elementQuadrature[I]
                else:
                    elementQuadratureDict[I] = elementQuadrature['default']
        else:
            for I in self.coefficients.elementIntegralKeys:
                elementQuadratureDict[I] = elementQuadrature
        if self.stabilization is not None:
            for I in self.coefficients.elementIntegralKeys:
                if elemQuadIsDict:
                    if I in elementQuadrature:
                        elementQuadratureDict[('stab',)+I[1:]] = elementQuadrature[I]
                    else:
                        elementQuadratureDict[('stab',)+I[1:]] = elementQuadrature['default']
                else:
                    elementQuadratureDict[('stab',)+I[1:]] = elementQuadrature
        if self.shockCapturing is not None:
            for ci in self.shockCapturing.components:
                if elemQuadIsDict:
                    if ('numDiff',ci,ci) in elementQuadrature:
                        elementQuadratureDict[('numDiff',ci,ci)] = elementQuadrature[('numDiff',ci,ci)]
                    else:
                        elementQuadratureDict[('numDiff',ci,ci)] = elementQuadrature['default']
                else:
                    elementQuadratureDict[('numDiff',ci,ci)] = elementQuadrature
        if massLumping:
            for ci in self.coefficients.mass.keys():
                elementQuadratureDict[('m',ci)] = Quadrature.SimplexLobattoQuadrature(self.nSpace_global,1)
            for I in self.coefficients.elementIntegralKeys:
                elementQuadratureDict[('stab',)+I[1:]] = Quadrature.SimplexLobattoQuadrature(self.nSpace_global,1)
        if reactionLumping:
            for ci in self.coefficients.mass.keys():
                elementQuadratureDict[('r',ci)] = Quadrature.SimplexLobattoQuadrature(self.nSpace_global,1)
            for I in self.coefficients.elementIntegralKeys:
                elementQuadratureDict[('stab',)+I[1:]] = Quadrature.SimplexLobattoQuadrature(self.nSpace_global,1)
        elementBoundaryQuadratureDict={}
        if isinstance(elementBoundaryQuadrature,dict): #set terms manually
            for I in self.coefficients.elementBoundaryIntegralKeys:
                if I in elementBoundaryQuadrature:
                    elementBoundaryQuadratureDict[I] = elementBoundaryQuadrature[I]
                else:
                    elementBoundaryQuadratureDict[I] = elementBoundaryQuadrature['default']
        else:
            for I in self.coefficients.elementBoundaryIntegralKeys:
                elementBoundaryQuadratureDict[I] = elementBoundaryQuadrature
        #
        # find the union of all element quadrature points and
        # build a quadrature rule for each integral that has a
        # weight at each point in the union
        (self.elementQuadraturePoints,self.elementQuadratureWeights,
         self.elementQuadratureRuleIndeces) = Quadrature.buildUnion(elementQuadratureDict)
        self.nQuadraturePoints_element = self.elementQuadraturePoints.shape[0]
        self.nQuadraturePoints_global = self.nQuadraturePoints_element*self.mesh.nElements_global
        #
        #Repeat the same thing for the element boundary quadrature
        #
        (self.elementBoundaryQuadraturePoints,
         self.elementBoundaryQuadratureWeights,
         self.elementBoundaryQuadratureRuleIndeces) = Quadrature.buildUnion(elementBoundaryQuadratureDict)
        self.nElementBoundaryQuadraturePoints_elementBoundary = self.elementBoundaryQuadraturePoints.shape[0]
        self.nElementBoundaryQuadraturePoints_global = (self.mesh.nElements_global*
                                                        self.mesh.nElementBoundaries_element*
                                                        self.nElementBoundaryQuadraturePoints_elementBoundary)
        #
        #simplified allocations for test==trial and also check if space is mixed or not
        #
        self.q={}
        self.ebq={}
        self.ebq_global={}
        self.ebqe={}
        self.phi_ip={}
        #mesh
        self.q['x'] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element,3),'d')
        self.ebqe['x'] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary,3),'d')
        self.q[('u',0)] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element),'d')
        self.q[('grad(u)',0)] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element,self.nSpace_global),'d')
        self.q[('a',0,0)] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element,self.coefficients.sdInfo[(0,0)][0][-1]),'d')
        self.q['a_div'] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element,self.nSpace_global),'d')
        self.q[('df',0,0)] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element,self.nSpace_global),'d')
        self.q[('r',0)] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element),'d')
        self.q[('cfl',0)] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element),'d')
        self.q[('numDiff',0,0)] = np.zeros((self.mesh.nElements_global,self.nQuadraturePoints_element),'d')

        self.ebqe['penalty'] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'d')
        self.ebqe[('u',0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'d')
        self.ebqe[('diffusiveFlux_bc_flag',0,0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'i')
        self.ebqe[('diffusiveFlux_bc',0,0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'d')
        self.ebqe[('advectiveFlux_bc_flag',0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'i')
        self.ebqe[('advectiveFlux_bc',0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'d')
        self.ebqe[('grad(u)',0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary,self.nSpace_global),'d')
        self.ebqe[('a',0,0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary,self.coefficients.sdInfo[(0,0)][0][-1]),'d')
        self.ebqe[('df',0,0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary,self.nSpace_global),'d')
        self.ebqe[('r',0)] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'d')

        self.points_elementBoundaryQuadrature= set()
        self.scalars_elementBoundaryQuadrature= set([('u',ci) for ci in range(self.nc)])
        self.vectors_elementBoundaryQuadrature= set()
        self.tensors_elementBoundaryQuadrature= set()
        log(memory("element and element boundary Jacobians","OneLevelTransport"),level=4)
        self.inflowBoundaryBC = {}
        self.inflowBoundaryBC_values = {}
        self.inflowFlux = {}
        for cj in range(self.nc):
             self.inflowBoundaryBC[cj] = np.zeros((self.mesh.nExteriorElementBoundaries_global,),'i')
             self.inflowBoundaryBC_values[cj] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nDOF_trial_element[cj]),'d')
             self.inflowFlux[cj] = np.zeros((self.mesh.nExteriorElementBoundaries_global,self.nElementBoundaryQuadraturePoints_elementBoundary),'d')
        self.internalNodes = set(range(self.mesh.nNodes_global))
        #identify the internal nodes this is ought to be in mesh
        ##\todo move this to mesh
        for ebNE in range(self.mesh.nExteriorElementBoundaries_global):
            ebN = self.mesh.exteriorElementBoundariesArray[ebNE]
            eN_global   = self.mesh.elementBoundaryElementsArray[ebN,0]
            ebN_element  = self.mesh.elementBoundaryLocalElementBoundariesArray[ebN,0]
            for i in range(self.mesh.nNodes_element):
                if i != ebN_element:
                    I = self.mesh.elementNodesArray[eN_global,i]
                    self.internalNodes -= set([I])
        self.nNodes_internal = len(self.internalNodes)
        self.internalNodesArray=np.zeros((self.nNodes_internal,),cmeshTools.INDEX_DTYPE)
        for nI,n in enumerate(self.internalNodes):
            self.internalNodesArray[nI]=n
        #
        del self.internalNodes
        self.internalNodes = None
        log("Updating local to global mappings",2)
        self.updateLocal2Global()
        log("Building time integration object",2)
        log(memory("inflowBC, internalNodes,updateLocal2Global","OneLevelTransport"),level=4)
        if self.stabilization and self.stabilization.usesGradientStabilization:
            self.timeIntegration = TimeIntegrationClass(self,integrateInterpolationPoints=True)
        else:
             self.timeIntegration = TimeIntegrationClass(self)

        if options is not None:
            self.timeIntegration.setFromOptions(options)
        log(memory("TimeIntegration","OneLevelTransport"),level=4)
        log("Calculating numerical quadrature formulas",2)
        self.calculateQuadrature()

        comm = Comm.get()
        self.comm=comm
        if comm.size() > 1:
            assert numericalFluxType is not None and numericalFluxType.useWeakDirichletConditions,"You must use a numerical flux to apply weak boundary conditions for parallel runs"

        self.setupFieldStrides()

        log(memory("stride+offset","OneLevelTransport"),level=4)
        if numericalFluxType is not None:
            if options is None or options.periodicDirichletConditions is None:
                self.numericalFlux = numericalFluxType(self,
                                                       dofBoundaryConditionsSetterDict,
                                                       advectiveFluxBoundaryConditionsSetterDict,
                                                       diffusiveFluxBoundaryConditionsSetterDictDict)
            else:
                self.numericalFlux = numericalFluxType(self,
                                                       dofBoundaryConditionsSetterDict,
                                                       advectiveFluxBoundaryConditionsSetterDict,
                                                       diffusiveFluxBoundaryConditionsSetterDictDict,
                                                       options.periodicDirichletConditions)
        else:
            self.numericalFlux = None
        #set penalty terms
        #cek todo move into numerical flux initialization
        if 'penalty'in self.ebq_global:
            for ebN in range(self.mesh.nElementBoundaries_global):
                for k in range(self.nElementBoundaryQuadraturePoints_elementBoundary):
                    self.ebq_global['penalty'][ebN,k] = self.numericalFlux.penalty_constant/(self.mesh.elementBoundaryDiametersArray[ebN]**self.numericalFlux.penalty_power)
        #penalty term
        #cek move  to Numerical flux initialization
        if 'penalty' in self.ebqe:
            for ebNE in range(self.mesh.nExteriorElementBoundaries_global):
                ebN = self.mesh.exteriorElementBoundariesArray[ebNE]
                for k in range(self.nElementBoundaryQuadraturePoints_elementBoundary):
                    self.ebqe['penalty'][ebNE,k] = self.numericalFlux.penalty_constant/self.mesh.elementBoundaryDiametersArray[ebN]**self.numericalFlux.penalty_power
        log(memory("numericalFlux","OneLevelTransport"),level=4)
        self.elementEffectiveDiametersArray  = self.mesh.elementInnerDiametersArray
        #use post processing tools to get conservative fluxes, None by default
        from proteus import PostProcessingTools
        self.velocityPostProcessor = PostProcessingTools.VelocityPostProcessingChooser(self)
        log(memory("velocity postprocessor","OneLevelTransport"),level=4)
        #helper for writing out data storage
        from proteus import Archiver
        self.elementQuadratureDictionaryWriter = Archiver.XdmfWriter()
        self.elementBoundaryQuadratureDictionaryWriter = Archiver.XdmfWriter()
        self.exteriorElementBoundaryQuadratureDictionaryWriter = Archiver.XdmfWriter()
        for ci,fbcObject  in self.fluxBoundaryConditionsObjectsDict.items():
            self.ebqe[('advectiveFlux_bc_flag',ci)] = np.zeros(self.ebqe[('advectiveFlux_bc',ci)].shape,'i')
            for t,g in fbcObject.advectiveFluxBoundaryConditionsDict.items():
                if ci in self.coefficients.advection:
                    self.ebqe[('advectiveFlux_bc',ci)][t[0],t[1]] = g(self.ebqe[('x')][t[0],t[1]],self.timeIntegration.t)
                    self.ebqe[('advectiveFlux_bc_flag',ci)][t[0],t[1]] = 1
            for ck,diffusiveFluxBoundaryConditionsDict in fbcObject.diffusiveFluxBoundaryConditionsDictDict.items():
                self.ebqe[('diffusiveFlux_bc_flag',ck,ci)] = np.zeros(self.ebqe[('diffusiveFlux_bc',ck,ci)].shape,'i')
                for t,g in diffusiveFluxBoundaryConditionsDict.items():
                    self.ebqe[('diffusiveFlux_bc',ck,ci)][t[0],t[1]] = g(self.ebqe[('x')][t[0],t[1]],self.timeIntegration.t)
                    self.ebqe[('diffusiveFlux_bc_flag',ck,ci)][t[0],t[1]] = 1
        self.numericalFlux.setDirichletValues(self.ebqe)
        if self.movingDomain:
            self.MOVING_DOMAIN=1.0
        else:
            self.MOVING_DOMAIN=0.0
        #cek hack
        self.movingDomain=False
        self.MOVING_DOMAIN=0.0
        if self.mesh.nodeVelocityArray is None:
            self.mesh.nodeVelocityArray = np.zeros(self.mesh.nodeArray.shape,'d')
        #cek/ido todo replace python loops in modules with optimized code if possible/necessary
        self.forceStrongConditions=coefficients.forceStrongDirichlet
        self.dirichletConditionsForceDOF = DOFBoundaryConditions(self.u[0].femSpace,dofBoundaryConditionsSetterDict[0],weakDirichletConditions=False)
        compKernelFlag = 0
        self.adr = cADR_base(self.nSpace_global,
                               self.nQuadraturePoints_element,
                               self.u[0].femSpace.elementMaps.localFunctionSpace.dim,
                               self.u[0].femSpace.referenceFiniteElement.localFunctionSpace.dim,
                               self.testSpace[0].referenceFiniteElement.localFunctionSpace.dim,
                               self.nElementBoundaryQuadraturePoints_elementBoundary,
                               compKernelFlag)
    def calculateCoefficients(self):
        pass

    def _mesh_l2g(self):
        """Vertex numbers of each element in the numbering of the mesh_dof array.

        For P1, mesh_dof is the node array and the vertices are the element's nodes. For P2,
        mesh_dof is the dof map's Lagrange-node array (the kernel also reads it through u_l2g for
        the cut geometry), so the vertices must be the element's vertex dofs, the first entries of
        each row of the dof map. Node numbers coincide with those only in serial, where vertex dofs
        are numbered first; on a partitioned mesh they did not, and P2 elements were mapped with the
        coordinates of other points (NaN residual on 2 ranks). Arrays the kernel reads through
        mesh_l2g must be in the same numbering (see _nodeDiameters).
        """
        if self.u[0].femSpace.order == 1:
            return self.mesh.elementNodesArray
        if getattr(self, '_mesh_l2g_vertices', None) is None:
            nV = self.mesh.elementNodesArray.shape[1]
            self._mesh_l2g_vertices = np.ascontiguousarray(self.u[0].femSpace.dofMap.l2g[:, :nV])
        return self._mesh_l2g_vertices

    def _nodeDiameters(self):
        """mesh.nodeDiametersArray in the numbering of _mesh_l2g, which the kernel reads it through
        (the Nitsche penalty length h_phi). For P2 that is the vertex dofs, not the nodes."""
        if self.u[0].femSpace.order == 1:
            return self.mesh.nodeDiametersArray
        if getattr(self, '_nodeDiameters_vertices', None) is None:
            d = np.zeros((self.u[0].femSpace.dim,), 'd')
            d[self._mesh_l2g()] = self.mesh.nodeDiametersArray[self.mesh.elementNodesArray]
            self._nodeDiameters_vertices = d
        return self._nodeDiameters_vertices
    def _u_hess_trial_ref(self):
        """Reference-element Hessians of the trial basis at the element quadrature points,
        shape (nQ, nDOF, nd, nd); the subgrid error's strong residual needs them for P2 and up."""
        if not hasattr(self, '_hess_psi'):
            lfs = self.u[0].femSpace.referenceFiniteElement.localFunctionSpace
            nd = self.nSpace_global
            self._hess_psi = np.zeros(self.u[0].femSpace.psi.shape + (nd, nd), 'd')
            for k in range(self._hess_psi.shape[0]):
                for j in range(self._hess_psi.shape[1]):
                    self._hess_psi[k, j] = np.asarray(lfs.basisHessians[j](self.elementQuadraturePoints[k]))[:nd, :nd]
        return self._hess_psi
    def getResidual(self,u,r):
        import pdb
        import copy
        """
        Calculate the element residuals and add in to the global residual
        """
        r.fill(0.0)
        try:
            self.isActiveDOF[:] = 0.0
        except AttributeError:
            self.isActiveDOF = np.zeros_like(r)
        #Load the unknowns into the finite element dof
        self.setUnknowns(u)


        #no flux boundary conditions
        argsDict = cArgumentsDict.ArgumentsDict()
        argsDict["mesh_trial_ref"] = self.u[0].femSpace.elementMaps.psi
        argsDict["mesh_grad_trial_ref"] = self.u[0].femSpace.elementMaps.grad_psi
        # ToDo: Have lagrange nodes for all DOFmaps. 
        argsDict["mesh_dof"] = self.mesh.nodeArray if (self.u[0].femSpace.order==1) else self.u[0].femSpace.dofMap.lagrangeNodesArray
        argsDict["mesh_l2g"] = self._mesh_l2g()
        argsDict["x_ref"] = self.elementQuadraturePoints
        argsDict["xB_ref"] = self.elementBoundaryQuadraturePoints
        argsDict["dV_ref"] = self.elementQuadratureWeights[('u',0)]
        argsDict["u_trial_ref"] = self.u[0].femSpace.psi
        argsDict["u_grad_trial_ref"] = self.u[0].femSpace.grad_psi
        argsDict["u_test_ref"] = self.u[0].femSpace.psi
        argsDict["u_grad_test_ref"] = self.u[0].femSpace.grad_psi
        argsDict["elementDiameter"] = self.mesh.elementDiametersArray
        argsDict["elementBoundaryDiameter"] = self.mesh.elementBoundaryDiametersArray
        argsDict["nodeDiametersArray"] = self._nodeDiameters()
        argsDict["cfl"] = self.q[('cfl',0)]
        argsDict["Ct_sge"] = self.shockCapturing.shockCapturingFactor
        argsDict["sc_uref"] = self.coefficients.sc_uref
        argsDict["sc_alpha"] = self.coefficients.sc_beta
        argsDict["useMetrics"] = self.coefficients.useMetrics
        argsDict["sgeDiffusion"] = self.coefficients.sge_diffusion
        argsDict["u_hess_trial_ref"] = self._u_hess_trial_ref()
        argsDict["q_a_div"] = self.q['a_div']
        argsDict["mesh_trial_trace_ref"] = self.u[0].femSpace.elementMaps.psi_trace
        argsDict["mesh_grad_trial_trace_ref"] = self.u[0].femSpace.elementMaps.grad_psi_trace
        argsDict["dS_ref"] = self.elementBoundaryQuadratureWeights[('u',0)]
        argsDict["u_trial_trace_ref"] = self.u[0].femSpace.psi_trace
        argsDict["u_grad_trial_trace_ref"] = self.u[0].femSpace.grad_psi_trace
        argsDict["u_test_trace_ref"] = self.u[0].femSpace.psi_trace
        argsDict["u_grad_test_trace_ref"] = self.u[0].femSpace.grad_psi_trace
        argsDict["normal_ref"] = self.u[0].femSpace.elementMaps.boundaryNormals
        argsDict["boundaryJac_ref"] = self.u[0].femSpace.elementMaps.boundaryJacobians
        argsDict["nElements_global"] = self.mesh.nElements_global
        argsDict["nElements_owned"] = int(self.mesh.nElements_owned)
        argsDict["nElementBoundaries_owned"] = int(self.mesh.nElementBoundaries_owned)
        argsDict["u_l2g"] = self.u[0].femSpace.dofMap.l2g
        argsDict["u_dof"] = self.u[0].dof
        argsDict["sd_rowptr"] = self.coefficients.sdInfo[(0,0)][0]
        argsDict["sd_colind"] = self.coefficients.sdInfo[(0,0)][1]
        argsDict["q_a"] = self.q[('a',0,0)]
        argsDict["q_v"] = self.q[('df',0,0)]
        argsDict["q_r"] = self.q[('r',0)]
        argsDict["lag_shockCapturing"] = self.shockCapturing.lag
        argsDict["shockCapturingDiffusion"] = self.shockCapturing.shockCapturingFactor
        argsDict["q_numDiff_u"] = self.shockCapturing.numDiff[0]
        argsDict["q_numDiff_u_last"] = self.shockCapturing.numDiff_last[0]
        argsDict["offset_u"] = self.offset[0]
        argsDict["stride_u"] = self.stride[0]
        argsDict["globalResidual"] = r
        argsDict["nExteriorElementBoundaries_global"] = self.mesh.nExteriorElementBoundaries_global
        argsDict["exteriorElementBoundariesArray"] = self.mesh.exteriorElementBoundariesArray
        argsDict["elementBoundaryElementsArray"] = self.mesh.elementBoundaryElementsArray
        argsDict["elementBoundariesArray"] = self.mesh.elementBoundariesArray
        argsDict["elementBoundaryLocalElementBoundariesArray"] = self.mesh.elementBoundaryLocalElementBoundariesArray
        argsDict["ebqe_a"] = self.ebqe[('a',0,0)]
        argsDict["ebqe_v"] = self.ebqe[('df',0,0)]
        argsDict["isDOFBoundary_u"] = self.numericalFlux.isDOFBoundary[0]
        argsDict["ebqe_bc_u_ext"] = self.numericalFlux.ebqe[('u',0)]
        argsDict["isDiffusiveFluxBoundary_u"] = self.ebqe[('diffusiveFlux_bc_flag',0,0)]
        argsDict["isAdvectiveFluxBoundary_u"] = self.ebqe[('advectiveFlux_bc_flag',0)]
        argsDict["ebqe_bc_flux_u_ext"] = self.ebqe[('diffusiveFlux_bc',0,0)]
        argsDict["ebqe_bc_advectiveFlux_u_ext"] = self.ebqe[('advectiveFlux_bc',0)]
        argsDict["ebqe_penalty_ext"] = self.ebqe['penalty']
        argsDict["eb_adjoint_sigma"] = self.numericalFlux.boundaryAdjoint_sigma
        argsDict["embeddedBoundary"] = self.coefficients.embeddedBoundary
        argsDict["embeddedBoundary_penalty"] = self.coefficients.embeddedBoundary_penalty
        argsDict["embeddedBoundary_ghost_penalty"] = self.coefficients.embeddedBoundary_ghost_penalty
        argsDict["embeddedBoundary_curved"] = int(bool(self.coefficients.embeddedBoundary_curved))
        argsDict["embeddedBoundary_cut_label"] = self.embeddedBoundary_cut_label
        argsDict["embedded_ghost_penalty"] = self.coefficients.embeddedBoundary_ghost_penalty
        argsDict["embeddedBoundary_sdf_nodes"] = self.coefficients.embeddedBoundary_sdf_nodes
        argsDict["embeddedBoundary_sdf_q"] = self.q['embeddedBoundary_sdf']
        argsDict["embeddedBoundary_normal_q"] = self.q['embeddedBoundary_normal']
        argsDict["embeddedBoundary_u_q"] = self.q['embeddedBoundary_u']
        argsDict["embeddedBoundary_u_inner_q"] = self.q['embeddedBoundary_u_inner']
        argsDict["embeddedBoundary_u_outer_q"] = self.q['embeddedBoundary_u_outer']
        argsDict["embeddedBoundary_robin"] = self.coefficients.embeddedBoundary_robin
        argsDict["embeddedBoundary_robin_h_inner"] = self.coefficients.embeddedBoundary_robin_h_inner
        argsDict["embeddedBoundary_robin_h_outer"] = self.coefficients.embeddedBoundary_robin_h_outer
        argsDict["embeddedBoundary_robin_uInfinity_inner_q"] = self.q['embeddedBoundary_robin_uInfinity_inner']
        argsDict["embeddedBoundary_robin_uInfinity_outer_q"] = self.q['embeddedBoundary_robin_uInfinity_outer']
        argsDict["immersedBoundary"] = self.coefficients.immersedBoundary
        argsDict["immersedBoundary_penalty"] = self.coefficients.immersedBoundary_penalty
        argsDict["immersedSCIFEM_switch"] = self.coefficients.immersedSCIFEM_switch
        argsDict["immersedSCIFEM_penalty"] = self.coefficients.immersedSCIFEM_penalty
        argsDict["triplyCut_edgeFluidSide"] = int(self.coefficients.triplyCut_edgeFluidSide)
        argsDict["triplyCut_edgeBoundaryOnly"] = int(self.coefficients.triplyCut_edgeBoundaryOnly)
        argsDict["PG"] = self.coefficients.PG
        argsDict["immersedBoundary_sdf_nodes"] = self.coefficients.immersedBoundary_sdf_nodes
        argsDict["immersedBoundary_sdf_q"] = self.q['immersedBoundary_sdf']
        argsDict["immersedBoundary_normal_q"] = self.q['immersedBoundary_normal']
        argsDict["immersedBoundary_u_q"] = self.q['immersedBoundary_u']
        argsDict["x_ref"] = self.elementQuadraturePoints
        argsDict["elementBoundaryDiameter"] = self.mesh.elementBoundaryDiametersArray
        argsDict["nodeDiametersArray"] = self._nodeDiameters()
        argsDict["nElementBoundaries_owned"] = int(self.mesh.nElementBoundaries_owned)
        argsDict["elementBoundariesArray"] = self.mesh.elementBoundariesArray
        argsDict["immersedBoundary_fluxJump_q"] = self.q['immersedBoundary_fluxJump']
        argsDict["immersedBoundary_fluxJumpVector_q"] = self.q['immersedBoundary_fluxJumpVector']
        argsDict["immersedBoundary_fluxJump_element"] = self.coefficients.immersedBoundary_fluxJump_element
        argsDict["immersedBoundary_fluxJumpLift"] = int(self.coefficients.immersedBoundary_fluxJumpLift)
        argsDict["immersedBoundary_solutionJump_nodes"] = self.coefficients.immersedBoundary_solutionJump_nodes
        argsDict["isActiveDOF"] = self.isActiveDOF
        argsDict["mua"] = self.coefficients.mua
        argsDict["mub"] = self.coefficients.mub
        argsDict["jf"] = self.coefficients.jf
        argsDict["q_u_exact_inner"] = self.q[('u_exact_inner',0)]
        argsDict["q_u_exact_outer"] = self.q[('u_exact_outer',0)]
        argsDict["q_grad_u_exact_inner"] = self.q[('grad_u_exact_inner',0)]
        argsDict["q_grad_u_exact_outer"] = self.q[('grad_u_exact_outer',0)]
        argsDict["recomputeIFEMGeometry"] = int(self.recompute_ifem_geometry)
        _geometryRecomputed = self.recompute_ifem_geometry
        self.recompute_ifem_geometry = False
        self.L2_error = np.array((0.0,),'d')
        argsDict["L2_error"] = self.L2_error
        self.Linfty_error = np.array((0.0,),'d')
        argsDict["Linfty_error"] = self.Linfty_error
        self.H1_error = np.array((0.0,),'d')  # squared H1 seminorm of the error
        argsDict["H1_error"] = self.H1_error
        if self.forceStrongConditions:
            for dofN, g in list(self.dirichletConditionsForceDOF.DOFBoundaryConditionsDict.items()):
                self.u[0].dof[dofN] = g(self.dirichletConditionsForceDOF.DOFBoundaryPointDict[dofN], self.timeIntegration.t)
        self.adr.calculateResidual(argsDict)
        if _geometryRecomputed and self.coefficients.embeddedBoundary_curved:
            self._logCutLabels()
        self.L2_error[0] = globalSum(self.L2_error[0])
        self.Linfty_error[0] = globalMax(self.Linfty_error[0])
        self.H1_error[0] = globalSum(self.H1_error[0])
        if self.forceStrongConditions:
            for dofN, g in list(self.dirichletConditionsForceDOF.DOFBoundaryConditionsDict.items()):
                r[self.offset[0] + self.stride[0] * dofN] = self.u[0].dof[dofN] - g(self.dirichletConditionsForceDOF.DOFBoundaryPointDict[dofN], self.timeIntegration.t)
        # Inactive DOFs (isActiveDOF==0) touch only elements where H_s=D_s=D_f=0
        # everywhere -- every bulk/Nitsche/immersed term in every such element is
        # multiplied by one of those, so an inactive DOF's own value is never read by
        # anything the solve actually uses. Leave it alone instead of zeroing it: a
        # DOF that also carries an exterior Dirichlet condition should keep that value, not get stomped back
        # to 0 after this call already used it correctly to build the residual above.
        r*=self.isActiveDOF
        log("2 error = {0}".format(self.L2_error**0.5),level=3)
        log("infty error = {0}".format(self.Linfty_error),level=3)
        log("Global residual",level=9,data=r)
        #log("   Mass Conservation Error",level=3,data=self.coefficients.massConservationError)
        self.nonlinear_function_evaluations += 1
    def _logCutLabels(self):
        """Count the elements by the class of the solid cut (C44 phase 1b, decision P1: the elements the vertex
        signs do not see as cut are integrated, and counted here)."""
        names = ("uncut (fluid)", "uncut (solid)", "simple cut", "edge cut twice", "sub-nodal")
        owned = self.embeddedBoundary_cut_label[:self.mesh.nElements_owned]
        counts = [int(globalSum(float(np.count_nonzero(owned == i)))) for i in range(len(names))]
        log("ADR embeddedBoundary_curved: elements by the class of the solid cut: " +
            ", ".join("{0} {1}".format(n, c) for n, c in zip(names, counts)), level=1)
        self.cut_label_counts = dict(zip(names, counts))

    def _checkCutCellsUnchanged(self):
        """Refuse ``embeddedBoundary`` / ``immersedBoundary`` that changed after the model was built (``getJacobian`` calls it).

        Either one puts the edge-based ghost-penalty couplings across the faces of cut cells into the Jacobian's sparsity pattern
        (``hasCutCells``), decided when the model is built; set afterwards, the Jacobian has no slot for them (RANS2P's
        ``useExact``, the same hazard and the same refusal). Set them in the Coefficients' arguments."""
        built = getattr(self, '_cutCellsAtConstruction', None)
        now = (bool(self.coefficients.embeddedBoundary), bool(self.coefficients.immersedBoundary))
        if built is not None and now != built:
            raise RuntimeError(
                "ADR: (embeddedBoundary, immersedBoundary) is %s and was %s when the model was built; it fixes the Jacobian's "
                "sparsity pattern (the ghost-penalty couplings of the cut cells), so set it in the Coefficients' "
                "arguments, before the model is built" % (now, built))

    def getJacobian(self,jacobian):
        self._checkCutCellsUnchanged()
        #import superluWrappers
        #import numpy
        import pdb
        cfemIntegrals.zeroJacobian_CSR(self.nNonzerosInJacobian,jacobian)
        argsDict = cArgumentsDict.ArgumentsDict()
        argsDict["mesh_trial_ref"] = self.u[0].femSpace.elementMaps.psi
        argsDict["mesh_grad_trial_ref"] = self.u[0].femSpace.elementMaps.grad_psi
        argsDict["mesh_dof"] = self.mesh.nodeArray if (self.u[0].femSpace.order==1) else self.u[0].femSpace.dofMap.lagrangeNodesArray
        argsDict["mesh_l2g"] = self._mesh_l2g()
        argsDict["x_ref"] = self.elementQuadraturePoints
        argsDict["xB_ref"] = self.elementBoundaryQuadraturePoints
        argsDict["dV_ref"] = self.elementQuadratureWeights[('u',0)]
        argsDict["u_trial_ref"] = self.u[0].femSpace.psi
        argsDict["u_grad_trial_ref"] = self.u[0].femSpace.grad_psi
        argsDict["u_test_ref"] = self.u[0].femSpace.psi
        argsDict["u_grad_test_ref"] = self.u[0].femSpace.grad_psi
        argsDict["elementDiameter"] = self.mesh.elementDiametersArray
        argsDict["elementBoundaryDiameter"] = self.mesh.elementBoundaryDiametersArray
        argsDict["nodeDiametersArray"] = self._nodeDiameters()
        argsDict["cfl"] = self.q[('cfl',0)]
        argsDict["Ct_sge"] = self.shockCapturing.shockCapturingFactor
        argsDict["sc_uref"] = self.coefficients.sc_uref
        argsDict["sc_alpha"] = self.coefficients.sc_beta
        argsDict["useMetrics"] = self.coefficients.useMetrics
        argsDict["sgeDiffusion"] = self.coefficients.sge_diffusion
        argsDict["u_hess_trial_ref"] = self._u_hess_trial_ref()
        argsDict["q_a_div"] = self.q['a_div']
        argsDict["mesh_trial_trace_ref"] = self.u[0].femSpace.elementMaps.psi_trace
        argsDict["mesh_grad_trial_trace_ref"] = self.u[0].femSpace.elementMaps.grad_psi_trace
        argsDict["dS_ref"] = self.elementBoundaryQuadratureWeights[('u',0)]
        argsDict["u_trial_trace_ref"] = self.u[0].femSpace.psi_trace
        argsDict["u_grad_trial_trace_ref"] = self.u[0].femSpace.grad_psi_trace
        argsDict["u_test_trace_ref"] = self.u[0].femSpace.psi_trace
        argsDict["u_grad_test_trace_ref"] = self.u[0].femSpace.grad_psi_trace
        argsDict["normal_ref"] = self.u[0].femSpace.elementMaps.boundaryNormals
        argsDict["boundaryJac_ref"] = self.u[0].femSpace.elementMaps.boundaryJacobians
        argsDict["nElements_global"] = self.mesh.nElements_global
        argsDict["nElementBoundaries_owned"] = int(self.mesh.nElementBoundaries_owned)
        argsDict["u_l2g"] = self.u[0].femSpace.dofMap.l2g
        argsDict["u_dof"] = self.u[0].dof
        argsDict["sd_rowptr"] = self.coefficients.sdInfo[(0,0)][0]
        argsDict["sd_colind"] = self.coefficients.sdInfo[(0,0)][1]
        argsDict["q_a"] = self.q[('a',0,0)]
        argsDict["q_v"] = self.q[('df',0,0)]
        argsDict["q_r"] = self.q[('r',0)]
        argsDict["lag_shockCapturing"] = self.shockCapturing.lag
        argsDict["shockCapturingDiffusion"] = self.shockCapturing.shockCapturingFactor
        argsDict["q_numDiff_u"] = self.shockCapturing.numDiff[0]
        argsDict["q_numDiff_u_last"] = self.shockCapturing.numDiff_last[0]
        argsDict["csrRowIndeces_u_u"] = self.csrRowIndeces[(0,0)]
        argsDict["csrColumnOffsets_u_u"] = self.csrColumnOffsets[(0,0)]
        argsDict["globalJacobian"] = jacobian.getCSRrepresentation()[2]
        argsDict["nExteriorElementBoundaries_global"] = self.mesh.nExteriorElementBoundaries_global
        argsDict["exteriorElementBoundariesArray"] = self.mesh.exteriorElementBoundariesArray
        argsDict["elementBoundaryElementsArray"] = self.mesh.elementBoundaryElementsArray
        argsDict["elementBoundariesArray"] = self.mesh.elementBoundariesArray
        argsDict["elementBoundaryLocalElementBoundariesArray"] = self.mesh.elementBoundaryLocalElementBoundariesArray
        argsDict["ebqe_a"] = self.ebqe[('a',0,0)]
        argsDict["ebqe_v"] = self.ebqe[('df',0,0)]
        argsDict["isDOFBoundary_u"] = self.numericalFlux.isDOFBoundary[0]
        argsDict["ebqe_bc_u_ext"] = self.numericalFlux.ebqe[('u',0)]
        argsDict["isDiffusiveFluxBoundary_u"] = self.ebqe[('diffusiveFlux_bc_flag',0,0)]
        argsDict["isAdvectiveFluxBoundary_u"] = self.ebqe[('advectiveFlux_bc_flag',0)]
        argsDict["ebqe_bc_flux_u_ext"] = self.ebqe[('diffusiveFlux_bc',0,0)]
        argsDict["ebqe_bc_advectiveFlux_u_ext"] = self.ebqe[('advectiveFlux_bc',0)]
        argsDict["csrColumnOffsets_eb_u_u"] = self.csrColumnOffsets_eb[(0,0)]
        argsDict["ebqe_penalty_ext"] = self.ebqe['penalty']
        argsDict["eb_adjoint_sigma"] = self.numericalFlux.boundaryAdjoint_sigma
        argsDict["embeddedBoundary"] = self.coefficients.embeddedBoundary
        argsDict["embeddedBoundary_penalty"] = self.coefficients.embeddedBoundary_penalty
        argsDict["embeddedBoundary_ghost_penalty"] = self.coefficients.embeddedBoundary_ghost_penalty
        argsDict["embeddedBoundary_curved"] = int(bool(self.coefficients.embeddedBoundary_curved))
        argsDict["embeddedBoundary_cut_label"] = self.embeddedBoundary_cut_label
        argsDict["embedded_ghost_penalty"] = self.coefficients.embeddedBoundary_ghost_penalty
        argsDict["embeddedBoundary_sdf_nodes"] = self.coefficients.embeddedBoundary_sdf_nodes
        argsDict["embeddedBoundary_sdf_q"] = self.q['embeddedBoundary_sdf']
        argsDict["embeddedBoundary_normal_q"] = self.q['embeddedBoundary_normal']
        argsDict["embeddedBoundary_u_q"] = self.q['embeddedBoundary_u']
        argsDict["embeddedBoundary_u_inner_q"] = self.q['embeddedBoundary_u_inner']
        argsDict["embeddedBoundary_u_outer_q"] = self.q['embeddedBoundary_u_outer']
        argsDict["embeddedBoundary_robin"] = self.coefficients.embeddedBoundary_robin
        argsDict["embeddedBoundary_robin_h_inner"] = self.coefficients.embeddedBoundary_robin_h_inner
        argsDict["embeddedBoundary_robin_h_outer"] = self.coefficients.embeddedBoundary_robin_h_outer
        argsDict["embeddedBoundary_robin_uInfinity_inner_q"] = self.q['embeddedBoundary_robin_uInfinity_inner']
        argsDict["embeddedBoundary_robin_uInfinity_outer_q"] = self.q['embeddedBoundary_robin_uInfinity_outer']
        argsDict["immersedBoundary"] = self.coefficients.immersedBoundary
        argsDict["immersedBoundary_penalty"] = self.coefficients.immersedBoundary_penalty
        argsDict["immersedSCIFEM_switch"] = self.coefficients.immersedSCIFEM_switch
        argsDict["immersedSCIFEM_penalty"] = self.coefficients.immersedSCIFEM_penalty
        argsDict["triplyCut_edgeFluidSide"] = int(self.coefficients.triplyCut_edgeFluidSide)
        argsDict["triplyCut_edgeBoundaryOnly"] = int(self.coefficients.triplyCut_edgeBoundaryOnly)
        argsDict["PG"] = self.coefficients.PG
        argsDict["immersedBoundary_sdf_nodes"] = self.coefficients.immersedBoundary_sdf_nodes
        argsDict["immersedBoundary_sdf_q"] = self.q['immersedBoundary_sdf']
        argsDict["immersedBoundary_normal_q"] = self.q['immersedBoundary_normal']
        argsDict["immersedBoundary_u_q"] = self.q['immersedBoundary_u']
        argsDict["x_ref"] = self.elementQuadraturePoints
        argsDict["elementBoundaryDiameter"] = self.mesh.elementBoundaryDiametersArray
        argsDict["nodeDiametersArray"] = self._nodeDiameters()
        argsDict["nElementBoundaries_owned"] = int(self.mesh.nElementBoundaries_owned)
        argsDict["elementBoundariesArray"] = self.mesh.elementBoundariesArray
        argsDict["immersedBoundary_fluxJump_q"] = self.q['immersedBoundary_fluxJump']
        argsDict["immersedBoundary_fluxJumpVector_q"] = self.q['immersedBoundary_fluxJumpVector']
        argsDict["immersedBoundary_fluxJump_element"] = self.coefficients.immersedBoundary_fluxJump_element
        argsDict["immersedBoundary_fluxJumpLift"] = int(self.coefficients.immersedBoundary_fluxJumpLift)
        argsDict["immersedBoundary_solutionJump_nodes"] = self.coefficients.immersedBoundary_solutionJump_nodes
        argsDict["isActiveDOF"] = self.isActiveDOF
        argsDict["mua"] = self.coefficients.mua
        argsDict["mub"] = self.coefficients.mub
        argsDict["jf"] = self.coefficients.jf
        argsDict["recomputeIFEMGeometry"] = int(self.recompute_ifem_geometry)
        self.recompute_ifem_geometry = False
        self.adr.calculateJacobian(argsDict)
        if self.forceStrongConditions:
            for dofN in list(self.dirichletConditionsForceDOF.DOFBoundaryConditionsDict.keys()):
                global_dofN = self.offset[0] + self.stride[0] * dofN
                for i in range(self.rowptr[global_dofN], self.rowptr[global_dofN + 1]):
                    if (self.colind[i] == global_dofN):
                        self.nzval[i] = 1.0
                    else:
                        self.nzval[i] = 0.0
        log("Jacobian ",level=10,data=jacobian)
        self.nonlinear_function_jacobian_evaluations += 1
        for global_dofN_a in np.argwhere(self.isActiveDOF==0.0):
            global_dofN = global_dofN_a[0]
            for i in range(
                    self.rowptr[global_dofN],
                    self.rowptr[global_dofN + 1]):
                if (self.colind[i] == global_dofN):
                    self.nzval[i] = 1.0
                else:
                    self.nzval[i] = 0.0

        # An element is marked active if H_s, D_s or D_f is nonzero anywhere in it. That is an
        # element-level test, so an element straddling the solid boundary claims *all* of its
        # DOFs -- including ones lying strictly inside the solid, where H_s == 0 (no bulk
        # contribution) and D_s == 0 (the Nitsche term lives on the solid boundary, not its
        # interior). Such a DOF is marked active but receives no matrix entry at all, leaving a
        # structurally zero row and a singular Jacobian. It only shows up once the mesh is fine
        # enough to put a node strictly inside the solid on an element the fluid interface also
        # cuts -- i.e. a triply-cut configuration.
        #
        # Catch them the same way genuinely inactive DOFs are handled: unit diagonal, and mark
        # them inactive so the residual is masked out there too. Inert wherever no such row
        # exists, which is every single-level-set case.
        # Tolerance, not exact equality: same rule as the buried-interface area check in
        # ADR.h (equivalent_polynomials -- "never compare a geometric fit to exact zero").
        # A DOF this row-degenerate is fed only by a moment-fit/Dirac weight evaluated at (or
        # extremely close to) a genuine geometric degeneracy -- e.g. a triple point landing
        # almost exactly on a mesh node once the mesh is refined enough -- so its diagonal
        # lands a few ULPs off zero, not bit-exact, the same way a buried sub-region's area
        # does. An exact-equality check misses that case and leaves a near-singular (not
        # exactly singular) row that a direct solve can still return a garbage correction
        # for -- observed as a stalled Newton iteration whose residual never moves, not a
        # clean failure. _diagTol is scaled to this matrix's own entries so it adapts to
        # whatever mua/mub/mesh-size combination is in use, the same way areaTol is scaled to
        # the reference triangle rather than being one fixed absolute number.
        _diagTol = 1.0e-10 * max(1.0, np.max(np.abs(self.nzval))) if len(self.nzval) else 1.0e-10
        _unsupported = []
        for _row in range(len(self.rowptr) - 1):
            if self.isActiveDOF[_row] == 0.0:
                continue
            _diag = 0.0
            for _i in range(self.rowptr[_row], self.rowptr[_row + 1]):
                if self.colind[_i] == _row:
                    _diag = self.nzval[_i]
            if abs(_diag) < _diagTol:
                _unsupported.append(_row)
        for _row in _unsupported:
            self.isActiveDOF[_row] = 0.0
            for _i in range(self.rowptr[_row], self.rowptr[_row + 1]):
                self.nzval[_i] = 1.0 if self.colind[_i] == _row else 0.0
        if _unsupported:
            log("ADR: pinned %d unsupported DOF(s) with no Jacobian contribution "
                "(active element, but inside the embedded solid)" % len(_unsupported), level=4)
        return jacobian
    def invalidateIFEMGeometry(self):
        """
        Call whenever the embedded/immersed interface geometry (sdf) changes -
        e.g. mesh adaptation, or a new time step for a moving interface - so
        the C++ layer recomputes and refreshes its per-element equivalent-
        polynomial/IFEM cache on the next residual/Jacobian call instead of
        reusing stale cut-cell data.
        """
        self.recompute_ifem_geometry = True
    def calculateElementQuadrature(self):
        """
        Calculate the physical location and weights of the quadrature rules
        and the shape information at the quadrature points.

        This function should be called only when the mesh changes.
        """
        self.u[0].femSpace.elementMaps.getValues(self.elementQuadraturePoints,
                                                 self.q['x'])
        self.u[0].femSpace.elementMaps.getBasisValuesRef(self.elementQuadraturePoints)
        self.u[0].femSpace.elementMaps.getBasisGradientValuesRef(self.elementQuadraturePoints)
        self.u[0].femSpace.getBasisValuesRef(self.elementQuadraturePoints)
        self.u[0].femSpace.getBasisGradientValuesRef(self.elementQuadraturePoints)
        self.coefficients.initializeElementQuadrature(self.timeIntegration.t,self.q)
        if self.stabilization is not None:
            self.stabilization.initializeElementQuadrature(self.mesh,self.timeIntegration.t,self.q)
            self.stabilization.initializeTimeIntegration(self.timeIntegration)
        if self.shockCapturing is not None:
            self.shockCapturing.initializeElementQuadrature(self.mesh,self.timeIntegration.t,self.q)
        self.invalidateIFEMGeometry()
    def archiveFiniteElementSolutions(self,archive,t,tCount,initialPhase=False,writeVectors=True,
                                      meshChanged=False,femSpaceWritten={},writeVelocityPostProcessor=True):
        OneLevelTransport.archiveFiniteElementSolutions(self,archive,t,tCount,
                                                        initialPhase=initialPhase,
                                                        writeVectors=writeVectors,
                                                        meshChanged=meshChanged,
                                                        femSpaceWritten=femSpaceWritten,
                                                        writeVelocityPostProcessor=writeVelocityPostProcessor)
        # Append the level sets so ParaView sees them as node-centred scalars on the
        # same grid; the zero contour of each is the corresponding interface.
        for lsFunction in getattr(self,'levelSetFunctions',[]):
            self.u[0].femSpace.writeFunctionXdmf(archive,lsFunction,tCount)

    def calculateElementBoundaryQuadrature(self):
        pass
    def calculateExteriorElementBoundaryQuadrature(self):
        self.u[0].femSpace.elementMaps.getBasisValuesTraceRef(self.elementBoundaryQuadraturePoints)
        self.u[0].femSpace.elementMaps.getBasisGradientValuesTraceRef(self.elementBoundaryQuadraturePoints)
        self.u[0].femSpace.getBasisValuesTraceRef(self.elementBoundaryQuadraturePoints)
        self.u[0].femSpace.getBasisGradientValuesTraceRef(self.elementBoundaryQuadraturePoints)
        self.u[0].femSpace.elementMaps.getValuesGlobalExteriorTrace(self.elementBoundaryQuadraturePoints,
                                                                    self.ebqe['x'])
        self.fluxBoundaryConditionsObjectsDict = dict([(cj,FluxBoundaryConditions(self.mesh,
                                                                                  self.nElementBoundaryQuadraturePoints_elementBoundary,
                                                                                  self.ebqe[('x')],
                                                                                  self.advectiveFluxBoundaryConditionsSetterDict[cj],
                                                                                  self.diffusiveFluxBoundaryConditionsSetterDictDict[cj]))
                                                       for cj in self.advectiveFluxBoundaryConditionsSetterDict.keys()])
        self.coefficients.initializeGlobalExteriorElementBoundaryQuadrature(self.timeIntegration.t,self.ebqe)
    def estimate_mt(self):
        pass
    def calculateAuxiliaryQuantitiesAfterStep(self):
        log("L2 error = [{0}]".format(" ".join("%.16e" % e for e in np.atleast_1d(self.L2_error**0.5))),level=3)
        log("Linfty error = [{0}]".format(" ".join("%.16e" % e for e in np.atleast_1d(self.Linfty_error))),level=3)
        if getattr(self.coefficients, 'hasExactGradient', False):
            # broken H1 norm and seminorm of the error, gradient taken on each element and each phase:
            # |e|_1,h = (sum_K sum_phases ||grad e||^2)^(1/2), ||e||_1,h = (||e||_L2^2 + |e|_1,h^2)^(1/2)
            log("H1 error = [{0}]".format(" ".join("%.16e" % e for e in np.atleast_1d((self.L2_error + self.H1_error)**0.5))),level=3)
            log("H1 seminorm error = [{0}]".format(" ".join("%.16e" % e for e in np.atleast_1d(self.H1_error**0.5))),level=3)
        pass
    def calculateSolutionAtQuadrature(self):
        pass
