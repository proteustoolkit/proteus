"""A steady Taylor-Hood Navier-Stokes problem for the velocity post-processors (C10, BDM2).

Unknowns ``[p, v_0, ..., v_{d-1}]`` (the pressure first: component 0 is the continuity equation, the one a conservative
flux is post-processed for), P1 pressure and P2 velocity, on the unit square or cube, strong Dirichlet conditions on every
face, steady. The weak form is the one the ymf ADR path solves: momentum ``div(v_i v) - nu laplace(v_i) + d_i p = F_i`` with
the conservative convective term, continuity ``div(v) = 0``.

Two exact solutions (:func:`exact`), both divergence free and zero on the boundary, so that the discrete boundary flux is
exactly zero and the system is consistent (the pressure is determined up to a constant, solved through the null space):

* ``stream``: 2D, ``v = (psi_y, -psi_x)``, ``psi = sin^2(pi x) sin^2(pi y) / pi``, ``p = cos(pi x) cos(pi y)``;
* ``curl``: 3D, ``v = curl(phi (1, 1, 1))``, ``phi = sin^2(pi x) sin^2(pi y) sin^2(pi z) / pi``,
  ``p = cos(pi x) cos(pi y) cos(pi z)``.

``F`` is evaluated from the exact solution by sympy.
"""
import numpy as np

from proteus import (FemTools, LinearAlgebraTools, LinearSolvers, NonlinearSolvers, NumericalFlux, Quadrature,
                     TimeIntegration, defaults)
from proteus.TransportCoefficients import TC_base
from proteus.csparsity import CSR_INDEX_DTYPE


def exact(nd, nu):
    """``(v, p, F)``: sympy expressions of the exact velocity (a list), pressure and the forcing, and the symbols."""
    import sympy as sp
    X = sp.symbols("x y z")[:nd]
    pi = sp.pi
    if nd == 2:
        psi = sp.sin(pi * X[0]) ** 2 * sp.sin(pi * X[1]) ** 2 / pi
        v = [sp.diff(psi, X[1]), -sp.diff(psi, X[0])]
        p = sp.cos(pi * X[0]) * sp.cos(pi * X[1])
    else:
        phi = sp.sin(pi * X[0]) ** 2 * sp.sin(pi * X[1]) ** 2 * sp.sin(pi * X[2]) ** 2 / pi
        g = [sp.diff(phi, x) for x in X]
        v = [g[1] - g[2], g[2] - g[0], g[0] - g[1]]   # grad(phi) x (1, 1, 1)
        p = sp.cos(pi * X[0]) * sp.cos(pi * X[1]) * sp.cos(pi * X[2])
    assert sp.simplify(sum(sp.diff(v[i], X[i]) for i in range(nd))) == 0
    F = [sum(v[j] * sp.diff(v[i], X[j]) for j in range(nd)) - nu * sum(sp.diff(v[i], x, 2) for x in X)
         + sp.diff(p, X[i]) for i in range(nd)]
    return v, p, F, X


class Exact(object):
    """The exact solution and forcing as numpy functions of points ``x[..., 3]``."""

    def __init__(self, nd, nu):
        import sympy as sp
        self.nd, self.nu = nd, nu
        v, p, F, X = exact(nd, nu)
        self._v = [sp.lambdify(X, e, "numpy") for e in v]
        self._p = sp.lambdify(X, p, "numpy")
        self._F = [sp.lambdify(X, e, "numpy") for e in F]
        self._grad = [[sp.lambdify(X, sp.diff(v[i], x), "numpy") for x in X] for i in range(nd)]

    def _args(self, x):
        x = np.asarray(x)
        return [x[..., k] for k in range(self.nd)]

    def v(self, i, x):
        return self._v[i](*self._args(x)) + 0.0 * np.asarray(x)[..., 0]

    def p(self, x):
        return self._p(*self._args(x)) + 0.0 * np.asarray(x)[..., 0]

    def F(self, i, x):
        return self._F[i](*self._args(x)) + 0.0 * np.asarray(x)[..., 0]

    def gradv(self, i, j, x):
        """d v_i / d x_j."""
        return self._grad[i][j](*self._args(x)) + 0.0 * np.asarray(x)[..., 0]


class TaylorHoodCoefficients(TC_base):
    """Steady incompressible Navier-Stokes, unknowns (p, v_0, ..., v_{d-1}), forcing F (a function of x), density 1."""

    def __init__(self, nd, nu, forcing):
        self.nd, self.nu, self.forcing = nd, nu, forcing
        velocity = list(range(1, nd + 1))
        advection = {0: {j: 'linear' for j in velocity}}
        advection.update({i: {j: 'nonlinear' for j in velocity} for i in velocity})
        TC_base.__init__(self, nd + 1, mass={}, advection=advection,
                         diffusion={i: {i: {i: 'constant'}} for i in velocity},
                         potential={i: {i: 'u'} for i in velocity},
                         reaction={i: {i: 'constant'} for i in velocity},
                         hamiltonian={i: {0: 'linear'} for i in velocity},
                         variableNames=['p'] + ['v%d' % k for k in range(nd)],
                         sparseDiffusionTensors={(i, i): (np.arange(nd + 1, dtype=CSR_INDEX_DTYPE),
                                                          np.arange(nd, dtype=CSR_INDEX_DTYPE))
                                                 for i in velocity})
        self.vectorComponents = velocity
        self.nullSpace = "ConstantComponentsNullSpace"
        self.nullSpaceComponents = [0]

    def evaluate(self, t, c):
        nd, nu = self.nd, self.nu
        v = [c[('u', i)] for i in range(1, nd + 1)]
        for k in range(nd):
            c[('f', 0)][..., k] = v[k]
            c[('df', 0, k + 1)][..., k] = 1.0
        for i in range(1, nd + 1):
            c[('f', i)][...] = 0.0
            for j in range(1, nd + 1):
                c[('df', i, j)][...] = 0.0
            for k in range(nd):
                c[('f', i)][..., k] = v[i - 1] * v[k]
                c[('df', i, i)][..., k] += v[k]
                c[('df', i, k + 1)][..., k] += v[i - 1]
            c[('a', i, i)][...] = 0.0
            for k in range(nd):
                c[('a', i, i)][..., k] = nu            # diagonal of the sparse (diagonal) tensor
            c[('r', i)][...] = -self.forcing(i - 1, c['x'])
            c[('H', i)][...] = c[('grad(u)', 0)][..., i - 1]
            c[('dH', i, 0)][..., :] = 0.0
            c[('dH', i, 0)][..., i - 1] = 1.0


def build(nd, cells, nu=0.1, quadrature=None, flux=None, velocity_order=2):
    """``(p, n, exact)``: the physics and numerics modules of the problem on ``cells`` cells per side (``velocity_order`` 1
    gives an equal-order pair, which the BDM2 post-processor refuses)."""
    ex = Exact(nd, nu)
    p = defaults.Physics_base(nd=nd, name="th_ns")
    p.domain = None
    p.L = (1.0, 1.0, 1.0)
    p.x0 = (0.0, 0.0, 0.0)
    p.coefficients = TaylorHoodCoefficients(nd, nu, ex.F)
    tol = 1e-8

    def on_boundary(x):
        return any(abs(x[k]) < tol or abs(x[k] - 1.0) < tol for k in range(nd))

    def zero(x, flag):
        return (lambda x, t: 0.0) if on_boundary(x) else None

    p.dirichletConditions = {0: lambda x, flag: None}
    p.dirichletConditions.update({i: zero for i in range(1, nd + 1)})
    p.advectiveFluxBoundaryConditions = {}
    p.diffusiveFluxBoundaryConditions = {0: {}}
    p.diffusiveFluxBoundaryConditions.update({i: {i: (lambda x, flag: None)} for i in range(1, nd + 1)})
    p.fluxBoundaryConditions = {i: 'outFlow' for i in range(nd + 1)}

    class Zero(object):
        def uOfXT(self, x, t):
            return 0.0 * np.asarray(x)[..., 0]

    p.initialConditions = {i: Zero() for i in range(nd + 1)}
    p.analyticalSolution = {}

    n = defaults.Numerics_base()
    n.femSpaces = {0: FemTools.C0_AffineLinearOnSimplexWithNodalBasis}
    n.femSpaces.update({i: (FemTools.C0_AffineQuadraticOnSimplexWithNodalBasis if velocity_order == 2
                            else FemTools.C0_AffineLinearOnSimplexWithNodalBasis) for i in range(1, nd + 1)})
    q = quadrature or (6 if nd == 2 else 5)
    n.elementQuadrature = Quadrature.SimplexGaussQuadrature(nd, q)
    n.elementBoundaryQuadrature = Quadrature.SimplexGaussQuadrature(nd - 1, q)
    n.nnx = n.nny = cells + 1
    if nd == 3:
        n.nnz = cells + 1
    n.nLevels = 1
    n.timeIntegration = TimeIntegration.NoIntegration
    n.multilevelNonlinearSolver = NonlinearSolvers.Newton
    n.levelNonlinearSolver = NonlinearSolvers.Newton
    n.fullNewtonFlag = True
    n.maxNonlinearIts = 25
    n.maxLineSearches = 0
    n.tolFac = 0.0
    n.nl_atol_res = 1e-10
    n.matrix = LinearAlgebraTools.SparseMatrix
    n.multilevelLinearSolver = n.levelLinearSolver = LinearSolvers.KSP_petsc4py
    n.linearSmoother = None
    n.linear_solver_options_prefix = "th_"
    n.linTolFac = 0.0
    n.l_atol_res = 1e-14
    # a direct solve with the constant pressure in the null space (MUMPS detects the null pivot)
    n.petscOptions = {"ksp_type": "gmres", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
                      "mat_mumps_icntl_24": "1", "ksp_rtol": "1e-14", "ksp_atol": "1e-14", "ksp_max_it": "50"}
    n.numericalFluxType = NumericalFlux.StrongDirichletFactory(p.fluxBoundaryConditions, keepDOFs=True)
    if flux is not None:
        n.conservativeFlux = {0: flux}
    return p, n, ex
