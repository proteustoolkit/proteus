"""Helper of test_adr_boundary_part.py: Poisson with u = cos(pi x) cos(pi y) on part of the side x = 0, solved serially
or under mpiexec, by the hand-written 1.x objects (MODE=1x) or by ``ADRProblem`` from plain data (MODE=adr), so the two
are compared in one process. Prints one ``RESULT {json}`` line: the L2 error on each CELLS (comma-separated)."""
import json
import os

import numpy

from proteus import (Comm, FemTools, LinearAlgebraTools, LinearSolvers, NonlinearSolvers, Norms, NumericalSolution,
                     Quadrature, TimeIntegration, ADRProblem, default_s, defaults, runtime)
from proteus.TransportCoefficients import PoissonEquationCoefficients

PART = "(abs(x) <= tol and 0.25 - y <= tol and y - 0.75 <= tol)"
EXACT = "numpy.cos(numpy.pi*x)*numpy.cos(numpy.pi*y)"
LOAD = "2.0*numpy.pi**2*numpy.cos(numpy.pi*x)*numpy.cos(numpy.pi*y)"


class Exact:
    def uOfX(self, x):
        return numpy.cos(numpy.pi * x[0]) * numpy.cos(numpy.pi * x[1])

    def uOfXT(self, x, t):
        return self.uOfX(x)


class Zero:
    def uOfXT(self, x, t):
        return 0.0


def problem(natural=True, part=True):
    """The problem as ``ymf.symbolic.adr_problem`` states it for the spec in the tests (plain data, by hand)."""
    dirichlet = {"component": "u", "region": "all_boundaries", "where": None, "value": "numpy.cos(numpy.pi*y)"}
    neumann = {"component": "u", "region": "all_boundaries", "where": None, "value": "0.0"}
    if part:
        dirichlet["part"] = PART
        neumann["excluding"] = [PART]
    return {
        "adr": {"dim": 2, "components": ["u"],
                "equations": [{"component": "u",
                               "diffusion": {"u": {"rowptr": [0, 1, 2], "colind": [0, 1], "a": ["1.0", "1.0"],
                                                   "da": {}, "depends_on": {}}},
                               "reaction": {"r": "-(%s)" % LOAD, "dr": {}, "depends_on": {}}}]},
        "domain": {"lower": [0.0, 0.0], "upper": [1.0, 1.0]},
        "dirichlet": [dirichlet], "neumann": [neumann] if natural else [], "exact": {"u": EXACT},
    }


def one_x(cells, order, model=False):
    """The hand-written 1.x setup: getDBC on the part, the natural condition (None) elsewhere, no ADRProblem."""
    p = defaults.Physics_base(nd=2, name="ref1x")
    p.domain = None
    p.L = (1.0, 1.0, 1.0)
    p.x0 = (0.0, 0.0, 0.0)
    ident = numpy.eye(2).flat[:]
    f = lambda x: 2 * numpy.pi ** 2 * numpy.cos(numpy.pi * x[0]) * numpy.cos(numpy.pi * x[1])
    p.coefficients = PoissonEquationCoefficients({0: lambda x: ident}, {0: f}, nc=1, nd=2)
    p.coefficients.sd = True

    def getDBC(x, flag):
        if flag != 0 and abs(x[0]) <= 1e-8 and 0.25 - x[1] <= 1e-8 and x[1] - 0.75 <= 1e-8:
            return lambda x, t: numpy.cos(numpy.pi * x[1])

    p.dirichletConditions = {0: getDBC}
    p.diffusiveFluxBoundaryConditions = {0: {0: lambda x, flag: None}}
    p.advectiveFluxBoundaryConditions = {0: lambda x, flag: None}
    p.fluxBoundaryConditions = {0: 'noFlow'}
    p.initialConditions = {0: Zero()}
    p.analyticalSolution = {0: Exact()}
    n = defaults.Numerics_base()
    n.femSpaces = {0: {1: FemTools.C0_AffineLinearOnSimplexWithNodalBasis,
                       2: FemTools.C0_AffineQuadraticOnSimplexWithNodalBasis}[order]}
    q = 2 * order + 2
    n.elementQuadrature = Quadrature.SimplexGaussQuadrature(2, q)
    n.elementBoundaryQuadrature = Quadrature.SimplexGaussQuadrature(1, q)
    n.nnx = n.nny = cells + 1
    n.nLevels = 1
    n.timeIntegration = TimeIntegration.NoIntegration
    n.multilevelNonlinearSolver = n.levelNonlinearSolver = NonlinearSolvers.Newton
    n.fullNewtonFlag = True
    n.maxNonlinearIts = 25
    n.maxLineSearches = 0
    n.tolFac = 0.0
    n.nl_atol_res = 1e-12
    n.matrix = LinearAlgebraTools.SparseMatrix
    n.multilevelLinearSolver = n.levelLinearSolver = LinearSolvers.LU
    so = defaults.System_base(name="ref1x", pnList=[(p, n)], sList=[default_s])
    so.tnList = [0.0, 1.0]
    ns = NumericalSolution.NS_base(so, [p], [n], so.sList, runtime.RunOptions())
    ns.calculateSolution("ref1x")
    level = ns.modelList[0].levelModelList[-1]
    if model:
        return level
    qd = level.q
    owned = level.mesh.nElements_owned
    return Norms.L2errorSFEMvsAF(Exact(), qd['x'][:owned], qd[('dV_u', 0)][:owned], qd[('u', 0)][:owned], 1.0)


def main():
    mode, order = os.environ.get("MODE", "adr"), int(os.environ.get("ORDER", "1"))
    kind = os.environ.get("KIND", "part+natural")
    out = {}
    for cells in (int(c) for c in os.environ.get("CELLS", "10,20,40").split(",")):
        if mode == "1x":
            runtime.start(log=None)
            out[cells] = float(one_x(cells, order))
        else:
            p = problem(natural=kind != "part", part=kind != "whole")
            out[cells] = float(ADRProblem.run(p, {"u": ("CG", order)}, cells, tolerance=1e-12)[2]["u"])
    comm = Comm.get()
    if comm.rank() == 0:
        print("RESULT " + json.dumps({"mode": mode, "order": order, "kind": kind, "ranks": comm.size(),
                                      "l2": out}), flush=True)


if __name__ == "__main__":
    main()
