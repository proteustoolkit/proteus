#!/usr/bin/env python
"""Wall-function boundary values on one rank's subdomain; run by test_wall_function_exchange.py, serially and under mpiexec.

The y+ point of a wall point can lie in an element owned by another rank. WallFunctions samples the velocity (and kappa) there
through an owner exchange at the start of each residual. The fields are linear (P1 interpolates them exactly) so the sampled
values are known: the boundary values are compared with those of a reference wall function that is given the exact field.
NOEXCHANGE=1 switches the exchange off, as a control (the old rank-local lookup). Writes result_r<rank>.json in OUT.
"""
import json
import os
from types import SimpleNamespace

from proteus import Comm
comm = Comm.init()

import numpy as np
from proteus import BoundaryConditions as bc
from proteus import FemTools, MeshTools

out = os.environ.get("OUT", ".")
rank = comm.rank()
Y = 0.8
mesh = MeshTools.TriangularMesh()
mesh.generateTriangularMeshFromRectangularGrid(11, 11, 1.0, 1.0)
mesh.partitionMesh(nLayersOfOverlap=1, parallelPartitioningType=MeshTools.MeshParallelPartitioningTypes.element)
sub = mesh.subdomainMesh
space = FemTools.C0_AffineLinearOnSimplexWithNodalBasis(sub, 2)


def fu(x): return 1.0 + 2.0 * x[..., 0] + 3.0 * x[..., 1]
def fv(x): return -0.5 + x[..., 0] - x[..., 1]
def fk(x): return 0.1 + 0.2 * x[..., 0] + 0.05 * x[..., 1]


def func(f):
    u = FemTools.FiniteElementFunction(space)
    u.projectFromInterpolationConditions(f(space.interpolationPoints))
    return u


def model(fields):
    """A stand-in transport model whose iterate is a scale factor: setUnknowns(c) sets every dof to c times its base value, so a
    wall value sampled before the residual stores the iterate is of the previous one."""
    base = [f.dof.copy() for f in fields]

    def setUnknowns(c):
        for f, b in zip(fields, base):
            f.dof[:] = c * b
    ti = SimpleNamespace(t=1.0, u=None)
    ti.calculateU = lambda c: setattr(ti, "u", c)
    lm = SimpleNamespace(u=dict(enumerate(fields)), mesh=sub, nSpace_global=2, timeIntegration=ti, setUnknowns=setUnknowns,
                         coefficients=SimpleNamespace(Closure_0_model=None, Closure_1_model=None),
                         getResidual=lambda u, r: (ti.calculateU(u), setUnknowns(ti.u)))   # the real residuals store the iterate first
    return SimpleNamespace(levelModelList=[lm])


flow = model([func(fk), func(fu), func(fv)])    # u[0] = kappa, u[1], u[2] = velocity
kap = model([func(fk)])
# the dissipation model: no wall function of its own; its residual (kernels/Dissipation.py) starts with the exchange, and it
# finds the wall function of the flow model by the velocity dofs it reads
dis = model([func(fk)])
dis.levelModelList[0].coefficients = SimpleNamespace(Closure_0_model=None, Closure_1_model=None,
                                                     velocity_dof_u=flow.levelModelList[0].u[1].dof)
dis.levelModelList[0].getResidual = lambda u, r: bc.exchangeWallValues(dis.levelModelList[0])
Yplus, U0 = 30.0, [1.0, 0.0, 0.0]
kw = bc.kWall(Y=Y, Yplus=Yplus, nu=1e-6)
wall = bc.WallFunctions(turbModel='ke', kWall=kw, Y=Y, Yplus=Yplus, U0=U0, nu=1e-6)
wall.attachModel(flow, None)
kw.attachModel(kap, None)
if os.environ.get("NOEXCHANGE"):
    wall._parallel = kw._parallel = False

# reference: the same wall function given the exact field at the y+ point of the wall (the wall x = 1, outward normal (1,0))
kwr = bc.kWall(Y=Y, Yplus=Yplus, nu=1e-6)
ref = bc.WallFunctions(turbModel='ke', kWall=kwr, Y=Y, Yplus=Yplus, U0=U0, nu=1e-6)
ref.model = object()
n = np.array([1.0, 0.0])


def yplus(x):
    return np.array([x[0] - Y, x[1], 0.0])


SV, SK = 2.0, 3.0    # the iterates of the flow and kappa residuals below
ref.extractVelocity = lambda x, t, nn: (SV * fu(yplus(x)), SV * fv(yplus(x)), 0.0)
kwr.getKappa = lambda x, t, xi, el, rk: abs(SK * fk(yplus(x)))

X = np.asarray(sub.nodeArray)
pts = [np.array([1.0, float(y), 0.0]) for y in sorted(set(X[np.abs(X[:, 0] - 1.0) < 1e-12][:, 1])) if 1e-9 < y < 1.0 - 1e-9]
for x in pts:
    wall.get_u_dirichlet(x, 0.0, n)          # t = 0: the points are registered
if os.environ.get("UNRESOLVED"):
    # a wall point outside the mesh of every rank (a wall point and normal that do not belong to the domain): the exchange refuses
    # on every rank, naming it, instead of falling back to a lookup that cannot find it
    wall.get_u_dirichlet(np.array([7.0, 7.0, 0.0]), 0.0, np.array([1.0, 0.0]))
    msg = None
    try:
        if comm.size() == 1:
            wall.get_u_dirichlet(np.array([7.0, 7.0, 0.0]), 1.0, np.array([1.0, 0.0]))   # serial: the lookup itself refuses
        else:
            flow.levelModelList[0].getResidual(SV, None)
    except RuntimeError as e:
        msg = str(e)
    json.dump({"rank": rank, "size": comm.size(), "refused": msg}, open(os.path.join(out, "result_r%d.json" % rank), "w"))
    raise SystemExit(0)
flow.levelModelList[0].getResidual(SV, None)   # collective: the exchange, when on
kap.levelModelList[0].getResidual(SK, None)

# The dissipation residual: kappa has moved since the kappa residual (SK -> SK2, as the dofs of the converged model are in a
# serial run when the dissipation model solves); the dissipation wall value is of the current kappa, not of the last residual's
SK2 = 5.0
kap.levelModelList[0].setUnknowns(SK2)
if not os.environ.get("NODISEXCHANGE"):
    dis.levelModelList[0].getResidual(None, None)  # collective
kwr.getKappa = lambda x, t, xi, el, rk: abs(SK2 * fk(yplus(x)))
err = {"u": 0.0, "v": 0.0, "k": 0.0, "eps": 0.0}
t = 1.0
for x in pts:
    err["u"] = max(err["u"], abs(wall.get_u_dirichlet(x, t, n) - ref.get_u_dirichlet(x, t, n)))
    err["v"] = max(err["v"], abs(wall.get_v_dirichlet(x, t, n) - ref.get_v_dirichlet(x, t, n)))
    err["k"] = max(err["k"], abs(wall.get_k_dirichlet(x, t, n) - ref.get_k_dirichlet(x, t, n)))
    err["eps"] = max(err["eps"], abs(wall.get_dissipation_dirichlet(x, t, n) - ref.get_dissipation_dirichlet(x, t, n)))
nmiss = sum(1 for x in pts if wall.findElementContainingCoords(yplus(x))[1] is None)
json.dump({"rank": rank, "size": comm.size(), "nPoints": len(pts), "nLocalMiss": nmiss, "err": err},
          open(os.path.join(out, "result_r%d.json" % rank), "w"))
