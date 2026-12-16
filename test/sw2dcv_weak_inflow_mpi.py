#!/usr/bin/env python
"""SW2DCV / GN_SW2DCV: a bore entering a channel through a face that gives the state, imposed strongly or weakly (C0 round 25).

A flat channel LX x WY (walls on y = 0 and y = WY), still water of depth H0 = 1, and on the left face the state behind a bore that
moves into it: h_b = 1.3, u_b from the Rankine-Hugoniot jump condition (the data is *compatible*: the bore is the exact solution of
the initial boundary value problem, shock at x = s t, until it reaches the right end, which is open). So the strong and the weak
face have the same exact answer, and the weak one must tend to the strong one as he -> 0. The weak face is the ghost-state flux of
``SW2DCV.h:weakDirichletFlux`` (a Rusanov flux against the datum added to the natural row), the strong one replaces the rows.

Environment: MODEL (sw | gn), KIND (strong | weak | bare: a bare function in a declared setter | stage: only h given, weak | none: no
condition at all, a plain setter | partial: only the x momentum weak, refused), OPEN_EQ (0: GN open rows without the ghost-state flux), REST (1: the datum is the still water, nothing moves
from the data), HB (the bore height behind the front, default 1.3), HE, TF, WY, LX. Rank 0 leaves u.csv (the owned nodes sorted by x, y: x, y, every component, ML) and prints ``RESULT {json}``: the L1 errors
of h and hu against the bore (ML weighted, per unit area), the mass gained against the exact inflow h_b u_b WY TF, and the extrema.
"""
import json
import os
import shutil
import sys
import runpy

import numpy as np
from proteus import Comm
import rank_staging

MODEL = os.environ.get("MODEL", "sw")
KIND = os.environ.get("KIND", "weak")
HE = float(os.environ.get("HE", "0.5"))
TF = float(os.environ.get("TF", "2.0"))
LX = float(os.environ.get("LX", "20.0"))
WY = float(os.environ.get("WY", "2.0"))
REST = os.environ.get("REST", "0") == "1"
HB, H0, G = (1.0 if REST else float(os.environ.get("HB", "1.3"))), 1.0, 9.81
UB = (HB - H0) * np.sqrt(G * (HB + H0) / (2.0 * HB * H0))   # u_b behind a bore into still water of depth H0
SHOCK = HB * UB / (HB - H0) if HB > H0 else 0.0

_deck = '''
from proteus.kernels import (SW2DCV, GN_SW2DCV)
from proteus.Domain import RectangularDomain, PlanarStraightLineGraphDomain
import numpy as np
from proteus import (Domain, Context)
import proteus.SWFlow.SWFlowProblem as SWFlowProblem
from proteus import BoundaryKinds as kbk

opts = Context.Options([
    ('sw_model', 0, "sw_model = {0,1} for {SWEs,DSWEs}"),
    ("final_time", %(TF)r, ""),
    ("dt_output", %(TF)r, ""),
    ("cfl", 0.25, ""),
    ("he", 0.5, ""),
])
L = (%(LX)r, %(WY)r)
rectangle = RectangularDomain(L=L)
rectangle.writePoly("channel")
domain = PlanarStraightLineGraphDomain(fileprefix="channel")
domain.MeshOptions.triangleOptions = "pAq30Dena%%f" %% (0.5 * opts.he**2,)

def bathymetry_function(X):
    return X[0] * 0.

class h0(object):
    def uOfXT(self, X, t):
        return %(H0)r
class zero(object):
    def uOfXT(self, X, t):
        return 0.
class heta0(object):
    def uOfXT(self, X, t):
        return %(H0)r**2

KIND = %(KIND)r
UB, HB = %(UB)r, %(HB)r
wrap = {'strong': kbk.strong, 'weak': kbk.weak, 'stage': kbk.weak}

def datum(value, name):
    g = lambda x, t: value
    def setter(x, flag):
        if x[0] > 1.0e-8 or KIND == 'none':
            return None
        if KIND == 'stage' and name != 'water_height':
            return None
        if KIND == 'partial' and name != 'x_mom':
            return None
        return g if KIND == 'bare' else wrap.get(KIND, kbk.weak)(g)
    return setter if KIND == 'none' else kbk.declare(setter)

boundaryConditions = {'water_height': datum(HB, 'water_height'),
                      'x_mom': datum(HB * UB, 'x_mom'),
                      'y_mom': datum(0.0, 'y_mom'),
                      'h_times_eta': datum(HB**2, 'h_times_eta'),
                      'h_times_w': datum(0.0, 'h_times_w'),
                      'h_times_beta': datum(0.0, 'h_times_beta')}
boundaryConditions['walls'] = lambda X: (X[1] < 1.0e-8) | (X[1] > %(WY)r - 1.0e-8)

outputStepping = SWFlowProblem.OutputStepping(opts.final_time, dt_output=opts.dt_output)
initialConditions = {'water_height': h0(), 'x_mom': zero(), 'y_mom': zero(), 'h_times_eta': heta0(), 'h_times_w': zero(),
                     'h_times_beta': zero()}
mySWFlowProblem = SWFlowProblem.SWFlowProblem(sw_model=opts.sw_model, cfl=opts.cfl, outputStepping=outputStepping,
                                              structured=False, he=opts.he, nnx=None, nny=None, domain=domain,
                                              initialConditions=initialConditions, boundaryConditions=boundaryConditions,
                                              reflectingBCs=False, bathymetry=bathymetry_function)
mySWFlowProblem.swe_parameters['LUMPED_MASS_MATRIX'] = 1
mySWFlowProblem.GN_swe_parameters['LUMPED_MASS_MATRIX'] = 1
''' % dict(TF=TF, LX=LX, WY=WY, H0=H0, KIND=KIND, UB=UB, HB=HB)
rank_staging.write("channel_deck.py", _deck)
rank_staging.write("__init__.py", "")

from proteus import MeshTools as MT
_partition = MT.Mesh.partitionMesh


def partitionMesh(self, nLayersOfOverlap=1, parallelPartitioningType=MT.MeshParallelPartitioningTypes.node,
                  nodeOwners=None, elementOwners=None, nodeWeights=None):
    # a slanted cut across the channel, which the graph partitioner would not reproduce from run to run
    if (nodeOwners is None and Comm.get().size() > 1
            and parallelPartitioningType == MT.MeshParallelPartitioningTypes.node):
        slant = self.nodeArray[:, 0] + 0.37 * self.nodeArray[:, 1]
        if Comm.get().size() == 2:
            nodeOwners = (slant >= 0.4 * LX).astype(np.intc)
        else:   # equal slanted strips, the first of them holding the weak face
            nodeOwners = np.minimum(Comm.get().size() - 1, (Comm.get().size() * slant / (LX + 0.37 * WY)).astype(np.intc)).astype(np.intc)
    return _partition(self, nLayersOfOverlap=nLayersOfOverlap, parallelPartitioningType=parallelPartitioningType,
                      nodeOwners=nodeOwners, elementOwners=elementOwners, nodeWeights=nodeWeights)


MT.Mesh.partitionMesh = partitionMesh

# OPEN_EQ=0: the plain natural row at the open boundaries of the GN model (before round 29); default: the ghost-state row
if os.environ.get("OPEN_EQ") is not None:
    from proteus.kernels import GN_SW2DCV as _GNK
    _gn_init = _GNK.Coefficients.__init__

    def _gn_coefficients_init(self, *a, **k):
        k["open_equilibrium"] = os.environ["OPEN_EQ"] != "0"
        _gn_init(self, *a, **k)
    _GNK.Coefficients.__init__ = _gn_coefficients_init

from proteus import NumericalSolution as NS
_init = NS.NS_base.__init__


def init(self, so, pList, nList, *args, **kwargs):
    for n in nList:
        n.nl_atol_res, n.l_atol_res, n.l_rtol_res, n.linTolFac, n.tolFac = 1.0e-13, 1.0e-15, 0.0, 0.0, 0.0
    return _init(self, so, pList, nList, *args, **kwargs)


NS.NS_base.__init__ = init
_calc = NS.NS_base.calculateSolution


def calc(self, *a, **k):
    m = self.modelList[0].levelModelList[-1]
    r = _calc(self, *a, **k)
    nOwned = m.mesh.nNodes_owned
    X = m.mesh.nodeArray[:nOwned]
    w = m.ML[:nOwned]
    v0 = H0 * LX * WY
    h, hu = m.u[0].dof[:nOwned], m.u[1].dof[:nOwned]
    behind = X[:, 0] < SHOCK * TF
    h_ex = np.where(behind, HB, H0)
    hu_ex = np.where(behind, HB * UB, 0.0)
    area = Comm.get().globalSum(float(w.sum()))
    eh = Comm.get().globalSum(float(np.dot(w, np.abs(h - h_ex)))) / area
    ehu = Comm.get().globalSum(float(np.dot(w, np.abs(hu - hu_ex)))) / area
    gain = Comm.get().globalSum(float(np.dot(w, h))) - v0
    exact_gain = HB * UB * WY * TF or 1.0
    comm = Comm.get().comm.tompi4py()
    cols = [X[:, :2]] + [m.u[i].dof[:nOwned, None] for i in range(m.nc)] + [w[:, None]]
    gathered = comm.gather(np.hstack(cols), root=0)
    hmax = Comm.get().globalMax(float(h.max()))
    hmin = Comm.get().globalMin(float(h.min()))
    nWeak = Comm.get().globalSum(int((m.weak_dof[:nOwned] > 0.5).sum())) if hasattr(m, "weak_dof") else -1
    nWall = Comm.get().globalSum(int((m.wall_dof[:nOwned] > 0.5).sum())) if hasattr(m, "wall_dof") else -1
    nStage = Comm.get().globalSum(int(((m.tailwater_dof[:nOwned] > 0.5)).sum())) if hasattr(m, "tailwater_dof") else -1
    nStrong = Comm.get().globalSum(sum(len(rows.DOFBoundaryConditionsDict) for rows in m.dirichletConditionsForceDOF.values()))
    if comm.rank == 0:
        a = np.vstack(gathered)
        np.savetxt("u.csv", a[np.lexsort((a[:, 1], a[:, 0]))], delimiter=",", header="x,y,components,ML")
        print("RESULT " + json.dumps(dict(model=MODEL, kind=KIND, he=HE, ranks=comm.size, errH=eh, errHu=ehu, gain=gain, exactGain=exact_gain,
                                          massRelErr=(gain - exact_gain) / exact_gain, hmax=hmax, hmin=hmin, nWeak=nWeak,
                                          nTail=nStage, nWall=int(nWall), nStrong=int(nStrong), cwd=os.getcwd())), flush=True)
    return r


NS.NS_base.calculateSolution = calc

sys.argv = ['parun', '--SWEs', 'channel_deck.py', '-l1', '-C',
            'sw_model=%d final_time=%s dt_output=%s he=%s' % (1 if MODEL == "gn" else 0, TF, TF, HE)]
runpy.run_path(shutil.which('parun'), run_name='__main__')
