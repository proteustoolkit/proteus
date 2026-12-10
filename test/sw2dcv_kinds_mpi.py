#!/usr/bin/env python
"""SW2DCV / GN_SW2DCV (the circular_damBreak deck, unstructured he = 0.6, t = 0.3) with Dirichlet conditions of a given kind on
the four walls (C12). Run by test_sw2dcv_boundary_kinds.py, serially and under mpiexec.

The deck has reflecting walls (no Dirichlet data); here ``reflecting_BCs=False`` and every component of every wall named in KINDS
gets a state that is not the still water as data (h = 1.3, hu = 0.05, hv = -0.03, and for the dispersive model heta = 1.69, hw = hbeta = 0), so
the boundary dofs jump and a wave runs in from every strong wall. A Dirichlet
condition has always been imposed by replacing the rows of its dofs, ``forceStrongConditions`` (default True), so the undeclared
run is the legacy all-strong path; a declared ``weak`` face goes through the ghost-state flux (round 25).

Environment: MODEL (sw | gn), KINDS (left=strong,bottom=strong,right=none,top=none; a wall left out has no condition; ``weak``
and ``bare`` give a weak face, which the kernel reads through the ghost-state flux), DECLARE (0: a plain setter, the kinds are not read), NEWFLAG (set: the coefficient flag
forceStrongConditions=False is given to a declared run), TF.
Rank 0 leaves u.csv (the owned nodes, sorted by x, y: x, y, then every component) and prints ``RESULT {json}``.
"""
import json
import os
import shutil
import sys
import runpy

import numpy as np
from proteus import Comm
import rank_staging

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL", "sw")
KINDS = dict(kv.split("=") for kv in os.environ.get("KINDS", "left=strong,bottom=strong,right=none,top=none").split(",") if kv)
DECLARE = os.environ.get("DECLARE", "1") == "1"
TF = os.environ.get("TF", "0.3")

_deck = open(os.path.join(HERE, "SWFlow", "circular_damBreak.py")).read()
_old = _deck[_deck.index("boundaryConditions = {'water_height'"):_deck.index("# ********************************** #\n# ***** Create mySWFlowProblem")]
_new = '''
from proteus import BoundaryKinds as kbk
kb_kinds = %r
kb_declare = %r
kb_data = {'water_height': 1.3, 'x_mom': 0.05, 'y_mom': -0.03, 'h_times_eta': 1.69, 'h_times_w': 0.0, 'h_times_beta': 0.0}
kb_wrap = {'strong': kbk.strong, 'weak': kbk.weak}


def kb_wall(x):
    for name, hit in (('left', x[0] < 1.0e-8), ('right', x[0] > 20.0 - 1.0e-8), ('bottom', x[1] < 1.0e-8), ('top', x[1] > 20.0 - 1.0e-8)):
        if hit:
            return name


def kb_setter(value):
    g = lambda x, t: value
    def setter(x, flag):
        k = kb_kinds.get(kb_wall(x))
        if k is None:
            return None
        if k == 'none':
            return kbk.OPEN if kb_declare else None
        if k == 'bare' or not kb_declare:
            return g
        return kb_wrap[k](g)
    return kbk.declare(setter) if kb_declare else setter


boundaryConditions = {name: kb_setter(v) for name, v in kb_data.items()}

''' % (KINDS, DECLARE)
_deck = _deck.replace(_old, _new)
rank_staging.write("circular_damBreak.py", _deck + "\nmySWFlowProblem.swe_parameters['LUMPED_MASS_MATRIX'] = 1\n")
rank_staging.write("__init__.py", "")

from proteus import MeshTools as MT
_partition = MT.Mesh.partitionMesh


def partitionMesh(self, nLayersOfOverlap=1, parallelPartitioningType=MT.MeshParallelPartitioningTypes.node,
                  nodeOwners=None, elementOwners=None, nodeWeights=None):
    # a slanted cut through the dam, which the graph partitioner would not reproduce from run to run
    if (nodeOwners is None and Comm.get().size() > 1
            and parallelPartitioningType == MT.MeshParallelPartitioningTypes.node):
        nodeOwners = (self.nodeArray[:, 0] + 0.37 * self.nodeArray[:, 1] >= 10.3).astype(np.intc)
    return _partition(self, nLayersOfOverlap=nLayersOfOverlap, parallelPartitioningType=parallelPartitioningType,
                      nodeOwners=nodeOwners, elementOwners=elementOwners, nodeWeights=nodeWeights)


MT.Mesh.partitionMesh = partitionMesh

from proteus import NumericalSolution as NS
_init = NS.NS_base.__init__


def init(self, so, pList, nList, *args, **kwargs):
    for n in nList:
        n.nl_atol_res, n.l_atol_res, n.l_rtol_res, n.linTolFac, n.tolFac = 1.0e-13, 1.0e-15, 0.0, 0.0, 0.0
    return _init(self, so, pList, nList, *args, **kwargs)


NS.NS_base.__init__ = init
_calc = NS.NS_base.calculateSolution


def calc(self, *a, **k):
    r = _calc(self, *a, **k)
    m = self.modelList[0].levelModelList[-1]
    nOwned = m.mesh.nNodes_owned
    comm = Comm.get().comm.tompi4py()
    force = m.dirichletConditionsForceDOF
    held = 0.0
    nForced = 0
    for cj, rows in force.items():
        nForced += len(rows.DOFBoundaryConditionsDict)
        for dofN, g in rows.DOFBoundaryConditionsDict.items():
            held = max(held, abs(m.u[cj].dof[dofN] - g(rows.DOFBoundaryPointDict[dofN], 0.0)))
    cols = [m.mesh.nodeArray[:nOwned, :2]] + [m.u[i].dof[:nOwned, None] for i in range(m.nc)]
    gathered = comm.gather(np.hstack(cols), root=0)
    held, nForced = comm.allreduce(held, op=__import__("mpi4py").MPI.MAX), comm.allreduce(nForced)
    if comm.rank == 0:
        a = np.vstack(gathered)
        np.savetxt("u.csv", a[np.lexsort((a[:, 1], a[:, 0]))], delimiter=",", header="x,y,components")
        print("RESULT " + json.dumps(dict(model=MODEL, kinds=KINDS, declare=DECLARE, ranks=comm.size, nc=int(m.nc), forcedDofs=int(nForced),
                                          heldErr=float(held), forceStrongConditions=bool(m.forceStrongConditions),
                                          cwd=os.getcwd())), flush=True)
    return r


NS.NS_base.calculateSolution = calc

sys.argv = ['parun', '--SWEs', 'circular_damBreak.py', '-l1', '-C',
            'sw_model=%d final_time=%s dt_output=%s structured=False he=0.6 reflecting_BCs=False' % (1 if MODEL == "gn" else 0, TF, TF)]
runpy.run_path(shutil.which('parun'), run_name='__main__')
