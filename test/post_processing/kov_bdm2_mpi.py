#!/usr/bin/env python
"""Kovasznay flow, Taylor-Hood, with the conservative velocity post-processing ``pwl-bdm2``; run by test_th_bdm2.py, serially
and under mpiexec.

The physics and numerics are the p and n files ``ymf_run kovasznay_flow.ymf --discretization taylor_hood --emit-pn`` writes
(KOV_DIR, KOV_STEM: the directory and the ``<stem>_<digest>`` prefix); this driver changes only the mesh (CELLS cells per
side) and adds ``conservativeFlux = {pressure component: CFLUX}`` (default ``pwl-bdm2``; ``none`` solves without). On more
than one rank the node partition is pinned (a cut in the unit-box coordinate x + 0.37 y), so a serial and a parallel run
are comparable element by element.

Rank 0 prints one line ``RESULT {json}``: the L2 errors of the Galerkin velocity and of the post-processed one against the
exact solution, the largest element imbalance of the post-processed velocity (net flux through the faces, as a fraction of
the element's flux scale) and of the Galerkin one, how far the two elements of a face are from agreeing about their normal
flux (``velocityFunction``'s field in the FemTools bdm2 space), and its family.
"""
import importlib
import json
import os
import sys

import numpy as np

from proteus import Comm, MeshTools as MT, runtime

runtime.start()
comm = Comm.get()
_partition = MT.Mesh.partitionMesh


def _owners(x, size):
    lo, hi = x.min(axis=0), x.max(axis=0)
    t = (x[:, 0] - lo[0]) / (hi[0] - lo[0]) + 0.37 * (x[:, 1] - lo[1]) / (hi[1] - lo[1])
    return np.minimum(size - 1, np.floor(size * t / 1.37)).astype(np.intc)


def partitionMesh(self, nLayersOfOverlap=1, parallelPartitioningType=MT.MeshParallelPartitioningTypes.node,
                  nodeOwners=None, elementOwners=None, nodeWeights=None):
    size = Comm.get().size()
    if size > 1:
        if parallelPartitioningType == MT.MeshParallelPartitioningTypes.node and nodeOwners is None:
            nodeOwners = _owners(self.nodeArray, size)
        elif parallelPartitioningType != MT.MeshParallelPartitioningTypes.node and elementOwners is None:
            elementOwners = _owners(self.nodeArray[self.elementNodesArray].mean(axis=1), size)
    return _partition(self, nLayersOfOverlap=nLayersOfOverlap, parallelPartitioningType=parallelPartitioningType,
                      nodeOwners=nodeOwners, elementOwners=elementOwners, nodeWeights=nodeWeights)


MT.Mesh.partitionMesh = partitionMesh

from mpi4py import MPI
from proteus import NumericalSolution, default_s
from proteus.defaults import System_base

sys.path.insert(0, os.environ["KOV_DIR"])
stem = os.environ["KOV_STEM"]
p = importlib.import_module(stem + "_p")
n = importlib.import_module(stem + "_n")
cells = int(os.environ.get("CELLS", "8"))
flux = os.environ.get("CFLUX", "pwl-bdm2")
n.nnx = n.nny = cells + 1
nd = p.nd
pressure = nd                      # the emitted components are v_0 .. v_{nd-1}, p
if flux != "none":
    n.conservativeFlux = {pressure: flux}
so = System_base(name="kov", pnList=[(p, n)], sList=[default_s])
so.tnList = [0.0, 1.0]
ns = NumericalSolution.NS_base(so, [p], [n], so.sList, runtime.RunOptions())
ns.calculateSolution("kov")
model = ns.modelList[0].levelModelList[-1]
mesh, q, ebq = model.mesh, model.q, model.ebq
nOwned = mesh.nElements_owned
mpi = comm.comm.tompi4py()


def total(x):
    return float(mpi.allreduce(float(x), op=MPI.SUM))


def biggest(x):
    return float(mpi.allreduce(float(x), op=MPI.MAX))


dV = q[('dV_u', 0)]
result = dict(cells=cells, ranks=comm.size(), cflux=flux, nElements=int(mpi.allreduce(int(nOwned))),
              owned_per_rank=[int(k) for k in mpi.allgather(int(nOwned))],
              ghost_nodes=int(mpi.allreduce(int(mesh.nNodes_global - mesh.nNodes_owned))))
exact = [p.analyticalSolution[i].uOfXT(q['x'], 0.0) for i in range(nd)]
uh = np.stack([q[('u', i)] for i in range(nd)], axis=-1)
result["l2_galerkin"] = float(np.sqrt(sum(total(((uh[..., i] - exact[i]) ** 2 * dV)[:nOwned].sum()) for i in range(nd))))


def imbalance(velocity):
    face_flux = (velocity * ebq['n'][..., :nd]).sum(axis=-1) * ebq[('dS_u', 0)]
    return biggest((np.abs(face_flux.sum(axis=(1, 2))) / np.abs(face_flux).sum(axis=(1, 2)))[:nOwned].max())


if flux != "none":
    vpp = model.velocityPostProcessor.vpp_algorithms[0]
    ci = vpp.vtComponents[0]
    vt = np.stack([q[('velocity', ci)][..., i] for i in range(nd)], axis=-1)
    result["l2_postprocessed"] = float(np.sqrt(sum(total(((vt[..., i] - exact[i]) ** 2 * dV)[:nOwned].sum())
                                                   for i in range(nd))))
    result["max_element_flux_imbalance"] = imbalance(ebq[('velocity', ci)])
    # the Galerkin velocity on the faces, for contrast
    result["max_element_flux_imbalance_galerkin"] = imbalance(np.stack([ebq[('u', i)] for i in range(nd)], axis=-1))
    fn = vpp.velocityFunction(ci)
    result["family"] = vpp.hdivFamily
    result["normal_defect"] = biggest(fn.normalDefect)
    result["conserved_component"] = int(ci)
    result["bdm_component"] = int(vpp.BDMcomponent)
if comm.rank() == 0:
    print("RESULT " + json.dumps(result))
