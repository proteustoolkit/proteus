#!/usr/bin/env python
"""The H(div) velocity of a post-processor across a hot start (C10 close-out (d)); run by test_hdiv_hotstart.py.

PHASE=write: solves test/post_processing's vpp_poisson_2d (RT0 or BDM1 velocity, VPP_VARIANT; the partition pinned on
more than one rank as in vpp_partition_mpi.py) with ``--writeVelocityPostProcessor``, so the archive holds the dofs of
the post-processed velocity, and saves what ``velocityFunction(0)`` held (rank-local ``dof``, the owners' version of every
dof, the owned count) to ``written_p<rank>.npz``.
PHASE=hot: the same deck (NORESTORE=1: without the restore, the control), hot started (``-H``, at the archive's last frame, the final time: no step is left, the models
are built and their state read and nothing is computed), and reports what ``velocityFunction(0)`` is: the archived field
(a ``FiniteElementFunction`` on this run's H(div) space) or the one built from a velocity that was never post-processed.
Rank 0 prints one line ``RESULT {json}``.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PP = os.path.join(HERE, "post_processing")
sys.path.insert(0, PP)

from proteus import Comm, MeshTools as MT, runtime

runtime.start()
comm = Comm.get()

_partition = MT.Mesh.partitionMesh


def _owners(x, size):
    t = x[:, 0] + 0.37 * x[:, 1]
    if size == 2:
        return (t >= 0.62).astype(np.intc)
    return np.minimum(size - 1, np.floor(size * t / 1.37)).astype(np.intc)


def partitionMesh(self, nLayersOfOverlap=1, parallelPartitioningType=MT.MeshParallelPartitioningTypes.node,
                  nodeOwners=None, elementOwners=None, nodeWeights=None):
    size = Comm.get().size()
    if size > 1 and parallelPartitioningType == MT.MeshParallelPartitioningTypes.node and nodeOwners is None:
        nodeOwners = _owners(self.nodeArray, size)
    return _partition(self, nLayersOfOverlap=nLayersOfOverlap, parallelPartitioningType=parallelPartitioningType,
                      nodeOwners=nodeOwners, elementOwners=elementOwners, nodeWeights=nodeWeights)


MT.Mesh.partitionMesh = partitionMesh

from proteus import NumericalSolution, default_s
from proteus.defaults import load_physics, load_numerics, System_base
from petsc4py import PETSc

opts_db = PETSc.Options()
opts_db.setValue("ksp_type", "cg")
opts_db.setValue("pc_type", "lu" if comm.size() == 1 else "asm")
opts_db.setValue("sub_pc_type", "lu")
opts_db.setValue("ksp_rtol", 1e-14)
opts_db.setValue("ksp_atol", 1e-40)
opts_db.setValue("ksp_max_it", 5000)

phase = os.environ["PHASE"]
p = load_physics("vpp_poisson_2d_p", PP)
n = load_numerics("vpp_poisson_2d_n", PP)
so = System_base()
so.name = p.name = "vpp_poisson_2d"
so.sList = [default_s]
opts = runtime.RunOptions(writeVPP=True)
if os.environ.get("PERRANK"):
    opts.archiveDriver = "per-rank"
if phase == "hot":
    opts.hotStart = True
    opts.hotStartTime = 1.0
if os.environ.get("NORESTORE"):
    # the control: a hot start that leaves the velocity to the post-processor
    NumericalSolution.NS_base._restoreHdivVelocity = lambda self, model, index, tCount: None
ns = NumericalSolution.NS_base(so, [p], [n], so.sList, opts)
ns.calculateSolution("hdiv")

lm = ns.modelList[0].levelModelList[-1]
vpp = lm.velocityPostProcessor.vpp_algorithms[0]
f = vpp.velocityFunction(0)
dm = f.femSpace.dofMap
mpi = comm.comm.tompi4py()
rank = mpi.rank
nOwnedDOF = int(dm.dof_offsets_subdomain_owned[rank + 1] - dm.dof_offsets_subdomain_owned[rank])
if phase == "write":
    # the owners' version of every dof the rank holds (what a global archive holds, once)
    owners = np.concatenate(mpi.allgather(f.dof[:nOwnedDOF].copy()))[np.asarray(dm.subdomain2global)]
    np.savez("written_p%d.npz" % rank, dof=f.dof, owners=owners, nOwnedDOF=nOwnedDOF)
    row = dict(ok=True)
else:
    w = np.load("written_p%d.npz" % rank)
    want = w["dof"] if os.environ.get("PERRANK") else w["owners"]
    row = dict(owned_bits_equal=bool(np.array_equal(f.dof[:nOwnedDOF], w["dof"][:nOwnedDOF])),
               all_bits_equal=bool(np.array_equal(f.dof, want)),
               nOwnedDOF=nOwnedDOF, family=type(vpp).__name__,
               restored=bool(getattr(f, "normalDefect", None) == 0.0 and bool(np.all(f.known))))
rows = mpi.gather(row, root=0)
if rank == 0:
    print("RESULT " + json.dumps(rows), flush=True)
