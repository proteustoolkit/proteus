#!/usr/bin/env python
"""Taylor-Hood Navier-Stokes with the conservative velocity post-processing ``pwl-bdm2``; run by test_th_bdm2.py, serially
and under mpiexec.

Solves th_ns_deck's manufactured problem (ND = 2 or 3, CELLS cells per side, NU) with the velocity of the continuity
equation post-processed onto BDM2 (CFLUX, default ``pwl-bdm2``; ``none`` solves without). On more than one rank the node
partition is pinned (a cut in x + 0.37 y + 0.21 z, parallel stripes beyond two ranks), so a serial and a parallel run are
comparable element by element.

VELOCITY_ORDER=1 builds an equal-order pair (the post-processor refuses it).

Rank 0 prints one line ``RESULT {json}`` and writes elements.csv: one row per owned element (sorted by centroid) with the
centroid, the net outward flux of the post-processed velocity through the element's faces, the integral of its divergence
over the element computed from its P2 degrees of freedom (an independent evaluation of the same quantity), the integral
of the divergence of the Galerkin velocity, and the post-processed velocity at the element quadrature points.

The result holds the L2 errors of the Galerkin velocity and of the post-processed one against the exact solution, the
largest element imbalance before and after (net flux, and integral of the divergence from the degrees of freedom, each as
a fraction of the element's flux scale), the largest pointwise divergence, how far the two elements of a face are from
agreeing about their normal flux (the face dofs of ``velocityFunction``, the field in the FemTools bdm2 space),
and with ARCHIVE=1 the archive round trip of that field (``Archiver.readHdivField``: dofs bit for bit, the field at
random points bit for bit).
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from proteus import Comm, MeshTools as MT, runtime

runtime.start()
comm = Comm.get()
_partition = MT.Mesh.partitionMesh


def _owners(x, size):
    t = x[:, 0] + 0.37 * x[:, 1] + (0.21 * x[:, 2] if x.shape[1] > 2 else 0.0)
    top = 1.58 if x.shape[1] > 2 else 1.37
    if size == 2:
        return (t >= 0.5 * top).astype(np.intc)
    return np.minimum(size - 1, np.floor(size * t / top)).astype(np.intc)


def partitionMesh(self, nLayersOfOverlap=1, parallelPartitioningType=MT.MeshParallelPartitioningTypes.node,
                  nodeOwners=None, elementOwners=None, nodeWeights=None):
    size = Comm.get().size()
    if size > 1 and not os.environ.get("TH_FREE_PARTITION"):
        if parallelPartitioningType == MT.MeshParallelPartitioningTypes.node and nodeOwners is None:
            nodeOwners = _owners(self.nodeArray, size)
        elif parallelPartitioningType != MT.MeshParallelPartitioningTypes.node and elementOwners is None:
            elementOwners = _owners(self.nodeArray[self.elementNodesArray].mean(axis=1), size)
    return _partition(self, nLayersOfOverlap=nLayersOfOverlap, parallelPartitioningType=parallelPartitioningType,
                      nodeOwners=nodeOwners, elementOwners=elementOwners, nodeWeights=nodeWeights)


MT.Mesh.partitionMesh = partitionMesh

from mpi4py import MPI
from proteus import Archiver, NumericalSolution, default_s
from proteus.defaults import System_base
import th_ns_deck as deck

nd = int(os.environ.get("ND", "2"))
cells = int(os.environ.get("CELLS", "8"))
nu = float(os.environ.get("NU", "0.1"))
flux = os.environ.get("CFLUX", "pwl-bdm2")
p, n, ex = deck.build(nd, cells, nu=nu, flux=None if flux == "none" else flux,
                      velocity_order=int(os.environ.get("VELOCITY_ORDER", "2")))
so = System_base(name="th_ns", pnList=[(p, n)], sList=[default_s])
so.tnList = [0.0, 1.0]
ns = NumericalSolution.NS_base(so, [p], [n], so.sList, runtime.RunOptions())
ns.calculateSolution("th_ns")
model = ns.modelList[0].levelModelList[-1]
mesh, q, ebq = model.mesh, model.q, model.ebq
nOwned = mesh.nElements_owned
mpi = comm.comm.tompi4py()


def total(x):
    return float(mpi.allreduce(float(x), op=MPI.SUM))


def biggest(x):
    return float(mpi.allreduce(float(x), op=MPI.MAX))


dV = q[('dV_u', 1)]
result = dict(nd=nd, cells=cells, nu=nu, ranks=comm.size(), cflux=flux, nElements=int(mpi.allreduce(int(nOwned))),
              owned_per_rank=[int(k) for k in mpi.allgather(int(nOwned))], ghost_nodes=int(mpi.allreduce(int(mesh.nNodes_global - mesh.nNodes_owned))))
exact = [ex.v(i, q['x']) for i in range(nd)]
uh = np.stack([q[('u', i + 1)] for i in range(nd)], axis=-1)
result["l2_galerkin"] = float(np.sqrt(sum(total(((uh[..., i] - exact[i]) ** 2 * dV)[:nOwned].sum()) for i in range(nd))))
div_uh = sum(q[('grad(u)', i + 1)][..., i] for i in range(nd))
result["max_abs_div_galerkin"] = biggest(np.abs(div_uh[:nOwned]).max())
integral_div_uh = (div_uh * dV).sum(axis=1)

if flux != "none":
    vpp = model.velocityPostProcessor.vpp_algorithms[0]
    B = vpp.BDMcomponent
    vt = np.stack([q[('velocity', 0)][..., i] for i in range(nd)], axis=-1)
    result["l2_postprocessed"] = float(np.sqrt(sum(total(((vt[..., i] - exact[i]) ** 2 * dV)[:nOwned].sum())
                                                   for i in range(nd))))
    # the element balance, twice: the faces' net outward flux of the velocity the post-processor stored, and the integral of
    # the divergence of the P2 field its degrees of freedom define (volume integral, exact for the P1 divergence)
    face_flux = (ebq[('velocity', 0)] * ebq['n'][..., :nd]).sum(axis=-1) * ebq[('dS_u', 0)]       # nE, nF, nqb -> sum
    net_flux = face_flux.sum(axis=(1, 2))
    scale = np.abs(face_flux).sum(axis=(1, 2))
    gw = q[('grad(w)', B)]
    nDOF = gw.shape[2]
    D = vpp.q[('velocity_dofs', 0)].reshape(-1, nDOF, nd)
    div = np.einsum('ekd,eqkd->eq', D, gw)
    integral_div = (div * dV).sum(axis=1)
    result["max_element_flux_imbalance"] = biggest((np.abs(net_flux) / scale)[:nOwned].max())
    result["max_element_div_integral"] = biggest((np.abs(integral_div) / scale)[:nOwned].max())
    result["max_element_div_integral_galerkin"] = biggest((np.abs(integral_div_uh) / scale)[:nOwned].max())
    result["max_abs_div_postprocessed"] = biggest(np.abs(div[:nOwned]).max())
    result["max_stored_residual"] = biggest(np.abs(q[('conservationResidual', 0)][:nOwned]).max())
    if vpp.hdivFamily is not None:
        # the field in the FemTools space of the algorithm: one dof per (face, P2 face function) and the interior ones
        fn = vpp.velocityFunction(0)
        result["family"] = vpp.hdivFamily
        result["nFaces"] = int(mesh.nElementBoundaries_global)   # the subdomain mesh: all faces when serial
        result["hdiv_nDOF"] = int(fn.femSpace.dofMap.nDOF_all_processes)
        result["normal_defect"] = biggest(fn.normalDefect)
        space, dm = fn.femSpace, fn.femSpace.dofMap
        xi = np.random.RandomState(3).dirichlet(np.ones(nd + 1), size=5)[:, 1:]
        X, en = np.asarray(mesh.nodeArray), np.asarray(mesh.elementNodesArray)
        bary = np.column_stack([1.0 - xi.sum(axis=1), xi])
        xq = np.ascontiguousarray(np.einsum("qv,evc->eqc", bary, X[en]))
        theirs = vpp.evaluateElementVelocityField(xq, 0)[:nOwned]
        mine = space.evaluate(fn.dof, xi)[:nOwned]
        result["field_difference"] = biggest(np.abs(mine - theirs).max() if nOwned else 0.0)
        # the divergence the space reports (at the element quadrature points), integrated, against the one from the P2 dofs
        div_space = space.divergence(fn.dof, model.elementQuadraturePoints[:, :nd])
        result["div_hdiv_space_difference"] = biggest(np.abs(div_space - div)[:nOwned].max() if nOwned else 0.0)

        if os.environ.get("ARCHIVE"):
            import h5py
            datadir = os.environ["ARCHIVE"]
            rank, size = mpi.rank, mpi.size
            name = "velocity_vpp_0_hdiv_%s" % vpp.hdivFamily
            nOwnedDOF = int(dm.dof_offsets_subdomain_owned[rank + 1] - dm.dof_offsets_subdomain_owned[rank])
            owners_dof = np.concatenate(mpi.allgather(fn.dof[:nOwnedDOF].copy()))[np.asarray(dm.subdomain2global)]
            expected = space.evaluate(fn.dof, xi)[:nOwned]
            expected_global = space.evaluate(owners_dof, xi)[:nOwned]
            layouts = []
            for layout, global_sync in [("mpio", True), ("serial", True), ("per-rank", False)]:
                if rank == 0:
                    shutil.rmtree(os.path.join(datadir, layout), ignore_errors=True)
                    os.makedirs(os.path.join(datadir, layout))
                mpi.barrier()
                directory = os.path.join(datadir, layout)
                ar = Archiver.XdmfArchive(directory, "hdiv", driver=layout, global_sync=global_sync)
                for tCount in (0, 1):
                    vpp.archiveVelocityValues(ar, float(tCount), tCount, initialPhase=(tCount == 0))
                    ar.sync()
                ar.close()
                mpi.barrier()
                h5 = os.path.join(directory, "hdiv_p%d.h5" % rank if layout == "per-rank" else "hdiv.h5")
                ok_dof, ok_field, worst = True, True, 0.0
                with h5py.File(h5, "r") as hf:
                    for tCount in (0, 1):
                        r = Archiver.readHdivField(hf, name, tCount, vpp.hdivFamily,
                                                   rank=(rank if layout == "per-rank" else None))
                        if layout == "per-rank":
                            ok_dof &= bool(np.array_equal(r.dof, fn.dof))
                            got, want = r.evaluate(xi)[:nOwned], expected
                        else:
                            first = int(dm.dof_offsets_subdomain_owned[rank])
                            ok_dof &= bool(np.array_equal(r.dof[first:first + nOwnedDOF], fn.dof[:nOwnedDOF]))
                            rows = np.asarray(mesh.globalMesh.elementNumbering_subdomain2global[:nOwned])
                            got, want = r.evaluate(xi)[rows], expected_global
                        ok_field &= bool(np.array_equal(got, want))
                        worst = max(worst, float(np.abs(got - want).max()) if nOwned else 0.0)
                layouts.append(dict(layout=layout, dof_bits_equal=ok_dof, field_bits_equal=ok_field,
                                    field_max_abs_difference=worst))
            result["archive"] = [dict(layouts[i], dof_bits_equal=bool(mpi.allreduce(int(layouts[i]["dof_bits_equal"]),
                                                                                    op=MPI.MIN)),
                                      field_bits_equal=bool(mpi.allreduce(int(layouts[i]["field_bits_equal"]), op=MPI.MIN)),
                                      field_max_abs_difference=biggest(layouts[i]["field_max_abs_difference"]))
                                 for i in range(3)]

    rows = []
    for eN in range(nOwned):
        xe = q['x'][eN]
        order = np.lexsort(tuple(xe[:, k] for k in range(nd - 1, -1, -1)))
        rows.append(np.concatenate([xe.mean(axis=0)[:nd], [net_flux[eN], integral_div[eN], integral_div_uh[eN]],
                                    vt[eN][order].ravel()]))
    gathered = mpi.gather(np.array(rows), root=0)
    if mpi.rank == 0:
        a = np.vstack(gathered)
        a = a[np.lexsort(tuple(a[:, k] for k in range(nd - 1, -1, -1)))]
        np.savetxt("elements.csv", a, delimiter=",")
    # last: the projection of a field that is in the space is that field. Hand it the Galerkin velocity (P2 per element:
    # a member of BDM2) as the interior values and face values; the degrees of freedom must be its nodal values
    ub = np.stack([ebq[('u', i + 1)] for i in range(nd)], axis=-1)
    vpp.q[('velocity', 0)][:] = uh
    vpp.ebq[('velocity', 0)][:] = ub
    vpp.evaluateLocalVelocityRepresentation(0, True)
    velocity = sorted(vpp.vt.coefficients.advection[0])
    l2g = model.u[velocity[0]].femSpace.dofMap.l2g
    nodal = np.stack([model.u[c].dof[l2g] for c in velocity], axis=-1)
    result["projection_identity_dofs"] = biggest(np.abs(vpp.q[('velocity_dofs', 0)].reshape(nodal.shape) - nodal)[:nOwned].max())
if mpi.rank == 0:
    print("RESULT " + json.dumps(result), flush=True)
