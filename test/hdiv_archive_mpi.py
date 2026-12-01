#!/usr/bin/env python
"""The H(div) velocity of a post-processor, written to the archive and rebuilt from it; run by test_hdiv_archive.py,
serially and under mpiexec.

Runs test/post_processing/vpp_partition_mpi.py unchanged (the heterogeneous Poisson problem, variant from VPP_VARIANT:
RT0 or BDM1 velocity, partition pinned on more than one rank), then writes the velocity values with
``vpp.archiveVelocityValues`` -- which now writes the dofs of ``vpp.velocityFunction`` too -- in the layouts the archive
supports (LAYOUTS: ``mpio`` and ``serial`` drivers with global arrays, ``per-rank`` files), at two steps (the second
reuses the first one's static mesh arrays), closes the archive and reads the field back with
``Archiver.readHdivField`` from the file alone (no mesh, no space object).

Per layout it reports: the dof vector read back equals the written one bit for bit (owned dofs; every dof of the rank in
a per-rank file); the field rebuilt from the archive equals ``Hdiv_AffineOnSimplex.evaluate`` of the field that was written
at 7 random points of every owned element, bit for bit (a global archive holds every dof once, as its owner computed it:
the field it represents is the one on the owners' dofs; ``vs_rank_copy`` is how far that is from the rank's own copy of the
dofs it does not own, round-off); the largest difference; the file size and the bytes of the
arrays that carry the field (dofs, ``l2g``, ``sign``) against the velocity values at the element vertices. Rank 0
prints one line ``RESULT {json}``.
"""
import json
import os
import runpy
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
g = runpy.run_path(os.path.join(HERE, "post_processing", "vpp_partition_mpi.py"))

import h5py
from mpi4py import MPI
from proteus import Archiver

comm, vpp, mesh, nOwned = g["comm"], g["vpp"], g["mesh"], g["nOwned"]
mpi = comm.comm.tompi4py()
rank, size = mpi.rank, mpi.size
variant = os.environ.get("VPP_VARIANT", "pwl")
family = "bdm1" if "bdm" in variant else "rt0"
nd = 2
datadir = os.environ.get("ARCHIVE_DIR", "archive")
LAYOUTS = [("mpio", True), ("serial", True), ("per-rank", False)]

f = vpp.velocityFunction(0)
space, dm = f.femSpace, f.femSpace.dofMap
xi = np.random.RandomState(11).dirichlet(np.ones(nd + 1), size=7)[:, 1:]
expected = space.evaluate(f.dof, xi)[:nOwned]
nOwnedDOF = int(dm.dof_offsets_subdomain_owned[rank + 1] - dm.dof_offsets_subdomain_owned[rank])
# a global archive holds each dof once, as its owner computed it; a rank's own copy of a dof it does not own differs from
# the owner's by round-off (the ranks post-process their ghost faces from their own stars): the field the archive
# represents is the one on the owners' dofs
owners_dof = np.concatenate(mpi.allgather(f.dof[:nOwnedDOF].copy()))[np.asarray(dm.subdomain2global)]
expected_global = space.evaluate(owners_dof, xi)[:nOwned]
ownedKnown = bool(f.known[:nOwnedDOF].all())
name = "velocity_vpp_0_hdiv_%s" % family
results = []
for layout, global_sync in LAYOUTS:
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
    row = dict(layout=layout, ranks=size, family=family)
    ok_dof, ok_field, worst, rows, vs_rank_copy = True, True, 0.0, 0, 0.0
    with h5py.File(h5, "r") as hf:
        for tCount in (0, 1):
            r = Archiver.readHdivField(hf, name, tCount, family, rank=(rank if layout == "per-rank" else None))
            if layout == "per-rank":
                # this rank's whole dof vector and its owned elements, in the rank's own numbering
                ok_dof &= bool(np.array_equal(r.dof, f.dof))
                got = r.evaluate(xi)[:nOwned]
            else:
                first = int(dm.dof_offsets_subdomain_owned[rank])
                ok_dof &= bool(np.array_equal(r.dof[first:first + nOwnedDOF], f.dof[:nOwnedDOF]))
                rowsOfRank = np.asarray(mesh.globalMesh.elementNumbering_subdomain2global[:nOwned])
                got = r.evaluate(xi)[rowsOfRank]
            want = expected if layout == "per-rank" else expected_global
            ok_field &= bool(np.array_equal(got, want))
            worst = max(worst, float(np.abs(got - want).max()) if nOwned else 0.0)
            vs_rank_copy = max(vs_rank_copy, float(np.abs(got - expected).max()) if nOwned else 0.0)
            rows += int(nOwned)
        if rank == 0 or layout == "per-rank":
            hdfBytes = {k: int(hf[k].size * hf[k].dtype.itemsize) for k in hf
                        if k.startswith(("hdivl2g", "hdivsign", name, "velocity_vpp_0_t", "velocity_vpp_0_p"))}
            row["bytes"] = hdfBytes
            row["velocity_vertex_bytes"] = int(sum(hf[k].size * hf[k].dtype.itemsize for k in hf
                                                   if k.startswith("velocity_vpp_0") and "hdiv" not in k))
            row["hdiv_names"] = sorted(k for k in hf if "hdiv" in k)
            row["soft_links"] = sorted(k for k in hf if "hdiv" in k and isinstance(hf.get(k, getlink=True), h5py.SoftLink))
    row.update(dof_bits_equal=ok_dof, field_bits_equal=ok_field, field_max_abs_difference=worst,
               elements_compared=rows, owned_dofs_known=ownedKnown, vs_rank_copy=vs_rank_copy)
    gathered = mpi.gather(row, root=0)
    if rank == 0:
        merged = dict(gathered[0])
        merged["dof_bits_equal"] = all(x["dof_bits_equal"] for x in gathered)
        merged["field_bits_equal"] = all(x["field_bits_equal"] for x in gathered)
        merged["field_max_abs_difference"] = max(x["field_max_abs_difference"] for x in gathered)
        merged["vs_rank_copy"] = max(x["vs_rank_copy"] for x in gathered)
        merged["elements_compared"] = sum(x["elements_compared"] for x in gathered)
        merged["owned_dofs_known"] = all(x["owned_dofs_known"] for x in gathered)
        merged["file_bytes"] = int(sum(os.path.getsize(os.path.join(directory, n))
                                       for n in os.listdir(directory) if n.endswith(".h5")))
        results.append(merged)
if rank == 0:
    print("RESULT " + json.dumps(results), flush=True)
