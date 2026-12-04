#!/usr/bin/env python
"""The H(div) spaces of C8 rounds 7-8 in the archive, written and rebuilt from the file (C1/C10 round 2); run by
test_hdiv_archive_spaces.py, serially and under mpiexec.

Environment: SHAPE (tri|tet|quad|hex), FAMILY (rt0, bdm1, rt1, bdm2, rt1m on simplices; rt0 on cubes), PERTURB (cubes: the
amplitude, in cell sizes, of the random displacement of the interior nodes: > 0 gives general quadrilaterals / hexahedra,
``Hdiv_MultilinearOnCube``; 0 the sheared grid of parallelograms / parallelepipeds, ``Hdiv_AffineOnCube``), PART_TYPE,
ARCHIVE_DIR.

A smooth field is interpolated into the space (``space.interpolate``) on the partitioned mesh, the mesh and the dofs are
written with ``XdmfWriter.writeFunctionXdmf_Hdiv`` at three steps in the layouts the archive supports (``mpio`` and ``serial``
drivers with global arrays, ``per-rank`` files): step 0, step 1 on the same mesh (the element-to-dof arrays are soft links
to step 0's), step 2 on the same mesh *moved* (a smooth displacement of every node; a space rebuilt on it: the arrays of
step 2 are links to step 0's too, the nodes and the dofs are new). The archive is closed and every field is rebuilt with
``Archiver.readHdivField`` from the file alone. Rank 0 prints ``RESULT {json}`` with, per layout: the dof vector, the field
(``evaluate`` at 7 random points of every owned element) and its divergence at those points (``divergence(xi)``) bit
equal to the ones of the space that was written (a global archive holds each dof once, as its owner computed it:
the comparison is against the owners' dofs), the largest difference, the soft links, the bytes, and every ``.ymf`` the
archive left validated.

Also (``vpp`` entry): ``PostProcessingTools.VelocityPostProcessingAlgorithm.velocityFunction`` on the moved mesh is
rebuilt, not stale, for the H(div) velocity of a post-processor (RT0 / BDM1 on simplices).
"""
import json
import os
import shutil

from proteus import Comm
comm = Comm.init()

import numpy as np
import h5py
from mpi4py import MPI
from proteus import Archiver, FemTools, MeshTools

shape = os.environ.get("SHAPE", "tri")
family = os.environ.get("FAMILY", "rt1m")
amp = float(os.environ.get("PERTURB", "0.3"))
part = {"element": MeshTools.MeshParallelPartitioningTypes.element,
        "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
datadir = os.environ.get("ARCHIVE_DIR", "archive")
mpi = comm.comm.tompi4py()
rank, size = mpi.rank, mpi.size
nd = {"tri": 2, "tet": 3, "quad": 2, "hex": 3}[shape]
cube = shape in ("quad", "hex")
SHEAR = np.array([[1.0, 0.3, 0.1], [0.2, 0.9, 0.15], [0.05, 0.1, 1.1]])[:nd, :nd]
L = (1.0, 0.8, 1.2)[:nd]
NN = {"tri": (7, 6), "tet": (4, 4, 4), "quad": (7, 6), "hex": (4, 4, 4)}[shape]
if cube:
    Space = FemTools.Hdiv_MultilinearOnCube if amp > 0.0 else FemTools.Hdiv_AffineOnCube
else:
    Space = FemTools.Hdiv_AffineOnSimplex
LAYOUTS = [("mpio", True), ("serial", True), ("per-rank", False)]
STEPS = (0, 1, 2)


def make_mesh():
    m = {"tri": MeshTools.TriangularMesh, "tet": MeshTools.TetrahedralMesh,
         "quad": MeshTools.QuadrilateralMesh, "hex": MeshTools.HexahedralMesh}[shape]()
    gen = getattr(m, {"tri": "generateTriangularMeshFromRectangularGrid", "tet": "generateTetrahedralMeshFromRectangularGrid",
                      "quad": "generateQuadrilateralMeshFromRectangularGrid", "hex": "generateHexahedralMeshFromRectangularGrid"}[shape])
    gen(*NN, *L)
    X = m.nodeArray
    if cube and amp > 0.0:
        h = np.array(L) / (np.array(NN) - 1)
        inside = np.all((X[:, :nd] > 1.0e-9) & (X[:, :nd] < np.array(L) - 1.0e-9), axis=1)
        X[inside, :nd] += (np.random.RandomState(7).uniform(-1.0, 1.0, size=(X.shape[0], nd)) * amp * h)[inside]
    elif cube:
        X[:, :nd] = X[:, :nd] @ SHEAR.T
    m.partitionMesh(nLayersOfOverlap=1, parallelPartitioningType=part)
    return m


def smooth_field(x):
    k = 2.0
    return np.stack([np.sin(k * x[..., i] + 0.3 * i) * np.cos(k * x[..., (i + 1) % nd] - 0.2) for i in range(nd)], axis=-1)


def displacement(X):
    """A smooth displacement of the nodes (a function of position: every rank moves a shared node alike), a fraction of
    a cell, zero on no particular surface."""
    if cube and amp == 0.0:      # parallelograms stay parallelograms: a small affine map
        return X[:, :nd] @ (0.06 * np.array([[1.0, -0.4, 0.2], [0.3, -0.8, 0.5], [-0.2, 0.6, 0.9]])[:nd, :nd]).T
    k = np.array(L) / (np.array(NN) - 1)
    return np.stack([0.15 * k[i] * np.sin(2.0 * X[:, (i + 1) % nd] + 0.5 * i) for i in range(nd)], axis=1)


mesh = make_mesh()
sub = mesh.subdomainMesh
nOwned = sub.nElements_owned
xi = (np.random.RandomState(11).uniform(-1.0, 1.0, size=(7, nd)) if cube else
      np.random.RandomState(11).dirichlet(np.ones(nd + 1), size=7)[:, 1:])
elementsOfRank = np.asarray(mesh.elementNumbering_subdomain2global[:nOwned])
famName = family + ("_cube" if cube else "")
name = "hdiv_field_" + famName


class Step(object):
    """The space and field of one step: ``space.interpolate`` of the smooth field on the mesh as it is then."""
    def __init__(self):
        self.space = Space(sub, nd, family)
        dm = self.space.dofMap
        self.dof = self.space.interpolate(smooth_field)
        self.f = FemTools.FiniteElementFunction(self.space, dof=self.dof, dim_dof=1, name=name, isVector=False)
        self.nOwnedDOF = int(dm.dof_offsets_subdomain_owned[rank + 1] - dm.dof_offsets_subdomain_owned[rank])
        # a global archive holds each dof once, as its owner computed it (a rank's own copy of a ghost dof differs by round-off)
        self.owners = np.concatenate(mpi.allgather(self.dof[:self.nOwnedDOF].copy()))
        self.ownersLocal = self.owners[np.asarray(dm.subdomain2global)]
        self.expected_global = self.space.evaluate(self.ownersLocal, xi)[:nOwned]
        self.expected_rank = self.space.evaluate(self.dof, xi)[:nOwned]
        self.div_global = self.space.divergence(self.ownersLocal, xi)[:nOwned]
        self.div_rank = self.space.divergence(self.dof, xi)[:nOwned]


steps = [Step()]
steps.append(steps[0])               # step 1: the same mesh again (the arrays of step 0 are linked)
X0 = sub.nodeArray.copy()
sub.nodeArray[:, :] = X0 + np.concatenate([displacement(X0), np.zeros((X0.shape[0], 3 - nd))], axis=1)
steps.append(Step())                 # step 2: the mesh moved, the space rebuilt on it

results = []
for layout, global_sync in LAYOUTS:
    directory = os.path.join(datadir, layout)
    if rank == 0:
        shutil.rmtree(directory, ignore_errors=True)
        os.makedirs(directory)
    mpi.barrier()
    sub.nodeArray[:, :] = X0
    sub.arGridCollection = None          # the mesh remembers the grid collection of the archive it last wrote to
    ar = Archiver.XdmfArchive(directory, "hdiv", driver=layout, global_sync=global_sync)
    writer = Archiver.XdmfWriter()
    for k in STEPS:
        if k == 2:
            sub.nodeArray[:, :] = X0 + np.concatenate([displacement(X0), np.zeros((X0.shape[0], 3 - nd))], axis=1)
        sub.writeMeshXdmf(ar, "Spatial_Domain", float(k), init=(k == 0), tCount=k)
        writer.writeFunctionXdmf_Hdiv(ar, steps[k].f, k, init=(k == 0), name=name)
        ar.sync()
    ar.close()
    mpi.barrier()
    h5 = os.path.join(directory, "hdiv_p%d.h5" % rank if layout == "per-rank" else "hdiv.h5")
    row = dict(layout=layout, ranks=size, family=famName, shape=shape)
    ok_dof = ok_field = ok_div = True
    worst = worst_div = 0.0
    with h5py.File(h5, "r") as hf:
        for k in STEPS:
            s = steps[k]
            r = Archiver.readHdivField(hf, name, k, famName, rank=(rank if layout == "per-rank" else None))
            if layout == "per-rank":
                ok_dof &= bool(np.array_equal(r.dof, s.dof))
                got, want = r.evaluate(xi)[:nOwned], s.expected_rank
                gdiv, wdiv = r.divergence(xi)[:nOwned], s.div_rank
            else:
                first = int(s.space.dofMap.dof_offsets_subdomain_owned[rank])
                ok_dof &= bool(np.array_equal(r.dof[first:first + s.nOwnedDOF], s.dof[:s.nOwnedDOF]))
                got, want = r.evaluate(xi)[elementsOfRank], s.expected_global
                gdiv, wdiv = r.divergence(xi)[elementsOfRank], s.div_global
            ok_field &= bool(np.array_equal(got, want))
            ok_div &= bool(np.array_equal(gdiv, wdiv))
            worst = max(worst, float(np.abs(got - want).max()) if nOwned else 0.0)
            worst_div = max(worst_div, float(np.abs(gdiv - wdiv).max()) if nOwned else 0.0)
        if rank == 0 or layout == "per-rank":
            row["bytes"] = {k: int(hf[k].size * hf[k].dtype.itemsize) for k in hf if k.startswith(("hdivl2g", "hdivsign", name))
                            and not isinstance(hf.get(k, getlink=True), h5py.SoftLink)}
            row["names"] = sorted(k for k in hf if k.startswith(("hdivl2g", "hdivsign", name)))
            row["soft_links"] = sorted(k for k in row["names"] if isinstance(hf.get(k, getlink=True), h5py.SoftLink))
            row["nodes_written"] = sorted(k for k in hf if k.startswith(("nodes", "elements")) and
                                          not isinstance(hf.get(k, getlink=True), h5py.SoftLink))
            row["dim"] = int(hf[[k for k in row["names"] if k.startswith("hdivl2g") and k not in row["soft_links"]][0]].shape[1])
    row.update(dof_bits_equal=ok_dof, field_bits_equal=ok_field, div_bits_equal=ok_div, field_max_abs_difference=worst,
               div_max_abs_difference=worst_div, elements_compared=int(nOwned) * len(STEPS))
    gathered = mpi.gather(row, root=0)
    if rank == 0:
        merged = dict(gathered[0])
        for key in ("dof_bits_equal", "field_bits_equal", "div_bits_equal"):
            merged[key] = all(x[key] for x in gathered)
        merged["field_max_abs_difference"] = max(x["field_max_abs_difference"] for x in gathered)
        merged["div_max_abs_difference"] = max(x["div_max_abs_difference"] for x in gathered)
        merged["elements_compared"] = sum(x["elements_compared"] for x in gathered)
        merged["file_bytes"] = int(sum(os.path.getsize(os.path.join(directory, n)) for n in os.listdir(directory) if n.endswith(".h5")))
        from ymf.archive import read_ymf, validate_domain
        docs = sorted(n for n in os.listdir(directory) if n.endswith(".ymf"))
        for n in docs:
            validate_domain(read_ymf(os.path.join(directory, n))[0])
        merged["ymf_validated"] = docs
        results.append(merged)

# the archive decides about the space arrays by what they hold (AR_base.array_step): written, kept, rewritten
probe_dir = os.path.join(datadir, "probe")
if rank == 0:
    shutil.rmtree(probe_dir, ignore_errors=True)
    os.makedirs(probe_dir)
mpi.barrier()
probe = Archiver.XdmfArchive(probe_dir, "probe", driver="mpio", global_sync=True)
a = np.arange(5 + rank)
b = a.copy(); b[0] = -1
seq = [probe.array_step("k", 0, (a,)), probe.array_step("k", 1, (a,)), probe.array_step("k", 2, (a, b)),
       probe.array_step("k", 3, (a, b)), probe.array_step("k", 4, (a, b), force=True)]
# one rank's change rewrites the group on every rank
seq.append(probe.array_step("k", 5, (a if rank != size - 1 else b, b)))
probe.close()

# velocityFunction on a moved mesh is rebuilt, not stale (simplices; RT0 and BDM1)
vpp_row = None
if not cube and family in ("rt0", "bdm1"):
    from types import SimpleNamespace
    from proteus import PostProcessingTools

    class Stub(PostProcessingTools.VelocityPostProcessingAlgorithmBase):
        hdivFamily = family
        def __init__(self):
            self.vt = SimpleNamespace(mesh=sub, nSpace_global=nd)
            self.vtComponents = [0]
        def postprocess_component(self, ci, verbose=0):
            pass
        def evaluateElementVelocityField(self, x, ci):
            return smooth_field(x)

    sub.nodeArray[:, :] = X0
    v = Stub()
    v.postprocess(); f1 = v.velocityFunction(0)
    v.postprocess(); f1b = v.velocityFunction(0)
    kept = f1b.femSpace is f1.femSpace                       # fixed mesh: the space is kept
    sub.nodeArray[:, :] = X0 + np.concatenate([displacement(X0), np.zeros((X0.shape[0], 3 - nd))], axis=1)
    v.postprocess(); f2 = v.velocityFunction(0)
    rebuilt = f2.femSpace is not f1.femSpace
    fresh = FemTools.Hdiv_AffineOnSimplex(sub, nd, family)
    samples = smooth_field(np.asarray(fresh.dofMap.elementDofPoints))
    want = fresh.dofsFromElementValues(samples, elements=np.arange(nOwned))[0]
    # the negative control: the space of the old geometry gives other dofs for the same velocity on the moved mesh
    stale = f1.femSpace.dofsFromElementValues(samples, elements=np.arange(nOwned))[0]
    vpp_row = dict(space_kept_on_fixed_mesh=bool(kept), space_rebuilt_on_moved_mesh=bool(rebuilt),
                   dofs_equal_fresh_space=bool(np.array_equal(f2.dof, want)),
                   stale_space_difference=float(np.abs(stale - want).max()))
    vpp_row = {k: (v_ if not isinstance(v_, bool) else v_) for k, v_ in vpp_row.items()}
    vpp_rows = mpi.gather(vpp_row, root=0)
    if rank == 0:
        vpp_row = dict(space_kept_on_fixed_mesh=all(x["space_kept_on_fixed_mesh"] for x in vpp_rows),
                       space_rebuilt_on_moved_mesh=all(x["space_rebuilt_on_moved_mesh"] for x in vpp_rows),
                       dofs_equal_fresh_space=all(x["dofs_equal_fresh_space"] for x in vpp_rows),
                       stale_space_difference=max(x["stale_space_difference"] for x in vpp_rows))

if rank == 0:
    print("RESULT " + json.dumps(dict(layouts=results, array_step=seq, vpp=vpp_row)), flush=True)
