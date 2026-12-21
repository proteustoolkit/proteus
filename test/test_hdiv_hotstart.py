"""C10 close-out (d): the H(div) velocity of a post-processor is hot started from its archive.

``Archiver.readHdivField(..., space=)`` gives a ``FiniteElementFunction`` on the run's H(div) space with the archived dofs,
and ``NS_base`` puts it where ``velocityFunction`` finds it at a hot start (``_restoreHdivVelocity``), before the first
post-processing recomputes the field from the solution. ``hdiv_hotstart_mpi.py`` writes the velocity of
test/post_processing's vpp_poisson_2d (RT0: ``pwl``, BDM1: ``pwl-bdm``) with ``--writeVelocityPostProcessor``, then hot
starts the deck from the archive's last frame. For RT0 and BDM1, on 1 and 2 ranks (partition pinned), in a global archive and
in one file per rank, the restored field's owned dofs are the written ones bit for bit, and so is every dof the rank holds
(the owner's version in a global archive, the rank's own in a per-rank one). Without the restore (the control,
``NORESTORE=1``) ``velocityFunction`` is built from a velocity that was never post-processed and differs.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("h5py")
HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.join(HERE, "hdiv_hotstart_mpi.py")


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


def _run(cwd, ranks, order="1", **env):
    os.makedirs(str(cwd), exist_ok=True)
    e = dict(os.environ, OMP_NUM_THREADS="1", VPP_ORDER=order, VPP_NN="13", VPP_PROBLEM="smooth", VPP_OVERLAP="1",
             FI_PROVIDER="tcp", PYTHONPATH=os.pathsep.join([p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]))
    e.update(env)
    argv = [sys.executable, DRIVER] if ranks == 1 else [_mpiexec(), "-n", str(ranks), sys.executable, DRIVER]
    out = subprocess.run(argv, cwd=str(cwd), env=e, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    rows = [json.loads(l[len("RESULT "):]) for l in out.stdout.splitlines() if l.startswith("RESULT ")]
    assert len(rows) == 1, out.stdout[-2000:]
    return rows[0]


def _bdm2_is_archived():
    """BDM2 is an H(div) field of the post-processor once VPP_PWL_BDM2 declares ``hdivFamily = 'bdm2'`` (C10 BDM2, row A4)."""
    from proteus import PostProcessingTools as PPT
    return getattr(PPT.VPP_PWL_BDM2, "hdivFamily", None) == "bdm2"


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("variant,order", [("pwl", "1"), ("pwl-bdm", "1"), ("pwl-bdm2", "2")], ids=["rt0", "bdm1", "bdm2"])
@pytest.mark.parametrize("layout", ["global", "per-rank"])
def test_the_h_div_velocity_of_a_hot_start_is_the_archived_field_bit_for_bit(request, tmp_path, ranks, variant, order, layout):
    if ranks > 1 and _mpiexec() is None:
        pytest.skip("needs mpiexec")
    if variant == "pwl-bdm2" and not _bdm2_is_archived():
        pytest.skip("VPP_PWL_BDM2 does not declare the bdm2 H(div) family yet (row A4, PR c10-bdm2)")
    env = dict(VPP_VARIANT=variant, order=order, **({"PERRANK": "1"} if layout == "per-rank" else {}))
    _run(tmp_path, ranks, PHASE="write", **env)
    rows = _run(tmp_path, ranks, PHASE="hot", **env)
    assert len(rows) == ranks
    assert all(r["owned_bits_equal"] and r["all_bits_equal"] and r["restored"] for r in rows), rows
    # the control: without the restore the field is whatever an un-post-processed velocity gives
    control = _run(tmp_path, ranks, PHASE="hot", NORESTORE="1", **env)
    assert not all(r["all_bits_equal"] for r in control), control


def test_a_global_mesh_without_counts_is_refused_not_dereferenced():
    """The dof-map builders read the global mesh's counts and its subdomain link from the C struct. A hot start's mesh
    (subdomainViewMesh) has no global arrays and used to leave them zero: a P2 hot start from a per-rank archive then
    died with SIGSEGV in buildQuadraticSubdomain2GlobalMappings_2d. The view mesh now completes them
    (cpartitioning.adoptGlobalCounts); a mesh that did not is refused with an error that says so."""
    import numpy as np
    from proteus import Comm, cmeshTools, cpartitioning
    comm = Comm.get()
    empty, sub = cmeshTools.CMesh(), cmeshTools.CMesh()
    z = np.zeros(2, cmeshTools.INDEX_DTYPE)
    with pytest.raises(ValueError, match="no counts and no link"):
        cpartitioning.buildQuadraticLocal2GlobalMappings(comm.comm.tompi4py(), 2, empty, sub, z, z, z, z, z, z, z, z, z, z,
                                                         z, np.zeros((1, 3)))
    cpartitioning.adoptGlobalCounts(empty, sub, 4, 2, 5, 0, 3, 2, 3, 3)
    c = cmeshTools.buildPythonMeshInterfaceNoArrays(empty)
    assert (c[0], c[1], c[2], c[3], c[4]) == (2, 4, 3, 2, 3), c[:11]
    assert (c[5], c[9], c[10]) == (5, 0, 3), c[:11]


@pytest.mark.parametrize("nd", [2, 3])
def test_a_dof_map_on_the_completed_shell_is_the_one_of_the_partitioned_mesh(nd):
    """The P2 dof map built from a global cmesh completed by adoptGlobalCounts (what a hot start's view mesh has) equals the
    one built from the partitioned mesh's own cmesh: numbering, l2g, dof points, counts."""
    import numpy as np
    from proteus import FemTools, MeshTools, cmeshTools, cpartitioning
    if nd == 2:
        mesh = MeshTools.TriangularMesh()
        mesh.generateTriangularMeshFromRectangularGrid(7, 6, 1.0, 1.0)
    else:
        mesh = MeshTools.TetrahedralMesh()
        mesh.generateTetrahedralMeshFromRectangularGrid(4, 4, 4, 1.0, 1.0, 1.0)
    mesh.partitionMesh(nLayersOfOverlap=1, parallelPartitioningType=MeshTools.MeshParallelPartitioningTypes.node)
    space = FemTools.C0_AffineQuadraticOnSimplexWithNodalBasis(mesh.subdomainMesh, nd)
    reference = space.dofMap
    shell = cmeshTools.CMesh()
    cpartitioning.adoptGlobalCounts(shell, mesh.subdomainMesh.cmesh, mesh.nNodes_global, mesh.nElements_global,
                                    mesh.nElementBoundaries_global, mesh.nEdges_global, mesh.nNodes_element,
                                    mesh.nNodes_elementBoundary, mesh.nElementBoundaries_element,
                                    mesh.max_nNodeNeighbors_node)
    complete, mesh.cmesh = mesh.cmesh, shell
    try:
        rebuilt = FemTools.QuadraticLagrangeDOFMap(mesh.subdomainMesh, space.referenceFiniteElement.localFunctionSpace, nd)
    finally:
        mesh.cmesh = complete
    assert rebuilt.nDOF_all_processes == reference.nDOF_all_processes
    assert rebuilt.nDOF_subdomain == reference.nDOF_subdomain
    assert rebuilt.max_dof_neighbors == reference.max_dof_neighbors == 2 * mesh.max_nNodeNeighbors_node
    for name in ("l2g", "subdomain2global", "dof_offsets_subdomain_owned", "lagrangeNodesArray"):
        assert np.array_equal(getattr(rebuilt, name), getattr(reference, name)), name
