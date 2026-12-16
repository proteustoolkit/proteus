"""C27 round 6 (b): a space that first appears at a later step.

``Mesh_c0p2`` is first archived at step 2 of 4, written by proteus at 1 and 2 ranks, global and per subdomain, read
by ymf format 2 (the early instants lack it, the late ones hold it, in document order) and converted by ``ymf2xmf``
(one temporal collection per space, the late one with its two steps only), and the document assembled from the
HDF5 file is the one the run wrote.
"""
import os
import subprocess
import sys
import textwrap

import pytest

h5py = pytest.importorskip("h5py")
ymf_archive = pytest.importorskip("ymf.archive")
if getattr(ymf_archive, "ARCHIVE_FORMAT_VERSION", 1) < 2:
    pytest.skip("needs a ymf with archive format 2", allow_module_level=True)

from proteus import Archiver  # noqa: E402

# CI's --import-mode=importlib does not put this directory on sys.path; the launcher helper of a sibling test is reused
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_hotstart_predictor import MPIEXEC, needs_mpi  # noqa: E402

RANK_SCRIPT = textwrap.dedent('''
    import os, shutil
    import numpy as np
    from proteus import Comm
    Comm.init()
    comm = Comm.get()
    rank, size = comm.rank(), comm.size()
    global_sync = os.environ["GLOBAL_SYNC"] == "1"
    datadir = os.environ["DATADIR"]
    if rank == 0:
        shutil.rmtree(datadir, ignore_errors=True)
        os.makedirs(datadir, exist_ok=True)
    comm.barrier()
    from proteus import Archiver
    ar = Archiver.XdmfArchive(datadir, "late", global_sync=global_sync)
    comm_world = comm.comm.tompi4py()
    n_elements, n_nodes = 4 + rank, 6 + rank
    node_offsets = np.concatenate(([0], np.cumsum(comm_world.allgather(n_nodes)))).astype("i")
    element_offsets = np.concatenate(([0], np.cumsum(comm_world.allgather(n_elements)))).astype("i")
    n_nodes_global, n_elements_global = int(node_offsets[-1]), int(element_offsets[-1])
    elements = np.array([[i % n_nodes, (i + 1) % n_nodes, (i + 2) % n_nodes] for i in range(n_elements)], dtype="i")
    nodes = np.zeros((n_nodes, 3), "d")
    nodes[:, 0] = node_offsets[rank] + np.arange(n_nodes)
    #"Mesh" at every step; "Mesh_c0p2" first at step 2
    for tCount, t in enumerate([0.0, 0.5, 1.0, 1.5]):
        for name, first in (("Mesh Spatial_Domain", 0), ("Mesh_c0p2", 2)):
            if tCount < first:
                continue
            tag = name.replace(" ", "_")
            collection = ar.domain.collection(name)
            grid = ar.write_grid(collection, "Grid_p%d" % rank, t, tCount)
            if global_sync:
                ar.write_topology(grid, "Triangle", n_elements_global, [n_elements_global, 3],
                                  "elements_%s_t%d" % (tag, tCount), "elements%d" % tCount, dtype="i")
                ar.write_geometry(grid, [n_nodes_global, 3], "nodes_%s_t%d" % (tag, tCount), "nodes%d" % tCount,
                                  dtype="d")
                ar.create_dataset_sync("elements_%s_t%d" % (tag, tCount), offsets=element_offsets,
                                       data=elements + node_offsets[rank])
                ar.create_dataset_sync("nodes_%s_t%d" % (tag, tCount), offsets=node_offsets, data=nodes)
                ar.write_field(grid, "u", np.arange(n_nodes, dtype="d"), tCount, dimensions=[n_nodes_global],
                               sync_offsets=node_offsets, sync_data=np.arange(n_nodes, dtype="d"),
                               dataset="u_%s_t%d" % (tag, tCount))
            else:
                ar.write_topology(grid, "Triangle", n_elements, [n_elements, 3],
                                  "elements_%s_p%d_t%d" % (tag, rank, tCount), "elements%d" % tCount, dtype="i")
                ar.write_geometry(grid, [n_nodes, 3], "nodes_%s_p%d_t%d" % (tag, rank, tCount), "nodes%d" % tCount,
                                  dtype="d")
                ar.create_dataset_async("elements_%s_p%d_t%d" % (tag, rank, tCount), data=elements)
                ar.create_dataset_async("nodes_%s_p%d_t%d" % (tag, rank, tCount), data=nodes)
                ar.write_field(grid, "u", np.arange(n_nodes, dtype="d"), tCount, dimensions=[n_nodes],
                               dataset="u_%s_p%d_t%d" % (tag, rank, tCount))
        ar.sync()
    ar.close()
    comm.barrier()
    if rank == 0:
        print("OBSERVED_SIZE=%d" % size)
''')


def run_ranks(tmp_path, ranks, global_sync):
    datadir = str(tmp_path / "late")
    env = dict(os.environ, GLOBAL_SYNC="1" if global_sync else "0", DATADIR=datadir,
               OMPI_MCA_rmaps_base_oversubscribe="1", PRTE_MCA_rmaps_default_mapping_policy=":oversubscribe")
    cmd = [sys.executable, "-c", RANK_SCRIPT]
    if MPIEXEC:
        cmd = [MPIEXEC, "-n", str(ranks)] + cmd
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert "OBSERVED_SIZE=%d" % ranks in result.stdout
    return datadir


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=needs_mpi)])
@pytest.mark.parametrize("global_sync", [True, False], ids=["global", "per_subdomain"])
def test_a_space_first_archived_at_step_2_is_read_and_converted(tmp_path, ranks, global_sync):
    from ymf.archive import read_ymf, space_names
    from ymf.cli import ymf2xmf
    from ymf.xdmf import read_xdmf
    import xml.etree.ElementTree as ET

    datadir = run_ranks(tmp_path, ranks, global_sync)
    domain, _ = read_ymf(os.path.join(datadir, "late.ymf"))
    assert [i["time"] for i in domain["times"]] == [0.0, 0.5, 1.0, 1.5]
    assert [list(i["spaces"]) for i in domain["times"]] == [["Mesh Spatial_Domain"]] * 2 + [
        ["Mesh Spatial_Domain", "Mesh_c0p2"]] * 2
    assert space_names(domain) == ["Mesh Spatial_Domain", "Mesh_c0p2"]
    for instant in domain["times"][2:]:
        space = instant["spaces"]["Mesh_c0p2"]
        if global_sync:
            assert "spatial_collection" not in space
            assert space["attributes"][0]["data_item"]["dimensions"] == [sum(6 + r for r in range(ranks))]
        else:
            assert [g["name"] for g in space["spatial_collection"]] == ["Grid_p%d" % r for r in range(ranks)]
    # ymf2xmf: one temporal collection per space, the late one with its two steps only
    xmf = ymf2xmf(os.path.join(datadir, "late.ymf"))
    temporal = [g for g in ET.parse(str(xmf)).getroot().iter("Grid") if g.get("CollectionType") == "Temporal"]
    assert [g.get("Name") for g in temporal] == ["Mesh Spatial_Domain", "Mesh_c0p2"]
    for grid, expected in zip(temporal, ([0.0, 0.5, 1.0, 1.5], [1.0, 1.5])):
        assert [float(t.get("Value")) for t in grid.iter("Time")] == expected
        per_step = [len(g.findall("Grid")) for g in grid.findall("Grid")]
        assert per_step == [0 if global_sync else ranks] * len(expected)
    # and the .xmf reads back as the same two series
    again, _ = read_xdmf(str(xmf))
    assert [list(i["spaces"]) for i in again["times"]] == [list(i["spaces"]) for i in domain["times"]]
    # the document assembled from the .h5 is the one the run wrote
    assembled = Archiver.readArchiveDomain("late", datadir)
    assert [list(i["spaces"]) for i in assembled["times"]] == [list(i["spaces"]) for i in domain["times"]]


