"""The H(div) spaces of C8 rounds 7-8 in the archive: write, read, rebuild, compare (C1/C10 round 2).

``hdiv_archive_spaces_mpi.py`` interpolates a smooth field into an H(div) space on a partitioned mesh, writes the mesh and the
dofs (``XdmfWriter.writeFunctionXdmf_Hdiv``) at three steps -- the same mesh twice, then the mesh moved with the space rebuilt
on it -- in every layout the archive supports (global arrays with the mpio and the serial driver, one file per rank) and
rebuilds the fields with ``Archiver.readHdivField`` from the file alone. For ``rt1m`` (RT1 with moment dofs: interior dofs
too) and the other higher order simplex families, and for RT0 on quadrilaterals / hexahedra (``Hdiv_AffineOnCube``: sheared
grid; ``Hdiv_MultilinearOnCube``: randomly perturbed grid), on 1 and 2 ranks, it must

* read back the dof vector that was written, bit for bit;
* evaluate the field and its divergence at 7 random points of every owned element to the bit what the space that was written
  gives (a global archive holds each dof once, as its owner computed it: the comparison uses the owners' dofs);
* write the element-to-dof and sign arrays once: the later steps' names are soft links, also after the mesh moved;
* leave ``.ymf`` documents that validate.

Also: the archive's ``array_step`` writes a group of space arrays when any rank's content differs (and only then), and
``velocityFunction`` of a post-processor is rebuilt on a moved mesh (and kept on a fixed one).
"""
import importlib.util
import json
import os
import shutil
import sys

import pytest

h5py = pytest.importorskip("h5py")

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_output", os.path.join(HERE, "launch_output.py"))
launch_output = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch_output)
HELPER = os.path.join(HERE, "hdiv_archive_spaces_mpi.py")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(ranks, cwd, shape, family, perturb="0.3", part="node"):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", SHAPE=shape, FAMILY=family, PERTURB=perturb, PART_TYPE=part,
               ARCHIVE_DIR=os.path.join(str(cwd), "archive"))
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("PETSC_OPTIONS", "-mat_partitioning_type current")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    out = launch_output.run(argv, cwd=cwd, env=env, timeout=900)
    results = [json.loads(line[len("RESULT "):]) for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert len(results) == 1, out.stdout[-2000:] + out.stderr[-2000:]
    return results[0]


def _check(result, family, ranks, shape):
    rows = result["layouts"]
    assert [r["layout"] for r in rows] == ["mpio", "serial", "per-rank"]
    nd = {"tri": 2, "tet": 3, "quad": 2, "hex": 3}[shape]
    for r in rows:
        assert r["ranks"] == ranks and r["family"] == family, r
        assert r["dof_bits_equal"], r
        assert r["field_bits_equal"], r
        assert r["div_bits_equal"], r
        assert r["field_max_abs_difference"] == 0.0 and r["div_max_abs_difference"] == 0.0, r
        assert r["elements_compared"] > 0, r
        on = "0" if r["layout"] == "per-rank" else ""
        l2g = "hdivl2g%s_%s_s" % (on, family)
        sign = "hdivsign%s_%s_s" % (on, family)
        # written once (step 0); steps 1 and 2 are links, the second after the mesh moved
        assert r["soft_links"] == [l2g + "1", l2g + "2", sign + "1", sign + "2"], r
        assert sum(n.startswith("hdiv_field") for n in r["names"]) == 3, r["names"]
        # one dof per face per function of the face (RT0 1, BDM1 nd, RT1/rt1m nd + interior, ...) of the reference element
        assert r["dim"] > 0
        # the nodes were written again at step 2 (the mesh moved), the connectivity once
        nodes = [n for n in r["nodes_written"] if n.startswith("nodes")]
        elements = [n for n in r["nodes_written"] if n.startswith("elements")]
        assert len(nodes) == 2 and len(elements) == 1, r["nodes_written"]
        assert r["ymf_validated"], r
    # the archive's decision about a group of space arrays
    assert result["array_step"] == [[0, True], [0, False], [2, True], [2, False], [4, True], [5, True]], result["array_step"]
    vpp = result["vpp"]
    if vpp is not None:
        assert vpp["space_kept_on_fixed_mesh"] and vpp["space_rebuilt_on_moved_mesh"], vpp
        assert vpp["dofs_equal_fresh_space"], vpp
        assert vpp["stale_space_difference"] > 1.0e-6, vpp      # the negative control: a stale space is wrong


CASES = [("tri", "rt1m", "0"), ("tet", "rt1m", "0"), ("tri", "rt1", "0"), ("tri", "bdm2", "0"), ("tri", "rt0", "0"),
         ("tri", "bdm1", "0"), ("tet", "rt0", "0"),
         ("quad", "rt0", "0"), ("quad", "rt0", "0.3"), ("hex", "rt0", "0"), ("hex", "rt0", "0.15")]
IDS = ["%s-%s%s" % (c[0], c[1], "-perturbed" if c[2] != "0" else "") for c in CASES]


def _family(shape, family):
    return family + ("_cube" if shape in ("quad", "hex") else "")


@pytest.mark.parametrize("shape,family,perturb", CASES, ids=IDS)
def test_a_serial_archive_rebuilds_the_hdiv_field_bitwise(tmp_path, shape, family, perturb):
    _check(_run(1, tmp_path, shape, family, perturb), _family(shape, family), 1, shape)


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("shape,family,perturb", CASES, ids=IDS)
def test_two_ranks_archive_rebuilds_the_hdiv_field_bitwise(tmp_path, shape, family, perturb):
    _check(_run(2, tmp_path, shape, family, perturb), _family(shape, family), 2, shape)


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("shape,family,perturb", [("tri", "rt1m", "0"), ("hex", "rt0", "0.15")], ids=["tri-rt1m", "hex-rt0-perturbed"])
def test_two_ranks_element_partition_archive_rebuilds_the_hdiv_field_bitwise(tmp_path, shape, family, perturb):
    _check(_run(2, tmp_path, shape, family, perturb, part="element"), _family(shape, family), 2, shape)
