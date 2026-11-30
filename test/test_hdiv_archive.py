"""The H(div) velocity of a post-processor in the archive: write, read, rebuild, compare (C10).

``hdiv_archive_mpi.py`` solves the heterogeneous Poisson problem of test/post_processing, archives the post-processed
velocity with ``vpp.archiveVelocityValues`` (which writes the dofs of ``velocityFunction``: the dof vector, the element-to-dof
map and the face signs) in every layout the archive supports (global arrays with the mpio and the serial driver, one file per
rank), at two steps (the second reuses the first one's static mesh arrays), and rebuilds the field from the file alone with
``Archiver.readHdivField``. For RT0 and BDM1, on 1 and 2 ranks, it must

* read back the dof vector that was written, bit for bit;
* evaluate, at 7 random points of every owned element, to the bit what ``Hdiv_AffineOnSimplex.evaluate`` gives for the
  field that was written (a global archive holds each dof once, as its owner computed it: the comparison uses the owners' dofs;
  the rank's own round-off different copies are the reported ``vs_rank_copy``);
* name the arrays it adds, and write the mesh-side arrays once (the second step's names are links to the first's).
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
HELPER = os.path.join(HERE, "hdiv_archive_mpi.py")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(ranks, cwd, variant):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", VPP_VARIANT=variant, VPP_ORDER="1", VPP_OVERLAP="1", VPP_SPACE="c0",
               VPP_NN="13", VPP_PROBLEM="smooth", ARCHIVE_DIR=os.path.join(str(cwd), "archive"))
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    out = launch_output.run(argv, cwd=cwd, env=env, timeout=900)
    results = [json.loads(line[len("RESULT "):]) for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert len(results) == 1, out.stdout[-2000:] + out.stderr[-2000:]
    return results[0]


def _check(results, family, ranks):
    assert [r["layout"] for r in results] == ["mpio", "serial", "per-rank"]
    for r in results:
        assert r["ranks"] == ranks and r["family"] == family, r
        assert r["owned_dofs_known"], r                    # every dof a rank owns got a value from an owned element
        assert r["dof_bits_equal"], r
        assert r["field_bits_equal"], r
        assert r["field_max_abs_difference"] == 0.0, r
        assert r["elements_compared"] == 2 * 288, r        # every element, both steps
        assert r["vs_rank_copy"] < 1.0e-12, r
        names = r["hdiv_names"]
        stem = "velocity_vpp_0_hdiv_" + family
        on = "0" if r["layout"] == "per-rank" else ""
        assert any(n.startswith("hdivl2g" + on + "_" + family + "_s0") for n in names), names
        assert any(n.startswith("hdivsign" + on + "_" + family + "_s0") for n in names), names
        assert sum(n.startswith(stem) for n in names) == 2, names
        assert r["soft_links"] == ["hdivl2g" + on + "_" + family + "_s1", "hdivsign" + on + "_" + family + "_s1"], r
        # the arrays that carry the field are smaller than the velocity values at the element vertices
        dofs = sum(v for k, v in r["bytes"].items() if k.startswith(stem))
        assert 0 < dofs < r["velocity_vertex_bytes"], r


@pytest.mark.parametrize("variant,family", [("pwl", "rt0"), ("pwl-bdm", "bdm1")])
def test_a_serial_archive_rebuilds_the_hdiv_velocity_bitwise(tmp_path, variant, family):
    _check(_run(1, tmp_path, variant), family, 1)


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("variant,family", [("pwl", "rt0"), ("pwl-bdm", "bdm1")])
def test_two_ranks_archive_rebuilds_the_hdiv_velocity_bitwise(tmp_path, variant, family):
    _check(_run(2, tmp_path, variant), family, 2)
