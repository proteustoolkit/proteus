"""
The lowest-order Nedelec space ``n0`` (C8 round 9) as a FemTools space (`HcurlOnSimplex`, `EdgeDOFMap`,
`Hcurl_AffineOnSimplex`) on triangles and tetrahedra: tangential continuity, the global edge orientation, exactness
of the interpolant and of the curl, the exact sequence with P1, interpolation orders, serial and 2 ranks.

A dof is the circulation of the field along an edge, along the global tangent (smaller to larger *global* vertex
number). Two elements, and two ranks, must choose the same direction; `hcurl_dofmap_mpi.py` checks on each rank's
subdomain (ghost elements included), with the local vertex orders as generated and scrambled independently on each
rank:

* for generic dof values the tangential component is continuous across every face (round-off) while the normal
  component jumps (the space is H(curl), not H1); without the orientation rule the tangential component jumps
  (negative control);
* a field of the space (a + b x x) is interpolated exactly, with its curl; the dofs of that interpolant carry the
  same value on every rank that holds the edge;
* the gradient of a P1 function is a field of the space whose dofs are the end differences, and its curl is 0.

This file adds what needs all ranks together: the global dof count (the edge count), the owned blocks tiling the global range,
the dof table being the serial one, and the interpolation orders (1 for the field and for its curl).
"""
import importlib.util
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_output", os.path.join(HERE, "launch_output.py"))
launch_output = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch_output)
HELPER = os.path.join(HERE, "hcurl_dofmap_mpi.py")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(ranks, cwd, shape, part="node", layers=1, rates=False):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    env.update(SHAPE=shape, PART_TYPE=part, NLAYERS=str(layers), OUT=str(cwd), RATES="1" if rates else "0")
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    out = launch_output.run(argv, cwd=cwd, env=env, timeout=1800)
    results = [json.load(open(os.path.join(cwd, f))) for f in sorted(os.listdir(cwd)) if f.startswith("result_")]
    rate_rows = [json.loads(line[len("RATES "):]) for line in out.stdout.splitlines() if line.startswith("RATES ")]
    assert results, out.stdout[-2000:] + out.stderr[-2000:]
    return results, rate_rows


def _check_rank_results(results, shape):
    """What every rank must satisfy on its own subdomain."""
    for r in results:
        tag = "rank %d %s scrambled=%s" % (r["rank"], shape, r["scrambled"])
        assert r["nAll"] == r["nAll_expected"], tag
        assert r["dim"] == (3 if shape == "tri" else 6), tag
        assert r["s2g_injective"] and r["owned_first"] and r["ghosts_not_owned"] and r["l2g_dtype_ok"], tag
        assert r["unused_dofs"] == 0, tag
        assert r["defect"] < 1.0e-13, tag
        assert r["nFaces2"] > 0, tag
        assert r["tangential_jump"] < 1.0e-11, "%s: tangential jump %g" % (tag, r["tangential_jump"])
        assert r["normal_jump"] > 1.0e-1, tag                        # H(curl), not H1
        if r["scrambled"]:                                           # the generated order is the global one in serial
            assert r["negative_signs"] > 0, tag
            assert r["tangential_jump_unoriented"] > 1.0e-1, tag     # negative control
        assert r["field_dof_defect"] < 1.0e-13 and r["field_error"] < 1.0e-12, tag
        if not r["scrambled"]:
            assert (r["space_class"], r["continuity"], r["family"], r["order"]) == ("Hcurl_AffineOnSimplex", "Hcurl", "n0", 0), tag
            assert r["space_nDOF"] == r["nDOF"] == r["function_dofs"], tag
            assert r["all_known"] and r["same_as_bare_map"], tag
            assert r["interpolation_defect"] < 1.0e-13 and r["interpolation_error"] < 1.0e-12, tag
            assert r["curl_error"] < 1.0e-11, tag
            assert r["gradient_error"] < 1.0e-12 and r["curl_grad"] < 1.0e-11, tag


def _global_table(cwd, shape, scrambled, ranks):
    """(points, values) per global dof, after checking that the ranks holding a dof agree on both."""
    tables = [np.load(os.path.join(str(cwd), "%s_%d_r%d.npz" % (shape, int(scrambled), r))) for r in range(ranks)]
    n = int(max(t["s2g"].max() for t in tables)) + 1
    x = np.full((n, 6), np.nan)
    v = np.full((n,), np.nan)
    owned = 0
    for t in tables:
        s2g = t["s2g"]
        seen = ~np.isnan(v[s2g])
        assert np.abs(x[s2g[seen]] - t["x"][seen]).max(initial=0.0) < 1.0e-13, "ranks disagree on the midpoint or tangent of a shared dof"
        assert np.abs(v[s2g[seen]] - t["dof"][seen]).max(initial=0.0) < 1.0e-13, \
            "ranks disagree on the value of a shared dof (on the edge's direction) by %g" % np.abs(v[s2g[seen]] - t["dof"][seen]).max()
        x[s2g] = t["x"]
        v[s2g] = t["dof"]
        owned += int(t["nOwned"])
    assert not np.isnan(v).any(), "a global dof is on no rank"
    assert owned == n, "owned blocks do not tile the global dofs: %d != %d" % (owned, n)
    return x, v


def _sorted(x, v):
    order = np.lexsort(np.round(x, 9).T[::-1])
    return x[order], v[order]


@pytest.mark.parametrize("shape", ["tri", "tet"])
def test_serial_and_interpolation_orders(tmp_path, shape):
    results, rates = _run(1, tmp_path, shape, rates=True)
    _check_rank_results(results, shape)
    assert sorted(r["scrambled"] for r in results) == [False, True]
    assert len(rates) == 1
    r = rates[0]
    # lowest order: the interpolant of a smooth field and its curl (the L2 projection of the curl onto the constants) both converge at 1
    assert abs(r["L2_rate"] - 1.0) < 0.1, r
    assert abs(r["curl_rate"] - 1.0) < 0.1, r


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("shape,part", [("tri", "node"), ("tri", "element"), ("tet", "node"), ("tet", "element")])
def test_two_ranks_are_conforming_and_span_the_serial_space(tmp_path, shape, part):
    (tmp_path / "1").mkdir()
    (tmp_path / "2").mkdir()
    serial, _ = _run(1, tmp_path / "1", shape, part)
    parallel, _ = _run(2, tmp_path / "2", shape, part)
    _check_rank_results(parallel, shape)
    assert {r["rank"] for r in parallel} == {0, 1}
    # the partition exercises what the rule is for: on some rank the subdomain-local vertex numbers order an edge's
    # endpoints differently from the global ones (a direction taken from local numbers would differ between ranks)
    assert max(r["edges_local_order_differs_from_global"] for r in parallel) > 0
    for scrambled in (False, True):
        nAll = {r["nAll"] for r in serial + parallel if r["scrambled"] == scrambled}
        assert len(nAll) == 1, "global dof count differs between serial and 2 ranks: %s" % (nAll,)
        offsets = {tuple(r["offsets"]) for r in parallel if r["scrambled"] == scrambled}
        assert len(offsets) == 1 and list(offsets)[0][-1] == list(nAll)[0]
        xs, vs = _sorted(*_global_table(tmp_path / "1", shape, scrambled, 1))
        xp, vp = _sorted(*_global_table(tmp_path / "2", shape, scrambled, 2))
        assert xs.shape == xp.shape == (list(nAll)[0], 6)
        # the same dofs (midpoint and tangent) with the same values: the numbering differs between serial and parallel,
        # the space and the direction of every edge do not
        assert np.abs(xs - xp).max() < 1.0e-12
        assert np.abs(vs - vp).max() < 1.0e-12
        assert np.abs(np.diff(xs[:, :3], axis=0)).max(axis=1).min() > 1.0e-6     # one dof per edge midpoint
