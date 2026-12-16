"""
Nedelec spaces above order 0 on 1, 2 and 4 ranks (C8 round 11), through ``hcurl_nedelec_mpi.py``:

* the dof table (identity of a dof: entity centroid and slot in the entity's global frame; its value) is the serial one, the
  owned blocks tile the global range, ghost elements and scrambled per-rank vertex orders included; the tangential trace is
  continuous across every face of every rank's subdomain; the interpolant of a field of the space has the same dofs on every rank;
* a curl-curl + mass problem solved through PETSc (assembly on the owned elements, MUMPS or CG + ASM) on 2 and 4 ranks gives the
  serial solution (the dof table of the solution), with the same L2 errors of u and curl u.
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
HELPER = os.path.join(HERE, "hcurl_nedelec_mpi.py")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()
pytestmark = pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")


def _run(ranks, cwd, **env_extra):
    cwd.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    env.update({k: str(v) for k, v in env_extra.items()}, OUT=str(cwd))
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    out = launch_output.run(argv, cwd=str(cwd), env=env, timeout=1800)
    results = [json.load(open(os.path.join(cwd, f))) for f in sorted(os.listdir(cwd)) if f.startswith("result_")]
    assert len(results) == ranks, out.stdout[-2000:] + out.stderr[-2000:]
    return results


def _merge(cwd, prefix, ranks):
    """(keys, values) per global dof, after checking that the ranks that hold a dof agree on both."""
    tables = [np.load(os.path.join(str(cwd), "%s_r%d.npz" % (prefix, r))) for r in range(ranks)]
    n = int(max(t["s2g"].max() for t in tables)) + 1
    x = np.full((n, 4), np.nan)
    v = np.full((n,), np.nan)
    owned = 0
    for t in tables:
        s2g = t["s2g"]
        seen = ~np.isnan(v[s2g])
        assert np.abs(x[s2g[seen]] - t["key"][seen]).max(initial=0.0) < 1.0e-13, "ranks disagree on the identity of a shared dof"
        assert np.abs(v[s2g[seen]] - t["dof"][seen]).max(initial=0.0) < 1.0e-13, "ranks disagree on the value of a shared dof"
        x[s2g] = t["key"]
        v[s2g] = t["dof"]
        owned += int(t["nOwned"]) if prefix == "table" else len(s2g)
    assert not np.isnan(v).any(), "a global dof is on no rank"
    assert owned == n, "owned blocks do not tile the global dofs: %d != %d" % (owned, n)
    order = np.lexsort(np.round(x, 9).T[::-1])
    return x[order], v[order]


def _fields(cwd, ranks):
    """Points, field and curl of the owned elements of all ranks, sorted by point."""
    parts = [np.load(os.path.join(str(cwd), "field_r%d.npz" % r)) for r in range(ranks)]
    p = np.vstack([q["pts"] for q in parts])
    u = np.vstack([q["u"] for q in parts])
    c = np.vstack([q["c"] for q in parts])
    order = np.lexsort(np.round(p, 9).T[::-1])
    return p[order], u[order], c[order]


CASES = [(2, "n1"), (2, "n2_1"), (2, "n2_2"), (3, "n1"), (3, "n2_1"), (3, "n2_2")]
SIZE = {2: 7, 3: 4}


def _check_table_rank(r, tag):
    assert r["nAll"] == r["nAll_expected"], tag
    assert r["s2g_injective"] and r["owned_first"] and r["ghosts_not_owned"], tag
    assert r["unused_dofs"] == 0 and r["defect"] < 1.0e-13, tag
    assert r["tangential_jump"] < 1.0e-11, "%s: tangential jump %g" % (tag, r["tangential_jump"])
    assert r["normal_jump"] > 1.0e-1, tag
    assert r["tangential_jump_unoriented"] > 1.0e-1, tag                  # negative control (the vertex orders are scrambled)
    assert r["frames_nontrivial"] > 0, tag
    assert r["all_known"] and r["interpolation_defect"] < 1.0e-12 and r["interpolation_error"] < 1.0e-11, tag


@pytest.mark.parametrize("nd,family", CASES)
@pytest.mark.parametrize("part", ["node", "element"])
def test_dof_table_on_2_ranks_is_the_serial_one(tmp_path, nd, family, part):
    kw = dict(ND=nd, FAMILY=family, N=SIZE[nd], PART_TYPE=part, MODE="table")
    serial = _run(1, tmp_path / "1", **kw)
    parallel = _run(2, tmp_path / "2", **kw)
    for r in serial + parallel:
        _check_table_rank(r, "%s %s %s rank %d/%d" % (nd, family, part, r["rank"], r["size"]))
    assert max(r["edges_local_order_differs_from_global"] for r in parallel) > 0
    xs, vs = _merge(tmp_path / "1", "table", 1)
    xp, vp = _merge(tmp_path / "2", "table", 2)
    assert xs.shape == xp.shape and np.abs(xs - xp).max() < 1.0e-13
    assert np.abs(vs - vp).max() < 1.0e-13


@pytest.mark.parametrize("nd,family", CASES)
def test_dof_table_on_4_ranks(tmp_path, nd, family):
    kw = dict(ND=nd, FAMILY=family, N=SIZE[nd], PART_TYPE="element", MODE="table")
    serial = _run(1, tmp_path / "1", **kw)
    parallel = _run(4, tmp_path / "4", **kw)
    for r in parallel:
        _check_table_rank(r, "%s %s rank %d/4" % (nd, family, r["rank"]))
    xs, vs = _merge(tmp_path / "1", "table", 1)
    xp, vp = _merge(tmp_path / "4", "table", 4)
    assert xs.shape == xp.shape and np.abs(xs - xp).max() < 1.0e-13 and np.abs(vs - vp).max() < 1.0e-13


SOLVE = [(2, "n1", 9), (2, "n2_2", 9), (3, "n1", 5), (3, "n2_1", 5), (3, "n2_2", 4)]


@pytest.mark.parametrize("nd,family,n", SOLVE)
@pytest.mark.parametrize("ranks,layers,solver", [(2, 0, "direct"), (4, 1, "direct"), (4, 0, "iter")])
def test_petsc_curl_curl_solve_equals_serial(tmp_path, nd, family, n, ranks, layers, solver):
    kw = dict(ND=nd, FAMILY=family, N=n, PART_TYPE="element", MODE="solve", SOLVER=solver, LAYERS=layers, SCRAMBLE=1)
    serial = _run(1, tmp_path / "1", **dict(kw, SOLVER="direct"))
    parallel = _run(ranks, tmp_path / "p", **kw)
    s = serial[0]
    assert s["residual"] < 1.0e-9 * max(1.0, s["rhs_norm"])
    for r in parallel:
        assert r["residual"] < (1.0e-8 if solver == "iter" else 1.0e-9) * max(1.0, r["rhs_norm"]), r
        assert r["nAll"] == s["nAll"]
        assert abs(r["err_u"] - s["err_u"]) < 1.0e-9 * s["err_u"] + 1.0e-12, (r["err_u"], s["err_u"])
        assert abs(r["err_curl"] - s["err_curl"]) < 1.0e-9 * s["err_curl"] + 1.0e-12
    fs, fp = _fields(tmp_path / "1", 1), _fields(tmp_path / "p", ranks)
    assert fs[0].shape == fp[0].shape and np.abs(fs[0] - fp[0]).max() < 1.0e-12          # the same points
    tol = 1.0e-7 if solver == "iter" else 1.0e-9
    du = np.abs(fs[1] - fp[1]).max() / np.abs(fs[1]).max()
    dc = np.abs(fs[2] - fp[2]).max() / np.abs(fs[2]).max()
    assert du < tol and dc < tol, (du, dc)
    print("solve", nd, family, n, ranks, "dofs", s["nAll"], "err_u", s["err_u"], "err_curl", s["err_curl"], "rel diff u", du, "curl", dc)
