"""
Lowest-order Nedelec space on quadrilaterals and hexahedra: `FemTools.Hcurl_MultilinearOnCube`, `HcurlOnCube`,
`HcurlSpaces.HcurlCubeSpace` (C8 round 10). `hcurl_cube_mpi.py` is the driver.

The basis is the covariant Piola image J(xi)^{-T} phihat(xi) of the reference functions of Q_{0,1} x Q_{1,0} (and
Q_{0,1,1} x Q_{1,0,1} x Q_{1,1,0}) with the Jacobian at the point; the dof is the circulation along a (straight) edge
along the global tangent of the simplex rule (`EdgeDOFMap`, the smaller to the larger global vertex number). What is
checked:

* the reference space: dual basis, tangential component 0 on the other edges, the curl against finite differences;
* the tangential component is continuous across every face of a randomly perturbed mesh (1e-14; the normal component
  and the unoriented map jump by O(1)), serial = 2 and 4 ranks on the dof values (node and element partition);
* the curl of the field is the finite-difference curl of the physical function on distorted elements (the covariant map
  commutes with the curl for the multilinear map too), and on a parallelogram / parallelepiped the basis and curls are
  those of the constant-J rule of the simplex space;
* the exact sequence pairwise: curl(grad u) = 0 and the field of the dofs of grad u is the gradient of the isoparametric Q1
  function (whatever the element); the circulations around the faces are the dofs of an RT0 field
  (`Hdiv_MultilinearOnCube`) that agrees from both sides of every face and equals the curl (3D), whose divergence is 0;
  in 2D the circulation around a cell is the integral of the curl;
* the rates of the interpolant and of the L2 projection: 1 on the affine mesh and the smoothly warped mesh (cells
  asymptotically parallelograms); on a randomly perturbed mesh the L2 rate is still 1 (the constants are in the space on
  every multilinear quadrilateral and hexahedron: dJ/dxi_a is constant in xi_a and multilinear in the others) but the curl
  is not approximated: on quadrilaterals it is the best approximation of curl f by c / det J on each cell (the limit of
  the space, as the divergence of RT0), on hexahedra it degrades.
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
HELPER = os.path.join(HERE, "hcurl_cube_mpi.py")
RANDOM = {"quad": 0.3, "hex": 0.15}


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        if os.path.exists(os.path.join(bindir, name)):
            return os.path.join(bindir, name)
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(ranks, cwd, shape, perturb, warp=0.0, shear=0, part="node", rates=False):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    env.update(SHAPE=shape, PART_TYPE=part, PERTURB=str(perturb), WARP=str(warp), SHEAR=str(shear), OUT=str(cwd),
               RATES="1" if rates else "0")
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    out = launch_output.run(argv, cwd=cwd, env=env, timeout=1800)
    results = [json.load(open(os.path.join(cwd, f))) for f in sorted(os.listdir(cwd)) if f.startswith("result_")]
    rate_rows = [json.loads(line[len("RATES "):]) for line in out.stdout.splitlines() if line.startswith("RATES ")]
    assert results, out.stdout[-2000:] + out.stderr[-2000:]
    return results, rate_rows


def _check(results, shape, perturb):
    for r in results:
        tag = "rank %d %s perturb %g" % (r["rank"], shape, perturb)
        assert r["space_class"] == "Hcurl_MultilinearOnCube" and r["nAll"] > 0, tag
        assert r["defect"] < 1.0e-12, tag
        assert r["tangential_jump"] < 1.0e-11, "%s: tangential jump %g" % (tag, r["tangential_jump"])
        assert r["tangential_jump_unoriented"] > 1.0e-1 and r["normal_jump"] > 1.0e-1 and r["negative_signs"] > 0, tag
        assert r["constant_field_error"] < 1.0e-12, tag             # the constants are in the space on any multilinear cell
        assert r["curl_fd"] < 1.0e-6 * r["curl_scale_fd"], tag     # the curl against a finite-difference curl (FD error 1e-8 relative)
        assert r["curl_grad"] < 1.0e-12 and r["grad_is_gradient"] < 1.0e-12 * (1 + r["grad_scale"]), tag
        if shape == "quad":
            assert r["stokes_2d"] < 1.0e-12, tag
        else:
            assert r["stokes_face_agreement"] < 1.0e-12 * (1 + r["stokes_scale"]), tag
            assert r["curl_is_rt0"] < 1.0e-12 * (1 + r["curl_scale"]), tag
            assert r["div_curl"] < 1.0e-11 * (1 + r["curl_scale"]), tag
        if perturb > 0.0:
            assert r["min_detJ_over_max"] < 0.9, tag               # the elements are not parallelograms


@pytest.mark.parametrize("shape,perturb,warp,shear", [("quad", 0.0, 0.0, 1), ("quad", 0.0, 0.08, 0), ("quad", 0.3, 0.0, 0),
                                                      ("hex", 0.0, 0.0, 1), ("hex", 0.0, 0.08, 0), ("hex", 0.15, 0.0, 0)])
def test_continuity_sequence_and_rates(tmp_path, shape, perturb, warp, shear):
    results, rates = _run(1, tmp_path, shape, perturb, warp, shear, rates=True)
    _check(results, shape, perturb)
    assert len(rates) == 1
    r, e = rates[0]["rates"], rates[0]["errors"]
    for step in r:       # interpolation and L2 projection of the field: 1 on every mesh, perturbed included
        assert abs(step["L2"] - 1.0) < 0.1 and abs(step["proj_L2"] - 1.0) < 0.1, step
    if perturb == 0.0:   # affine or smoothly warped: the curl of the interpolant converges at 1
        for step in r:
            assert abs(step["curl"] - 1.0) < 0.1, step
    elif shape == "quad":    # random perturbation: the curl is the best c / det J (the limit of the space) and does not converge
        assert r[-1]["curl"] < 0.5, r
        assert abs(e[-1]["curl"] - e[-1]["curl_best"]) < 0.05 * e[-1]["curl_best"], e[-1]
    else:
        assert r[-1]["curl"] < 0.7, r
    if perturb == 0.0 and warp == 0.0:       # parallelograms / parallelepipeds: the constant-J rule
        for x in results:
            assert x["affine_values"] < 1.0e-12 and x["affine_curls"] < 1.0e-11, x


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("shape,part,nranks", [("quad", "node", 2), ("quad", "element", 2), ("hex", "node", 2), ("hex", "element", 2),
                                               ("quad", "element", 4), ("hex", "element", 4)])
def test_ranks_are_conforming_and_equal_the_serial_dofs(tmp_path, shape, part, nranks):
    (tmp_path / "1").mkdir()
    (tmp_path / "2").mkdir()
    perturb = RANDOM[shape]
    serial, _ = _run(1, tmp_path / "1", shape, perturb, part=part)
    parallel, _ = _run(nranks, tmp_path / "2", shape, perturb, part=part)
    _check(parallel, shape, perturb)
    assert {r["rank"] for r in parallel} == set(range(nranks))
    assert {r["nAll"] for r in serial + parallel} == {serial[0]["nAll"]}
    assert sum(r["nOwned"] for r in parallel) == serial[0]["nAll"]

    def table(cwd, ranks):
        tag = "%s_%g_%g_%d" % (shape, perturb, 0.0, 0)
        ts = [np.load(os.path.join(str(cwd), "table_%s_r%d.npz" % (tag, r))) for r in range(ranks)]
        n = int(max(t["s2g"].max() for t in ts)) + 1
        x, v = np.full((n, 7), np.nan), np.full((n,), np.nan)
        for t in ts:
            seen = ~np.isnan(v[t["s2g"]])
            assert np.abs(v[t["s2g"][seen]] - t["dof"][seen]).max(initial=0.0) < 1.0e-13, "ranks disagree on a shared dof value"
            x[t["s2g"]], v[t["s2g"]] = t["x"], t["dof"]
        o = np.lexsort(np.round(x, 9).T[::-1])
        return x[o], v[o]

    xs, vs = table(tmp_path / "1", 1)
    xp, vp = table(tmp_path / "2", nranks)
    assert np.abs(xs - xp).max() < 1.0e-12 and np.abs(vs - vp).max() < 1.0e-12


@pytest.mark.parametrize("d", [2, 3])
def test_reference_space(d):
    from proteus.HcurlSpaces import HcurlCubeSpace
    sp = HcurlCubeSpace(d)
    assert sp.dim == (4 if d == 2 else 12) and sp.order == 0
    s, w = sp.edge_rule()
    M = np.zeros((sp.dim, sp.dim))
    for k, (a, b) in enumerate(sp.edges):                 # sigma_k(phi_j) = delta_kj, the circulation from a to b
        t = sp.vertices[b] - sp.vertices[a]
        v = sp.tabulate(sp.vertices[a][None] + s[:, None] * t[None]).values
        M[k] = np.einsum("q,qjd,d->j", w, v, t)
    assert np.abs(M - np.eye(sp.dim)).max() < 1.0e-14
    rs = np.random.RandomState(d)
    x = rs.uniform(-1, 1, size=(6, d))
    h = 1.0e-6
    c = sp.tabulate(x).grads
    D = np.zeros((6, sp.dim, d, d))                       # D[q,k,i,j] = d_j v_i
    for j in range(d):
        e = np.zeros(d)
        e[j] = h
        D[..., :, j] = (sp.tabulate(x + e).values - sp.tabulate(x - e).values) / (2 * h)
    if d == 2:
        fd = (D[..., 1, 0] - D[..., 0, 1])[..., None]
    else:
        fd = np.stack([D[..., 2, 1] - D[..., 1, 2], D[..., 0, 2] - D[..., 2, 0], D[..., 1, 0] - D[..., 0, 1]], axis=-1)
    assert np.abs(c - fd).max() < 1.0e-8
    assert sp.dim == d * 2 ** (d - 1)         # d components, each multilinear in the other d - 1 directions


def test_interface_declared():
    from proteus import FemTools
    assert FemTools.Hcurl_MultilinearOnCube.continuity == "Hcurl" and FemTools.Hcurl_MultilinearOnCube.cell == "cube"
    assert FemTools.Hcurl_MultilinearOnCube.family == "n0" and FemTools.Hcurl_MultilinearOnCube.order == 0
