"""
RT0 on general (multilinear) quadrilaterals and hexahedra: `FemTools.Hdiv_MultilinearOnCube`,
`MultilinearCubeFaceDOFMap`, `HdivSpaces.cube_map` (C8 round 8). `hdiv_multilinear_mpi.py` is the driver.

The basis is the contravariant Piola image J(xi) phihat(xi) / |det J(xi)| with the Jacobian at the point, the dof is the
flux through a face (Gauss rule on the face with the area normal |det J| J^{-T} nhat at each point). What is checked:

* the normal component is continuous across every face of a randomly perturbed mesh (1e-14; without the sign rule it
  jumps), serial = 2 ranks on the dof values (node and element partition), on an affine mesh the space is the one of
  `Hdiv_AffineOnCube` (basis 1e-14, dofs identical);
* the interpolant commutes with the divergence per element; a quadrilateral space contains the constants (1e-15);
* the rates of the interpolant and of the L2 projection: 1 and 1 on the affine and on a smoothly warped mesh (cells
  asymptotically parallelograms); on a randomly perturbed mesh the L2 rate is 1 (quadrilaterals) but the divergence error
  does NOT converge: it is the best approximation of div f by c / |det J| on every element (`div_best`), a limit of the space
  (the physical divergence space is {c / |det J|}, not P0) that does not shrink unless det J is nearly constant on the
  cells; on hexahedra the constants are not even in the space (non-planar faces) and the L2 rate degrades too.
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
HELPER = os.path.join(HERE, "hdiv_multilinear_mpi.py")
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
        assert r["space_class"] == "Hdiv_MultilinearOnCube" and r["nAll"] > 0, tag
        assert r["defect"] < 1.0e-12, tag
        assert r["normal_jump"] < 1.0e-11, "%s: normal jump %g" % (tag, r["normal_jump"])
        assert r["normal_jump_unoriented"] > 1.0e-1 and r["tangential_jump"] > 1.0e-1 and r["negative_signs"] > 0, tag
        assert r["flux_balance"] < 1.0e-12, tag
        if shape == "quad":
            assert r["constant_field_error"] < 1.0e-12, tag
        if perturb > 0.0:
            assert r["min_detJ_over_max"] < 0.9, tag            # the elements are not parallelograms


@pytest.mark.parametrize("shape,perturb,warp", [("quad", 0.0, 0.0), ("quad", 0.0, 0.08), ("quad", 0.3, 0.0),
                                                ("hex", 0.0, 0.0), ("hex", 0.0, 0.08), ("hex", 0.15, 0.0)])
def test_continuity_and_rates(tmp_path, shape, perturb, warp):
    results, rates = _run(1, tmp_path, shape, perturb, warp, rates=True)
    _check(results, shape, perturb)
    assert len(rates) == 1
    r, e = rates[0]["rates"], rates[0]["errors"]
    for level in e:         # div(I f) integrates to the flux through the boundary: commutes with the divergence per element
        assert level["commute"] < 1.0e-4, level           # the 3-point face rule on a transcendental field, shrinking with h
        assert abs(level["div"] - level["div_best"]) < 0.05 * level["div_best"], level   # = the best c / |det J| (the limit of the space)
    if perturb == 0.0:      # affine or smoothly warped: rate 1 for the flux and the divergence, interpolation and projection
        for step in r:
            for k in ("L2", "div", "proj_L2"):
                assert abs(step[k] - 1.0) < 0.1, (k, step)
        assert abs(r[-1]["proj_div"] - 1.0) < 0.15, r
    elif shape == "quad":   # random perturbation: the flux converges at 1, the divergence does not (the space's limit)
        assert abs(r[-1]["L2"] - 1.0) < 0.1 and abs(r[-1]["proj_L2"] - 1.0) < 0.1, r
        assert r[-1]["div"] < 0.5 and e[-1]["div"] > 0.1, r
    else:                   # hexahedra: the constants are not in the space either
        assert r[-1]["L2"] < 0.7 and r[-1]["div"] < 0.7, r
    if perturb == 0.0 and warp == 0.0:      # the affine mesh: the space of Hdiv_AffineOnCube
        for x in results:
            assert x["affine_class_same_map"] and x["affine_class_dofs"] < 1.0e-13, x
            assert x["affine_class_values"] < 1.0e-12 and x["affine_class_divergence"] < 1.0e-12, x


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("shape,part", [("quad", "node"), ("quad", "element"), ("hex", "node"), ("hex", "element")])
def test_two_ranks_are_conforming_and_equal_the_serial_dofs(tmp_path, shape, part):
    (tmp_path / "1").mkdir()
    (tmp_path / "2").mkdir()
    perturb = RANDOM[shape]
    serial, _ = _run(1, tmp_path / "1", shape, perturb, part=part)
    parallel, _ = _run(2, tmp_path / "2", shape, perturb, part=part)
    _check(parallel, shape, perturb)
    assert {r["rank"] for r in parallel} == {0, 1}
    assert {r["nAll"] for r in serial + parallel} == {serial[0]["nAll"]}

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
    xp, vp = table(tmp_path / "2", 2)
    assert np.abs(xs - xp).max() < 1.0e-12 and np.abs(vs - vp).max() < 1.0e-12


def test_cube_map_and_jacobian():
    from proteus import CubeSpaces, HdivSpaces
    for d in (2, 3):
        rs = np.random.RandomState(40 + d)
        corners = 2.0 * np.array(CubeSpaces.CORNERS[d], dtype=float) - 1.0
        P = (0.5 * (corners + 1.0))[None] + 0.08 * rs.standard_normal((1, 2 ** d, d))
        xi = rs.uniform(-1, 1, size=(5, d))
        x, J = HdivSpaces.cube_map(P, xi)
        assert np.abs(HdivSpaces.cube_map(P, corners)[0][0] - P[0]).max() < 1.0e-14      # the vertices
        h = 1.0e-6
        for i in range(d):
            e = np.zeros(d)
            e[i] = h
            fd = (HdivSpaces.cube_map(P, xi + e)[0] - HdivSpaces.cube_map(P, xi - e)[0]) / (2 * h)
            assert np.abs(fd[0] - J[0, :, :, i]).max() < 1.0e-8
        # the face rule: weights sum to 1, points on the face
        s = HdivSpaces.HdivCubeSpace(d)
        for f in range(2 * d):
            pts, w = s.face_rule(f)
            axis, side = s._plane[f]
            assert abs(w.sum() - 1.0) < 1.0e-14 and np.abs(pts[:, axis] - (1.0 if side else -1.0)).max() == 0.0


def test_inverted_or_nonconvex_elements_are_refused():
    from proteus import FemTools
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    en = np.array([[0, 1, 2, 3]])
    Xbad = X.copy()
    Xbad[2] = [0.2, 0.2, 0.0]         # the corner at vertex 2 pushed past the diagonal: a reflex vertex
    space = type("S", (), {"dof_points": np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])})()
    N, x = FemTools.cubeFaceCentreGeometry(X, en, 2, space)
    assert np.abs(N.sum(axis=1)).max() < 1.0e-14                      # the area normals of a closed curve sum to zero
    with pytest.raises(ValueError):
        FemTools.cubeFaceCentreGeometry(Xbad, en, 2, space)
