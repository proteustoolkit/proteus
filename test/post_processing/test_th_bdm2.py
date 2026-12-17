"""The BDM2 velocity post-processing (``conservativeFlux = {0: 'pwl-bdm2'}``) of a Taylor-Hood Navier-Stokes solution (C10).

Alistair Bentley's BDM2 projection (2017) was written for a scalar problem with a P2 solution (Poisson); the Taylor-Hood
case is a continuity equation whose pressure is P1 and whose advective flux is the P2 velocity. th_ns_deck.py poses a
steady manufactured problem (P2/P1, strong Dirichlet conditions, 2D and 3D, the pressure determined up to a constant),
th_bdm2_mpi.py solves it with the post-processor and measures what the projection gives, serially and under mpiexec with
the partition pinned.

These properties are tested:

* every element balances: the net outward flux of the post-processed velocity through its faces, and the integral of
  its divergence computed from its P2 degrees of freedom (an independent evaluation), are round-off of the element's flux
  scale; the Galerkin velocity's are 1e-2 of it;
* the normal flux is single valued across faces (the face degrees of freedom of the field in the FemTools bdm2 space are
  the same from both elements, and the two ranks agree);
* the velocity converges at third order, as the Galerkin velocity does;
* the projection of a field that is in the space (the Galerkin velocity) is that field, on real meshes in 2D and 3D
  (the 3D matrices were only compared with a stored matrix of the reference tetrahedron);
* on two ranks the elements are the serial ones, with the partition pinned and both ranks owning elements;
* an equal-order pair is refused by name.

The element balance is that of the face fluxes of the Larson-Niklasson star problems (which balance the sum over the
element, as the other variants do): the pointwise divergence of the P1 divergence field is not zero, it converges at
second order.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("sympy")

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "th_bdm2_mpi.py")
pytestmark = pytest.mark.mumps("the pressure null space is solved through MUMPS")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(ranks, cwd, nd, cells, check=True, helper=HELPER, **controls):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", CELLS=str(cells))
    if nd:
        env["ND"] = str(nd)
    env.update({k.upper(): str(v) for k, v in controls.items()})
    env.pop("PETSC_OPTIONS", None)   # the harness pins the partition itself; an option left unused makes PETSc print
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    argv = [sys.executable, helper] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, helper]
    out = subprocess.run(argv, capture_output=True, text=True, timeout=900, env=env, cwd=str(cwd))
    if not check:
        return out
    results = [json.loads(line[len("RESULT "):]) for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert len(results) == 1, out.stdout[-3000:] + out.stderr[-3000:]
    return results[0]


# dimension, cells per side of the balance and identity runs, cells of the refinement study
CASES = [(2, 8, (4, 8, 16)), (3, 4, (2, 4, 8))]
IDS = ["2d", "3d"]


@pytest.mark.parametrize("nd,cells,study", CASES, ids=IDS)
def test_every_element_balances_to_round_off(tmp_path, nd, cells, study):
    r = _run(1, tmp_path, nd, cells)
    assert r["max_element_flux_imbalance"] < 1e-11, r
    assert r["max_element_div_integral"] < 1e-11, r
    assert r["max_stored_residual"] < 1e-12, r
    # what the post-processing is for: the Galerkin velocity does not balance its elements
    assert r["max_element_div_integral_galerkin"] > 1e-3, r


@pytest.mark.parametrize("nd,cells,study", CASES, ids=IDS)
def test_the_velocity_converges_at_third_order(tmp_path, nd, cells, study):
    errors = [_run(1, tmp_path / str(c), nd, c) for c in study]
    for key in ("l2_galerkin", "l2_postprocessed"):
        e = [r[key] for r in errors]
        rate = np.log(e[-2] / e[-1]) / np.log(study[-1] / study[-2])
        assert 2.9 < rate < 3.3, (key, e, rate)
    # the post-processing costs no accuracy beyond a constant (it is a bounded correction of the Galerkin velocity)
    assert errors[-1]["l2_postprocessed"] < 1.2 * errors[-1]["l2_galerkin"], errors[-1]


@pytest.mark.parametrize("nd,cells,study", CASES, ids=IDS)
def test_the_projection_of_a_field_in_the_space_is_the_identity(tmp_path, nd, cells, study):
    r = _run(1, tmp_path, nd, cells)
    assert r["projection_identity_dofs"] < 1e-12, r


@pytest.mark.parametrize("nd,cells,study", CASES, ids=IDS)
def test_the_equal_order_pair_is_refused(tmp_path, nd, cells, study):
    out = _run(1, tmp_path, nd, 2, check=False, velocity_order=1)
    assert out.returncode != 0
    assert "needs a P2 solution" in out.stdout + out.stderr


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("nd,cells,study", CASES, ids=IDS)
def test_two_ranks_give_the_serial_elements(tmp_path, nd, cells, study):
    serial = _run(1, tmp_path / "1", nd, cells)
    parallel = _run(2, tmp_path / "2", nd, cells)
    # the branch under test runs on both ranks: each owns elements and the partition cut ghost nodes
    assert parallel["ranks"] == 2 and min(parallel["owned_per_rank"]) > 0 and parallel["ghost_nodes"] > 0, parallel
    assert parallel["nElements"] == serial["nElements"]
    assert parallel["max_element_flux_imbalance"] < 1e-11 and parallel["max_element_div_integral"] < 1e-11, parallel
    a = np.loadtxt(os.path.join(str(tmp_path), "1", "elements.csv"), delimiter=",")
    b = np.loadtxt(os.path.join(str(tmp_path), "2", "elements.csv"), delimiter=",")
    assert np.abs(a[:, :nd] - b[:, :nd]).max() < 1e-12      # the same elements, in the same order
    assert np.abs(a[:, nd + 3:] - b[:, nd + 3:]).max() < 1e-9   # the same post-processed velocity at the quadrature points
    assert abs(serial["l2_postprocessed"] - parallel["l2_postprocessed"]) < 1e-10 * serial["l2_postprocessed"]


@pytest.mark.parametrize("nd,cells,study", CASES, ids=IDS)
def test_the_velocity_is_a_field_of_the_bdm2_space(tmp_path, nd, cells, study):
    r = _run(1, tmp_path, nd, cells)
    assert r["family"] == "bdm2", r
    per = 3 if nd == 2 else 6            # P2 face functions per face, and as many interior dofs per element
    assert r["hdiv_nDOF"] == per * (r["nFaces"] + r["nElements"]), r
    assert r["normal_defect"] < 1e-12, r      # the normal flux is single valued: both sides of a face agree
    assert r["field_difference"] < 1e-12, r   # the space reproduces the post-processed P2 field
    assert r["div_hdiv_space_difference"] < 1e-11, r


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("nd,cells,study", CASES, ids=IDS)
def test_the_bdm2_dofs_survive_the_archive_bit_for_bit(tmp_path, nd, cells, study, ranks):
    r = _run(ranks, tmp_path, nd, cells, archive=tmp_path / "archive")
    assert [a["layout"] for a in r["archive"]] == ["mpio", "serial", "per-rank"], r
    for a in r["archive"]:
        assert a["dof_bits_equal"] and a["field_bits_equal"] and a["field_max_abs_difference"] == 0.0, (a, r)


# Kovasznay flow: the physics and numerics are what ymf_run --emit-pn writes for the Taylor-Hood discretization of the
# spec of the dispatch tests; the pressure is component 2 there, so the continuity equation is not the first component.
KOVASZNAY = os.path.join(os.path.dirname(HERE), "dispatch", "kovasznay_vector.ymf")
KOV_HELPER = os.path.join(HERE, "kov_bdm2_mpi.py")


@pytest.fixture(scope="module")
def kovasznay(tmp_path_factory):
    pytest.importorskip("ymf.symbolic")
    pytest.importorskip("strictyaml")
    out = tmp_path_factory.mktemp("kovasznay")
    code = "import sys; from proteus.cli import ymfrun; sys.exit(ymfrun.main(sys.argv[1:]))"
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.pop("PETSC_OPTIONS", None)
    run = subprocess.run([sys.executable, "-c", code, KOVASZNAY, "--discretization", "taylor_hood", "--cells", "8",
                          "--emit-pn", "--outdir", str(out)], capture_output=True, text=True, timeout=900, env=env,
                         cwd=str(out))
    stems = [f[:-len("_p.py")] for f in os.listdir(str(out)) if f.endswith("_p.py")]
    if run.returncode != 0 and "unexpected keyword argument" in run.stderr:
        pytest.skip("the installed ymf is older than the runner needs")
    assert run.returncode == 0 and len(stems) == 1, run.stdout[-2000:] + run.stderr[-2000:]
    return dict(kov_dir=out, kov_stem=stems[0])


def _kov(ranks, cwd, emitted, cells, **controls):
    return _run(ranks, cwd, None, cells, helper=KOV_HELPER, **dict(emitted, **controls))


def test_kovasznay_balances_each_element_and_converges_at_third_order(tmp_path, kovasznay):
    cells = (8, 16, 32)
    runs = [_kov(1, tmp_path / str(c), kovasznay, c) for c in cells]
    for r in runs:
        assert r["family"] == "bdm2" and r["conserved_component"] == 2 and r["bdm_component"] == 0, r
        assert r["max_element_flux_imbalance"] < 1e-11, r
        assert r["max_element_flux_imbalance_galerkin"] > 1e-5, r       # the Galerkin velocity does not balance
        assert r["normal_defect"] < 1e-12, r
    for key in ("l2_galerkin", "l2_postprocessed"):
        e = [r[key] for r in runs]
        rate = np.log(e[-2] / e[-1]) / np.log(2.0)
        assert 2.9 < rate < 3.3, (key, e, rate)


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
def test_kovasznay_on_two_ranks_gives_the_serial_errors(tmp_path, kovasznay):
    serial = _kov(1, tmp_path / "1", kovasznay, 16)
    parallel = _kov(2, tmp_path / "2", kovasznay, 16)
    assert min(parallel["owned_per_rank"]) > 0 and parallel["ghost_nodes"] > 0, parallel
    assert parallel["max_element_flux_imbalance"] < 1e-11 and parallel["normal_defect"] < 1e-12, parallel
    for key in ("l2_galerkin", "l2_postprocessed"):
        assert abs(serial[key] - parallel[key]) < 1e-9 * serial[key], (key, serial, parallel)
