"""WallFunctions on more than one rank (C0 round 29): the y+ point of a wall point can lie in an element another rank owns.
The lookup was rank-local, and a miss sampled a point nearer the wall, so serial and parallel runs got different wall values
(sediment_erosion, 2 ranks: 12430 of 56650 lookups missed, u differing by 0.6%). The velocity and kappa are now sampled on the
owning rank at the start of each residual. `wall_function_exchange_mpi.py` compares the wall values with those of the exact field."""
import json
import os
import shutil
import sys

import pytest

import launch_output

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "wall_function_exchange_mpi.py")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(ranks, cwd, noexchange=False, **extra):
    env = dict(os.environ, OMP_NUM_THREADS="1", OUT=str(cwd))
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    if noexchange:
        env["NOEXCHANGE"] = "1"
    env.update(extra)
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    out = launch_output.run(argv, cwd=cwd, env=env, timeout=900)
    results = [json.load(open(os.path.join(cwd, f))) for f in sorted(os.listdir(cwd)) if f.startswith("result_")]
    assert results, out.stdout[-2000:] + out.stderr[-2000:]
    return results


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("ranks", [1, 2])
def test_wall_values_match_the_exact_field(tmp_path, ranks):
    for r in _run(ranks, tmp_path):
        assert max(r["err"].values()) < 1.0e-9, r
    if ranks == 2:
        assert sum(r["nLocalMiss"] for r in _run(2, tmp_path)) > 0, "the partition must put y+ points on the other rank"


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
def test_control_rank_local_lookup_differs(tmp_path):
    assert max(max(r["err"].values()) for r in _run(2, tmp_path, noexchange=True)) > 1.0e-4


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
def test_dissipation_residual_samples_the_current_iterates(tmp_path):
    """The dissipation model's residual exchanges too: its wall value is of the kappa of now, not of the last kappa residual."""
    for r in _run(2, tmp_path):
        assert r["err"]["eps"] < 1.0e-9, r
    assert max(r["err"]["eps"] for r in _run(2, tmp_path, NODISEXCHANGE="1")) > 1.0e-4


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("ranks", [1, 2])
def test_wall_point_outside_every_mesh_is_refused(tmp_path, ranks):
    """A wall point whose y+ point is in no element of any rank at any relaxation is refused on every rank, naming it."""
    results = _run(ranks, tmp_path, UNRESOLVED="1")
    assert len(results) == ranks
    for r in results:
        assert r["refused"] is not None and "no element" in r["refused"] and "7.0" in r["refused"], r
