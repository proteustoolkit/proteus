"""RDLS ``stabilization: {lagged: true}`` through ``pro run`` (C0 round 24).

The dispatch used to refuse it ("the RDLS model's SubgridError pins lag=False"); now it builds ``RDLS.SubgridError(lag=True)`` and the
kernel's ``lag_subgridError = 1`` takes tau's dH from the previous accepted step. The dam break (dambreak_short.ymf: RANS2P, VOF, NCLS,
RDLS, MCorr, three output intervals) is run with the word off and on, on 1 and 2 ranks: both run, the lagged run is a different run (tau moved),
and each of the two is the same run on 2 ranks as on 1 (the sorted values of every dataset agree: the archives number the nodes by rank)."""
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic.split")
h5py = pytest.importorskip("h5py")
numpy = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = "stabilization: {method: SUPG, tau: metric, lagged: false, shock_capturing: {factor: 0.9, beta: 1.0, lagged: false}}"
NEW = OLD.replace("lagged: false, shock", "lagged: true, shock")


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


def _run(tmp_path, lagged, ranks):
    where = tmp_path / ("lag%d_r%d" % (lagged, ranks))
    where.mkdir()
    for name in ("two_phase_level_set.ymf", "dambreak_short.ymf"):
        shutil.copy(os.path.join(HERE, name), str(where / name))
    text = (open(os.path.join(HERE, "dambreak.ymf"), encoding="utf-8").read())
    assert OLD in text
    (where / "dambreak.ymf").write_text(text.replace(OLD, NEW) if lagged else text, encoding="utf-8")
    command = [sys.executable, "-m", "proteus.cli", "run", str(where / "dambreak_short.ymf"), "--outdir", str(where)]
    if ranks > 1:
        command = [_mpiexec(), "-n", str(ranks)] + command
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    ran = subprocess.run(command, cwd=str(where), capture_output=True, text=True, timeout=900, env=env)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    (archive,) = [f for f in os.listdir(str(where)) if f.endswith(".h5")]
    out = {}
    with h5py.File(str(where / archive), "r") as f:
        def visit(key, item):
            if isinstance(item, h5py.Dataset) and not key.startswith("solver_state/"):
                value = item[()]
                if isinstance(value, numpy.ndarray) and value.dtype.kind == "f":
                    out[key] = value
        f.visititems(visit)
    return out


def _sorted_equal(a, b, rtol=1e-8):
    return numpy.allclose(numpy.sort(a.ravel()), numpy.sort(b.ravel()), rtol=rtol, atol=1e-10)


def test_rdls_lagged_runs_differs_and_is_partition_independent(tmp_path):
    serial = {lag: _run(tmp_path, lag, 1) for lag in (False, True)}
    phi = [k for k in serial[False] if k.startswith("phi_t3") or k.startswith("phi_t2")]
    assert phi and sorted(serial[True]) == sorted(serial[False])
    key = "phi_t3" if "phi_t3" in serial[False] else phi[0]
    moved = float(numpy.abs(serial[True][key] - serial[False][key]).max())
    assert 1e-12 < moved < 1e-1, moved                  # a different tau, not a different problem
    if _mpiexec() is None:
        pytest.skip("mpiexec not available")
    for lag in (False, True):
        two = _run(tmp_path, lag, 2)
        bad = [k for k in serial[lag] if k in two and serial[lag][k].shape == two[k].shape and not _sorted_equal(serial[lag][k], two[k])]
        assert not bad, "lagged=%s: serial vs 2 ranks differ in %s" % (lag, bad[:8])
