"""Per-face boundary kinds (C12) in SW2DCV and GN_SW2DCV (the shallow water models).

These kernels have no weak Dirichlet term: the edge based kernel never reads ``isDOFBoundary`` nor the boundary data, so a
Dirichlet condition has only ever been imposed by replacing the rows of its dofs, ``forceStrongConditions`` (default True here,
unlike the transport kernels): the legacy path is live, and it is what an undeclared setter still runs. Declared kinds are
read as follows, and tested through `sw2dcv_kinds_mpi.py` (the circular_damBreak deck with non-still-water data on the walls
named, so the boundary dofs jump and a wave runs in):

* all strong, declared == the legacy all-strong run bit for bit, in both models;
* some walls strong, the others without a condition, declared == the undeclared setter returning data there only, bit for bit;
* the declared run is not the run without conditions (the data is read), and its strong dofs hold the data to round-off;
* a weak face, a bare function in a declared setter included, is refused by name (the kernel would ignore it);
* serial = 2 ranks.
"""
import os
import subprocess
import sys

import numpy
import pytest

from kinds_harness import HERE, run_driver, runner_fixture

SCRIPT = "sw2dcv_kinds_mpi.py"
run = runner_fixture(SCRIPT)
ALL = "left=strong,bottom=strong,right=strong,top=strong"
HALF = "left=strong,bottom=strong"
MODELS = ["sw", "gn"]


def _u(r):
    return numpy.loadtxt(os.path.join(r["cwd"], "u.csv"), delimiter=",", skiprows=1)


@pytest.mark.parametrize("model", MODELS)
def test_all_strong_declared_is_the_legacy_run_bit_for_bit(run, model):
    legacy = run(MODEL=model, DECLARE=0, KINDS=ALL)
    declared = run(MODEL=model, DECLARE=1, KINDS=ALL)
    assert legacy["forceStrongConditions"] and declared["forceStrongConditions"]
    assert legacy["forcedDofs"] == declared["forcedDofs"] > 0 and declared["heldErr"] < 1e-14
    assert numpy.array_equal(_u(legacy), _u(declared))


@pytest.mark.parametrize("model", MODELS)
def test_half_strong_declared_is_the_legacy_run_bit_for_bit(run, model):
    legacy = run(MODEL=model, DECLARE=0, KINDS=HALF)
    declared = run(MODEL=model, DECLARE=1, KINDS=HALF)
    assert 0 < legacy["forcedDofs"] == declared["forcedDofs"] < run(MODEL=model, DECLARE=1, KINDS=ALL)["forcedDofs"]
    assert numpy.array_equal(_u(legacy), _u(declared))


@pytest.mark.parametrize("model", MODELS)
def test_the_data_is_read(run, model):
    a, b, c = (_u(run(MODEL=model, DECLARE=1, KINDS=k)) for k in (ALL, HALF, "left=strong"))
    assert numpy.abs(a - b).max() > 1e-3 and numpy.abs(b - c).max() > 1e-3
    assert numpy.isfinite(a).all() and a[:, 2].min() > 0.0


def _launch(model, kinds, tmp_path):
    env = dict(os.environ, MODEL=model, KINDS=kinds, DECLARE="1", OMP_NUM_THREADS="1", FI_PROVIDER="tcp",
               PYTHONPATH=os.pathsep.join([p for p in sys.path if p] + [HERE]))
    return subprocess.run([sys.executable, os.path.join(HERE, SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kind", ["weak", "bare"])
def test_a_weak_face_is_refused(tmp_path, model, kind):
    out = _launch(model, "left=strong,bottom=%s" % kind, tmp_path)
    assert out.returncode != 0
    assert "has no weak Dirichlet term" in out.stderr and "BoundaryKinds.strong" in out.stderr


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ranks", [2])
def test_ranks_equal_serial(run, model, ranks):
    s = _u(run(1, MODEL=model, KINDS=HALF))
    r = run(ranks, MODEL=model, KINDS=HALF)
    assert r["heldErr"] < 1e-14
    assert numpy.abs(s - _u(r)).max() <= 1e-9 * numpy.abs(s).max()
