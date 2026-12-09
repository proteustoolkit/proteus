"""Per-face boundary kinds (C12) in SW2DCV and GN_SW2DCV (the shallow water models).

A Dirichlet condition has always been imposed here by replacing the rows of its dofs, ``forceStrongConditions`` (default True,
unlike the transport kernels): the legacy path is live, and it is what an undeclared setter still runs. A face declared ``weak``
is read by the kernel through the ghost-state flux (round 25; `test_sw2dcv_weak_dirichlet.py` tests it). Declared kinds are
read as follows, and tested through `sw2dcv_kinds_mpi.py` (the circular_damBreak deck with non-still-water data on the walls
named, so the boundary dofs jump and a wave runs in):

* all strong, declared == the legacy all-strong run bit for bit, in both models;
* some walls strong, the others without a condition, declared == the undeclared setter returning data there only, bit for bit;
* the declared run is not the run without conditions (the data is read), and its strong dofs hold the data to round-off;
* a weak face is accepted, and a bare function in a declared setter is the same weak face (the transport kernels' convention);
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
def test_a_weak_face_is_read_and_a_bare_function_is_the_same_weak_face(tmp_path, model):
    outs = {}
    for kind in ("weak", "bare"):
        d = tmp_path / kind
        d.mkdir()
        out = _launch(model, "left=strong,bottom=%s" % kind, d)
        assert out.returncode == 0, out.stderr[-2000:]
        outs[kind] = numpy.loadtxt(d / "u.csv", delimiter=",")
    assert numpy.isfinite(outs["weak"]).all()
    assert numpy.array_equal(outs["weak"], outs["bare"])
    # the weak face is not the run without a condition there: the datum is read
    d = tmp_path / "none"
    d.mkdir()
    out = _launch(model, "left=strong", d)
    assert out.returncode == 0, out.stderr[-2000:]
    assert numpy.abs(outs["weak"] - numpy.loadtxt(d / "u.csv", delimiter=",")).max() > 1e-3


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ranks", [2])
def test_ranks_equal_serial(run, model, ranks):
    s = _u(run(1, MODEL=model, KINDS=HALF))
    r = run(ranks, MODEL=model, KINDS=HALF)
    assert r["heldErr"] < 1e-14
    assert numpy.abs(s - _u(r)).max() <= 1e-9 * numpy.abs(s).max()
