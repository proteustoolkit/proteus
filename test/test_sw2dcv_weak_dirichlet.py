"""Weak Dirichlet in SW2DCV (C0 round 25): a face that gives the state is a ghost-state boundary flux.

``sw2dcv_weak_inflow_mpi.py`` runs a bore into still water of a flat channel (the exact solution is the bore, so the strong and the
weak imposition of the state behind it have the same answer), with the state on the left face given ``strong`` or ``weak``:

* a weak face whose datum is the state the water already has adds nothing (the flux difference is zero): the run is the run with no
  condition at all, bit for bit;
* the weak run converges to the bore at the strong run's rate and to the strong run as he -> 0 (their distance falls with he);
* the weak face conserves mass better than the strong one (the rows of a strong face are replaced: the volume the data adds is not
  the flux through the face);
* only h given (a stage) is a tailwater-type row: it runs and takes the nodes the weak face names;
* hu weak without h is refused (the ghost state is under-determined);
* serial = 2 ranks.

The kernel is explicit (the Jacobian is the mass matrix), so there is no Jacobian of the new term to compare with a finite difference:
the check on the term itself is the consistency above (zero when the datum is the interior state) and the mass balance.
"""
import os
import subprocess
import sys

import numpy
import pytest

from kinds_harness import HERE, run_driver, runner_fixture

SCRIPT = "sw2dcv_weak_inflow_mpi.py"
run = runner_fixture(SCRIPT)


def _u(r):
    return numpy.loadtxt(os.path.join(r["cwd"], "u.csv"), delimiter=",", skiprows=1)


def _dist(a, b):
    w = a[:, -1]
    return float((w * numpy.abs(a[:, 2] - b[:, 2])).sum() / w.sum())


def test_a_weak_datum_equal_to_the_state_is_the_run_without_a_condition(run):
    none = run(KIND="none", REST=1, HE=0.5, TF=1.0)
    weak = run(KIND="weak", REST=1, HE=0.5, TF=1.0)
    assert weak["nWeak"] > 0 and none["nWeak"] == 0
    assert numpy.array_equal(_u(none), _u(weak))


def test_weak_and_strong_converge_to_the_bore_and_to_each_other(run):
    errs, dists = {}, []
    for he in (0.5, 0.25, 0.125):
        s, w = run(KIND="strong", HE=he), run(KIND="weak", HE=he)
        assert s["nStrong"] > 0 and w["nStrong"] == 0 and w["nWeak"] > 0
        errs[he] = (s["errH"], w["errH"])
        dists.append(_dist(_u(s), _u(w)))
        assert numpy.isfinite(_u(w)).all() and w["hmin"] >= 1.0 - 1e-12
        # the same accuracy as the strong imposition
        assert w["errH"] <= 1.1 * s["errH"] and w["errHu"] <= 1.1 * s["errHu"]
    assert errs[0.125][1] < 0.5 * errs[0.5][1]
    assert dists[0] > dists[1] > dists[2]


def test_the_weak_face_conserves_mass_better_than_the_strong_one(run):
    for he in (0.5, 0.25, 0.125):
        s, w = run(KIND="strong", HE=he), run(KIND="weak", HE=he)
        assert abs(w["massRelErr"]) < 0.5 * abs(s["massRelErr"]) and abs(w["massRelErr"]) < 5e-3


def test_h_alone_is_a_stage_row(run):
    r = run(KIND="stage", HE=0.5, TF=1.0)
    assert r["nTail"] > 0 and r["nWeak"] == 0 and r["hmin"] > 0.99


def test_hu_weak_without_h_is_refused(tmp_path):
    env = dict(os.environ, KIND="partial", OMP_NUM_THREADS="1", FI_PROVIDER="tcp",
               PYTHONPATH=os.pathsep.join([p for p in sys.path if p] + [HERE]))
    out = subprocess.run([sys.executable, os.path.join(HERE, SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode != 0 and "weak in some of h, hu, hv" in out.stderr


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_equal_serial(run, ranks):
    s = _u(run(1, KIND="weak", HE=0.5))
    r = run(ranks, KIND="weak", HE=0.5)
    assert numpy.abs(s - _u(r)).max() <= 1e-9 * numpy.abs(s).max()


# ---- GN_SW2DCV: the six-component kernel, ghost state in h, hu, hv, h*eta, h*w, h*beta ----
#
# The Green-Naghdi bore is dispersive (the front is not a jump), so the bore is not its exact solution: the strong imposition is
# the reference, and the checks are the consistency of the term (the datum equal to the state adds nothing), that the weak run
# is the strong run to the accuracy of either against the shallow water bore, and serial = ranks.
# On this deck GN under a strong face and a bore already fails at he = 0.25 on the unmodified main (the time step collapses),
# so the GN runs here stay at he = 0.5 (the failure is not specific to the weak term).

@pytest.mark.parametrize("he", [0.5, 0.25])
def test_gn_a_weak_datum_equal_to_the_state_is_the_run_without_a_condition(run, he):
    none = run(MODEL="gn", KIND="none", REST=1, HE=he, TF=0.5)
    weak = run(MODEL="gn", KIND="weak", REST=1, HE=he, TF=0.5)
    assert weak["nWeak"] > 0 and none["nWeak"] == 0
    assert numpy.array_equal(_u(none), _u(weak))


def test_gn_weak_follows_the_strong_run(run):
    s = run(MODEL="gn", KIND="strong", HB=1.03, HE=0.5, TF=0.5)
    w = run(MODEL="gn", KIND="weak", HB=1.03, HE=0.5, TF=0.5)
    assert w["nWeak"] > 0 and w["nStrong"] == 0
    assert numpy.isfinite(_u(w)).all() and w["hmin"] > 0.98
    assert _dist(_u(s), _u(w)) < 2 * max(s["errH"], w["errH"])
    assert w["errH"] <= 1.5 * s["errH"] and w["errHu"] <= 1.1 * s["errHu"]


def test_gn_a_partial_weak_face_is_refused(tmp_path):
    env = dict(os.environ, MODEL="gn", KIND="partial", OMP_NUM_THREADS="1", FI_PROVIDER="tcp",
               PYTHONPATH=os.pathsep.join([p for p in sys.path if p] + [HERE]))
    out = subprocess.run([sys.executable, os.path.join(HERE, SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode != 0 and "weak" in out.stderr


@pytest.mark.parametrize("ranks", [2, 3])
def test_gn_ranks_equal_serial(run, ranks):
    s = _u(run(1, MODEL="gn", KIND="weak", HB=1.03, HE=0.5, TF=0.5))
    r = run(ranks, MODEL="gn", KIND="weak", HB=1.03, HE=0.5, TF=0.5)
    assert numpy.abs(s - _u(r)).max() <= 1e-9 * numpy.abs(s).max()
