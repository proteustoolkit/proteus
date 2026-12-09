"""C14 round 6: a hot start at (or after) the run's final time computes nothing and writes nothing.

``NumericalSolution`` used to treat ``-H -t T`` with T = the archived final time as "extend the run": it shifted the
deck's output times by T and ran the whole deck again, to 2T (Mike job 968276, `-H` at the archived T = 0.4 went on
to 0.8; the same on one rank here: 500 more steps, t = 1 -> 2). The archive already holds the final step with its
solver state, so there is nothing left to do: the models are built and the state put back, no interval is stepped,
and the archive is left as it is (a run that wants more time sets a longer T in the deck).

The Celia sand column of test/richards/test_1 (see test_hotstart_predictor.py), run to its T = 1 d, then hot started
at t = 1: serially, on 2 ranks, moved to 3 ranks (the state moves), and in mode restart (the state is not read).
"""
import glob
import os
import shutil

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from test_hotstart_predictor import MPIEXEC, _run, _u, needs_mpi  # noqa: E402

T_FINAL = "1"


def _frames(directory):
    """Every dataset of the archive, by name."""
    out = {}
    for f in glob.glob(os.path.join(directory, "*.h5")):
        with h5py.File(f, "r") as h:
            h.visititems(lambda name, o: out.__setitem__(name, o[()]) if isinstance(o, h5py.Dataset) else None)
    return out


def _hot_at_the_end(tmp, ranks_run, ranks_hot, mode="continue"):
    run = _run(tmp, "run", ranks_run)
    hot = os.path.join(str(tmp), "hot")
    shutil.copytree(run, hot)
    for f in [os.path.join(hot, "its.txt")] + glob.glob(os.path.join(hot, "u*.csv")):
        if os.path.exists(f):
            os.remove(f)
    _run(tmp, "hot", ranks_hot, dict(HOTSTART=T_FINAL, HOTSTARTMODE=mode))
    return run, hot


@pytest.mark.parametrize("ranks,mode", [pytest.param((1, 1), "continue", id="1_to_1"),
                                        pytest.param((1, 1), "restart", id="restart"),
                                        pytest.param((2, 2), "continue", marks=needs_mpi, id="2_to_2"),
                                        pytest.param((2, 3), "continue", marks=needs_mpi, id="2_to_3")])
def test_a_hot_start_at_the_final_time_takes_no_step_and_leaves_the_archive_alone(tmp_path, ranks, mode):
    run, hot = _hot_at_the_end(tmp_path, ranks[0], ranks[1], mode)
    # no step was taken: the harness writes its.txt (one line per accepted model step) only when there is one
    assert not os.path.exists(os.path.join(hot, "its.txt")) or os.path.getsize(os.path.join(hot, "its.txt")) == 0
    before, after = _frames(run), _frames(hot)
    assert sorted(before) == sorted(after)
    assert all(np.array_equal(before[k], after[k]) for k in before)
    # the solution the hot start ends with is the archived final one (in mode restart too: the dofs of the frame)
    assert np.allclose(_u(run), _u(hot), rtol=0.0, atol=1.0e-12 * np.abs(_u(run)).max())
