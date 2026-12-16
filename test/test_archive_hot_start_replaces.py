"""C27 round 6 (a): a hot start that reaches a time already in the archive replaces that instant.

* (a) cekees's rule (decision 7, 2026-12-16): the archive holds one instant per time. A hot start that reaches
  times the archive already has replaces those instants, and the document says so: the domain's
  ``replaced_instants`` ``[{time, count}]`` and ``extra.proteus.hot_starts`` ``[{time, step, dropped, replaced}]``
  (the step and time resumed from, how many later instants it dropped, how many of those times the continued run
  reached again). The running document starts from the instants the hot start keeps, so a run killed early still
  holds its history.
"""
import glob
import os
import shutil
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
ymf_archive = pytest.importorskip("ymf.archive")
if getattr(ymf_archive, "ARCHIVE_FORMAT_VERSION", 1) < 2 or not hasattr(ymf_archive, "collapse_repeated_times"):
    pytest.skip("needs a ymf with archive format 2 and replaced instants", allow_module_level=True)

from proteus import Archiver, Comm  # noqa: E402

# CI's --import-mode=importlib does not put this directory on sys.path; the helpers of two sibling tests are reused
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_archive_instants import hot_start, read, run, times  # noqa: E402
from test_hotstart_predictor import MPIEXEC, _run, needs_mpi  # noqa: E402

BOTH = ["Mesh", "Mesh_c0p2"]


def extra(tmp_path):
    return ymf_archive.read_ymf(str(tmp_path / "inst.ymf"))[1]["proteus"]


# -- (a) writer level -------------------------------------------------------------------------------------------


def test_a_hot_start_that_reaches_the_times_again_replaces_them_and_says_so(tmp_path):
    run(tmp_path, [(0.0, BOTH), (0.5, BOTH), (1.0, BOTH), (1.5, BOTH)])
    hot_start(tmp_path, [(0.5, BOTH), (1.0, BOTH), (1.25, BOTH)], first_step=1)
    domain = read(tmp_path)
    assert times(tmp_path) == [0.0, 0.5, 1.0, 1.25]
    assert domain["replaced_instants"] == [{"time": 0.5, "count": 1}, {"time": 1.0, "count": 1}]
    assert extra(tmp_path)["hot_starts"] == [{"time": 0.0, "step": 0, "dropped": 3, "replaced": 2}]


def test_the_archive_assembled_from_the_h5_has_no_repeated_time(tmp_path):
    run(tmp_path, [(0.0, BOTH), (0.5, BOTH), (1.0, BOTH)])
    ar = hot_start(tmp_path, [(0.5, BOTH), (1.0, BOTH)], first_step=1)
    assembled = Archiver.readArchiveDomain("inst", str(tmp_path))
    assert [i["time"] for i in assembled["times"]] == ar.archived_times == [0.0, 0.5, 1.0]


def test_a_hot_start_that_reaches_none_of_the_times_replaces_nothing(tmp_path):
    run(tmp_path, [(0.0, BOTH), (0.5, BOTH), (1.0, BOTH)])
    hot_start(tmp_path, [(0.75, BOTH)], first_step=1)
    assert "replaced_instants" not in read(tmp_path)
    assert extra(tmp_path)["hot_starts"] == [{"time": 0.0, "step": 0, "dropped": 2, "replaced": 0}]


def test_a_hot_start_that_drops_nothing_leaves_no_record(tmp_path):
    run(tmp_path, [(0.0, BOTH), (0.5, BOTH)])
    hot_start(tmp_path, [(1.0, BOTH)], first_step=2)
    assert "hot_starts" not in extra(tmp_path)
    assert "replaced_instants" not in read(tmp_path)


def test_two_hot_starts_are_both_recorded(tmp_path):
    run(tmp_path, [(0.0, BOTH), (0.5, BOTH), (1.0, BOTH)])
    hot_start(tmp_path, [(0.5, BOTH), (1.0, BOTH)], first_step=1)
    hot_start(tmp_path, [(1.0, BOTH)], first_step=2)
    assert times(tmp_path) == [0.0, 0.5, 1.0]
    assert [(h["step"], h["dropped"], h["replaced"]) for h in extra(tmp_path)["hot_starts"]] == [(0, 2, 2), (1, 1, 1)]
    assert read(tmp_path)["replaced_instants"] == [{"time": 0.5, "count": 1}, {"time": 1.0, "count": 2}]


def test_the_running_document_keeps_the_history_the_hot_start_resumes_from(tmp_path):
    run(tmp_path, [(0.0, BOTH), (0.5, BOTH), (1.0, BOTH)])
    hot_start(tmp_path, [(0.5, BOTH)], first_step=1, close=False)
    # killed here: no close. The document holds step 0 and the new 0.5, not only the new 0.5 (and not the old tail)
    assert times(tmp_path) == [0.0, 0.5]


# -- (a) at run level: the Celia sand column of test_hotstart_predictor, in both hot-start modes ---------------

HOT_T, STOP_T, END_T = "0.05", "0.1", "0.08"
_stops = {}


def _frames_times(directory):
    from ymf.archive import read_ymf
    domain, ex = read_ymf(glob.glob(os.path.join(directory, "*.ymf"))[0])
    return domain, ex["proteus"]


@pytest.mark.parametrize("ranks,mode,state", [
    pytest.param(1, "continue", "full", id="1_continue"),
    pytest.param(1, "restart", "full", id="1_restart"),
    pytest.param(1, "continue", "dofs", id="1_continue_dofs"),
    pytest.param(2, "continue", "full", marks=needs_mpi, id="2_continue"),
    pytest.param(2, "restart", "dofs", marks=needs_mpi, id="2_restart_dofs"),
])
def test_a_run_hot_started_before_its_archived_end_replaces_those_instants(tmp_path, ranks, mode, state):
    from ymf.cli import ymf2xmf
    extra_env = {"STATEMODE": "dofs"} if state == "dofs" else {}
    stop = _run(tmp_path, "stop", ranks, dict(STOPAT=STOP_T, **extra_env))
    hot = os.path.join(str(tmp_path), "hot")
    shutil.copytree(stop, hot)
    old, _ = _frames_times(stop)
    for f in [os.path.join(hot, "its.txt")] + glob.glob(os.path.join(hot, "u*.csv")):
        if os.path.exists(f):
            os.remove(f)
    # a hot start from t = 0.05 of an archive that holds steps to t = 0.1, stopped at t = 0.08
    _run(tmp_path, "hot", ranks, dict(HOTSTART=HOT_T, HOTSTARTMODE=mode, STOPAT=END_T, **extra_env))
    domain, provenance = _frames_times(hot)
    t = np.array([i["time"] for i in domain["times"]])
    assert np.all(np.diff(t) > 0.0) and len(set(t)) == len(t), "two instants at one time"
    assert t[0] == 0.0 and abs(t[-1] - 0.08) < 1.0e-9 and len(t) == 41
    (record,) = provenance["hot_starts"]
    old_times = [i["time"] for i in old["times"]]
    assert provenance["ranks"] == ranks
    assert (record["mode"], record["state_mode"]) == (mode, state)
    assert abs(record["time"] - 0.05) < 1.0e-9 and record["step"] == 25 and record["dropped"] == 25
    replaced = domain.get("replaced_instants", [])
    assert record["replaced"] == len(replaced) > 0
    # what is said to be replaced is a time of the old archive and of the continued one
    assert {r["time"] for r in replaced} <= set(old_times) & set(t.tolist())
    assert all(r["count"] == 1 for r in replaced)
    # ymf2xmf: one grid per time
    import xml.etree.ElementTree as ET
    xmf = ymf2xmf(glob.glob(os.path.join(hot, "*.ymf"))[0])
    (series,) = [g for g in ET.parse(str(xmf)).getroot().iter("Grid") if g.get("CollectionType") == "Temporal"]
    assert len(series.findall("Grid")) == 41
