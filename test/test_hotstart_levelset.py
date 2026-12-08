"""Hot start of the level-set family (test/TwoPhaseFlow damBreakLevelSet: RANS2P + VOF + NCLS + RDLS + MCorr,
he=0.1) continues the uninterrupted run bit for bit.

What the archive's solver state now carries for it (C17/C14 round 1; largest relative difference over every
model's dofs at the end, hot start vs the uninterrupted run, with that piece left out; macOS arm64, serial):
  the fields other models read from a model at the quadrature points (NumericalSolution's coupledFields
  owner): the values of its last residual, not of its dofs, since MCorr and RDLS change VOF's and NCLS's
  dofs after their solves                                                            6.6e-2
  BackwardEuler's m_last, the mass the next step differences against (VOF's is its uncorrected mass)
  and BackwardEuler_cfl's dtLast                                                      5.0e-1 (MCorr)
  RANS2P's lagged shock capturing and subgrid error (DelayedLagState, v_last)         3.2e-3, 6.7e-4
  the solver's unknowns, the next Newton's initial guess (unknowns owner)            5.4e-14
  the next system step (systemStep owner): restarted at 0.005 the first step went
  to 0.01 instead of 0.0075                                                           5.4e-1
Before all of it: 5.1e-1 (velocity 7.3e-2, VOF 1.4e-2, forces ~1%). After: 0.0, forces 0.0.

The same deck with CLSVOF (interface=1): 2.3e-3 (restart at 0.04) and 1.2e-2 (at 0.005) on main c09280cb, 0.0 with
the owners above (CLSVOF's disc_ICs flag among them). rising_bubble_rans3p (VOF3P, NCLS3P, RDLS, MCorr3P, RANS3PF and
the projection's pressure models), restarted at 0.02 and run to 0.05: 8.1e-1 on c09280cb, 2.2e-3 (MCorr3P) with the
owners above; what was still rebuilt differently, with its share (each left out alone):
  VOF3P's and NCLS3P's shock capturing lag machines (DelayedLagState)                1.3e-4, 1.9e-3
  the dofs the archived step ended with (NS_base.restoreArchivedDofs): the hot start's
  first coefficient evaluation froze RDLS's interface dofs to NCLS's corrected ones   1.9e-4
  ... and the spin-up solved pressureInitial again at the restart                     1.4e-2 (its own dofs)
After: 0.0, forces and moments 0.0. RANS3PF's subgrid error lags on this deck and needs no state of its own (0.0).
"""
import os
import shutil
import subprocess
import sys

import numpy
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "step_retry_mpi.py")


def _run(cwd, **overrides):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", DECK="damBreakLevelSet.py")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.update({k: str(v) for k, v in overrides.items()})
    out = subprocess.run([sys.executable, HELPER], capture_output=True, text=True, timeout=1800, env=env, cwd=str(cwd))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    return numpy.loadtxt(os.path.join(str(cwd), "u.csv"), delimiter=",", skiprows=1)


def _worst(a, b):
    assert a.shape == b.shape and numpy.abs(a[:, :4] - b[:, :4]).max() < 1e-10
    return max(numpy.abs(a[a[:, 0] == k, 4] - b[b[:, 0] == k, 4]).max() / (numpy.abs(a[a[:, 0] == k, 4]).max() + 1e-300)
               for k in numpy.unique(a[:, 0]))


# (archive interval, hot start time, final time): 0.04 is past the switch to lagged shock capturing and
# subgrid error; at 0.005 the step after the restart is capped by the history of the steps before it
CASES = {"lagged": (0.02, 0.04, 0.1), "early": (0.005, 0.005, 0.03)}
# the level-set family (VOF, NCLS, RDLS, MCorr) or CLSVOF
INTERFACES = {"levelset": "he=0.1", "clsvof": "he=0.1 interface=1"}


@pytest.mark.parametrize("interface", sorted(INTERFACES))
@pytest.mark.parametrize("case", sorted(CASES))
def test_hot_start_continues_the_uninterrupted_run(tmp_path, case, interface):
    dtout, t, ft = CASES[case]
    opts = INTERFACES[interface]
    full = _run(tmp_path / "full", FT=ft, DTOUT=dtout, OPTS=opts)
    _run(tmp_path / "hot", FT=t, DTOUT=dtout, OPTS=opts)
    hot = _run(tmp_path / "hot", FT=ft, DTOUT=dtout, HOTSTART=t, OPTS=opts)
    assert _worst(full, hot) == 0.0
    # every accepted step after the restart is the uninterrupted run's, and so is every force row
    after = numpy.loadtxt(str(tmp_path / "full" / "accepted.txt"))
    numpy.testing.assert_array_equal(numpy.loadtxt(str(tmp_path / "hot" / "accepted.txt")), after[after > t + 1e-12])
    numpy.testing.assert_array_equal(numpy.loadtxt(str(tmp_path / "hot" / "forceHistory_p.txt")),
                                     numpy.loadtxt(str(tmp_path / "full" / "forceHistory_p.txt")))


# rising_bubble_rans3p (archives at its output times 0.001, 0.01, 0.02, ...): restarted at 0.02, run to 0.05
RANS3P = dict(DIR=os.path.join("surface_tension", "rising_bubble_rans3p"), SO="risingBubble_so.py", OPTS="T=0.05")


@pytest.mark.parametrize("mode", ["continue", "restart"])
def test_rans3p_hot_start_continues_the_uninterrupted_run(tmp_path, mode):
    """The 3P level-set models and the projection scheme: a continue hot start is the uninterrupted run, steps,
    dofs (pressureInitial's included) and force and moment rows; a restart, which rebuilds the history, is not
    (the check that the first can fail)."""
    full = _run(tmp_path / "full", **RANS3P)
    stop = dict(RANS3P, OPTS="T=0.02")
    _run(tmp_path / "hot", **stop)
    hot = _run(tmp_path / "hot", HOTSTART=0.02, HOTSTARTMODE=mode, **RANS3P)
    if mode == "restart":
        assert _worst(full, hot) > 1e-3
        return
    assert _worst(full, hot) == 0.0
    after = numpy.loadtxt(str(tmp_path / "full" / "accepted.txt"))
    numpy.testing.assert_array_equal(numpy.loadtxt(str(tmp_path / "hot" / "accepted.txt")), after[after > 0.02 + 1e-12])
    for rows in ("forceHistory_p.txt", "forceHistory_v.txt", "momentHistory.txt"):
        numpy.testing.assert_array_equal(numpy.loadtxt(str(tmp_path / "hot" / rows)),
                                         numpy.loadtxt(str(tmp_path / "full" / rows)))


def test_a_hot_started_ss_controller_takes_the_uninterrupted_steps(tmp_path):
    """Sequential_MinAdaptiveModelStep_SS (no deck of its own: forced by SYSTEMCONTROLLER) grows each step from
    dt_system_last, x1.1 when the models converge fast. SO_base.setNextStep put the archived step back as dt_system
    but left dt_system_last at the restart's own choice, so the first step after a hot start was grown from the
    wrong step: 0.0469 -> 0.060 -> 0.080 -> 0.1 (4 steps, dofs 7.0e-1 off) against the uninterrupted
    0.0469 -> 0.0545 -> 0.060 ... (8 steps)."""
    dtout, t, ft = CASES["lagged"]
    ss = dict(SYSTEMCONTROLLER="Sequential_MinAdaptiveModelStep_SS")
    full = _run(tmp_path / "full", FT=ft, DTOUT=dtout, **ss)
    _run(tmp_path / "hot", FT=t, DTOUT=dtout, **ss)
    hot = _run(tmp_path / "hot", FT=ft, DTOUT=dtout, HOTSTART=t, **ss)
    after = numpy.loadtxt(str(tmp_path / "full" / "accepted.txt"))
    numpy.testing.assert_array_equal(numpy.loadtxt(str(tmp_path / "hot" / "accepted.txt")), after[after > t + 1e-12])
    assert _worst(full, hot) == 0.0


def test_a_refused_model_makes_the_whole_hot_start_a_restart(tmp_path):
    """The solver state of the models is one state of the system (the next system step is archived with the first
    model; the dofs, unknowns and lags of each model belong to one step). With one model's state missing from the
    archive (VOF's step stamp deleted) the others used to be restored and VOF rebuilt: a mixture that is neither
    run, with a warning saying "no solver state restored for vof". Now none is applied: the result is the
    --hotStartMode restart one (0.0 apart; both 5.2e-1 from the uninterrupted run, the mixture was 5.1e-1), with
    one warning naming vof and saying no model's state was restored."""
    import h5py
    dtout, t, ft = CASES["lagged"]
    _run(tmp_path / "stop", FT=t, DTOUT=dtout)
    for name in ("mixed", "restart"):
        shutil.copytree(str(tmp_path / "stop"), str(tmp_path / name))
    with h5py.File(str(tmp_path / "mixed" / "damBreakLevelSet.h5"), "r+") as f:
        del f["solver_state/vof/step"]
    mixed = _run(tmp_path / "mixed", FT=ft, DTOUT=dtout, HOTSTART=t)
    restart = _run(tmp_path / "restart", FT=ft, DTOUT=dtout, HOTSTART=t, HOTSTARTMODE="restart")
    assert _worst(mixed, restart) == 0.0
    # the warning: run the hot start again from the archive of the mixed directory's stop state
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "warn"))
    with h5py.File(str(tmp_path / "warn" / "damBreakLevelSet.h5"), "r+") as f:
        del f["solver_state/vof/step"]
    env = dict(os.environ, OMP_NUM_THREADS="1", DECK="damBreakLevelSet.py", FT=str(ft), DTOUT=str(dtout), HOTSTART=str(t))
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    out = subprocess.run([sys.executable, HELPER], capture_output=True, text=True, timeout=1800, env=env,
                         cwd=str(tmp_path / "warn"))
    assert out.returncode == 0, out.stderr[-2000:]
    warned = [line for line in out.stderr.splitlines() if "RuntimeWarning: hot start (continue)" in line]
    assert len(warned) == 1 and "vof was refused" in warned[0] and "no model's state is restored" in warned[0], out.stderr[-3000:]


def test_a_restart_that_rebuilds_the_history_differs(tmp_path):
    """The check that the test above can fail: --hotStartMode restart rebuilds the history from the restart
    state, as every hot start did before the solver state carried it."""
    dtout, t, ft = CASES["lagged"]
    full = _run(tmp_path / "full", FT=ft, DTOUT=dtout)
    _run(tmp_path / "hot", FT=t, DTOUT=dtout)
    hot = _run(tmp_path / "hot", FT=ft, DTOUT=dtout, HOTSTART=t, HOTSTARTMODE="restart")
    assert _worst(full, hot) > 1e-3


def _hot_start_stderr(cwd, **overrides):
    env = dict(os.environ, OMP_NUM_THREADS="1", DECK="damBreakLevelSet.py")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.update({k: str(v) for k, v in overrides.items()})
    out = subprocess.run([sys.executable, HELPER], capture_output=True, text=True, timeout=1800, env=env, cwd=str(cwd))
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stderr


def test_a_continue_that_cannot_be_moved_to_another_partition_warns_once(tmp_path):
    """A continue hot start whose archived solver state another partition wrote goes on as a restart when the
    state cannot be moved (C14 M1: here BackwardEuler also carries an array that is one row per nothing, 7 rows:
    UNMOVABLE=1). One RuntimeWarning on the first rank names the models, the array and the reason; the archive of a
    state that can be moved is moved (next test)."""
    dtout, t, ft = CASES["lagged"]
    _run(tmp_path / "hot", FT=t, DTOUT=dtout, UNMOVABLE=1)
    err = _hot_start_stderr(tmp_path / "hot", FT=ft, DTOUT=dtout, HOTSTART=t, OTHERPARTITION=1, UNMOVABLE=1)
    warned = [line for line in err.splitlines() if "RuntimeWarning: hot start (continue)" in line]
    assert len(warned) == 1, err[-3000:]
    assert "cannot be moved to another partition" in warned[0] and "odd_history: an array of shape (7,)" in warned[0]
    assert all(m in warned[0] for m in ("vof", "mcorr"))


def test_a_continue_on_what_looks_like_another_partition_moves_the_state(tmp_path):
    """The same archive with a fingerprint of other pieces of the mesh (the global mesh path with an unpinned graph
    partitioner writes such): the state is moved through the elements' vertex coordinates, with no warning, and the
    run is the uninterrupted one (here the partition is in fact the same, so every row is found: 0.0)."""
    dtout, t, ft = CASES["lagged"]
    full = _run(tmp_path / "full", FT=ft, DTOUT=dtout)
    _run(tmp_path / "hot", FT=t, DTOUT=dtout)
    err = _hot_start_stderr(tmp_path / "hot", FT=ft, DTOUT=dtout, HOTSTART=t, OTHERPARTITION=1)
    assert "RuntimeWarning: hot start (continue)" not in err, err[-3000:]
    assert _worst(full, numpy.loadtxt(str(tmp_path / "hot" / "u.csv"), delimiter=",", skiprows=1)) < 1e-12


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


def _run_ranks(cwd, ranks, **overrides):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", DECK="damBreakLevelSet.py",
               PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.update({k: str(v) for k, v in overrides.items()})
    out = subprocess.run([_mpiexec(), "-n", str(ranks), sys.executable, HELPER], capture_output=True, text=True,
                         timeout=1800, env=env, cwd=str(cwd))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    return out


def _gather_ranks(cwd, ranks):
    """Every rank's dofs (u.csv, u<rank>.csv) as one table: (key, x, y, z) -> value, a dof held by two ranks once."""
    rows = {}
    for rank in range(ranks):
        name = "u.csv" if ranks == 1 else "u%d.csv" % rank
        for row in numpy.loadtxt(os.path.join(str(cwd), name), delimiter=",", skiprows=1):
            rows.setdefault(tuple(row[:4]), row[4])
    keys = sorted(rows)
    return keys, numpy.array([rows[k] for k in keys])


def _worst_gathered(a, b):
    (ka, va), (kb, vb) = a, b
    assert ka == kb
    return max(numpy.abs(va[[x[0] == k for x in ka]] - vb[[x[0] == k for x in ka]]).max()
               / (numpy.abs(va[[x[0] == k for x in ka]]).max() + 1e-300) for k in sorted({x[0] for x in ka}))


@pytest.mark.skipif(_mpiexec() is None, reason="needs mpiexec")
@pytest.mark.parametrize("ranks", [(2, 3), (3, 2)], ids=["2to3", "3to2"])
def test_a_hot_start_on_another_number_of_ranks_continues_the_run(tmp_path, ranks):
    """C14 round 3 (M1), replacing the decision of 2026-11-05 that another number of ranks is a restart (the state is
    now moved through the elements' vertex coordinates, proteus/StateRepartition.py). Archived on 2 ranks,
    hot-started (continue) on 3, and the reverse, with no warning: the uninterrupted run on the archived partition
    to 5.0e-14 (RANS2P, VOF, NCLS, RDLS, MCorr; the largest over each model's dofs, MCorr's the largest), and also
    1 -> 2 ranks 3.2e-14. A restart (--hotStartMode restart) on the new partition is 5.2e-1 from it (MCorr; the
    others 4e-3 to 7e-2), so it cannot pass by restarting. macOS arm64, ymf 0.3.4."""
    old, new = ranks
    dtout, t, ft = CASES["lagged"]
    _run_ranks(tmp_path / "full", old, FT=ft, DTOUT=dtout)
    _run_ranks(tmp_path / "stop", old, FT=t, DTOUT=dtout)
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "continue"))
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "restart"))
    out = _run_ranks(tmp_path / "continue", new, FT=ft, DTOUT=dtout, HOTSTART=t)
    _run_ranks(tmp_path / "restart", new, FT=ft, DTOUT=dtout, HOTSTART=t, HOTSTARTMODE="restart")
    assert "RuntimeWarning: hot start (continue)" not in out.stderr, out.stderr[-3000:]
    full = _gather_ranks(tmp_path / "full", old)
    assert _worst_gathered(full, _gather_ranks(tmp_path / "continue", new)) < 1e-10
    assert _worst_gathered(full, _gather_ranks(tmp_path / "restart", new)) > 1e-1


@pytest.mark.skipif(_mpiexec() is None, reason="needs mpiexec")
def test_a_two_rank_continue_is_exact_whatever_each_rank_hashes(tmp_path):
    """Archived and continued on the same 2 ranks: the uninterrupted run, with no warning. The two ranks get
    different string hash seeds (an MPMD launch), as separate processes normally do: RANS2P's numericalFlux.ebqe
    then lists ('u', 0)..('u', 3) in a different order on each rank, and the solver-state writer, which compares
    the ranks' dataset names before its collective creates, refused to write any of RANS2P's state, so the hot
    start fell back to a restart (seeds 5 and 6: 3.7e-3 and one warning; with random seeds about one run in two).
    The names are now written in one sorted order."""
    dtout, t, ft = CASES["lagged"]
    def run(cwd, **overrides):
        os.makedirs(str(cwd), exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", DECK="damBreakLevelSet.py",
                   PETSC_OPTIONS="-mat_partitioning_type current", DTOUT=str(dtout))
        env.setdefault("FI_PROVIDER", "tcp")
        env["PYTHONPATH"] = os.pathsep.join(
            [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
        env.update({k: str(v) for k, v in overrides.items()})
        cmd = [_mpiexec(), "-n", "1", "env", "PYTHONHASHSEED=5", sys.executable, HELPER, ":",
               "-n", "1", "env", "PYTHONHASHSEED=6", sys.executable, HELPER]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env, cwd=str(cwd))
        assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
        return out
    run(tmp_path / "full", FT=ft)
    run(tmp_path / "hot", FT=t)
    # each model's state is seven datasets whatever the number of ranks (the records, the boxes of the ranks' nodes
    # and the step): one per rank and item (108 for RANS2P on 2 ranks) was ranks x items collective creates, which
    # broke parallel HDF5 at 1,536 ranks
    import h5py
    with h5py.File(str(tmp_path / "hot" / "damBreakLevelSet.h5"), "r") as f:
        for model in f["solver_state"]:
            assert sorted(f["solver_state"][model]) == ["bounds", "bounds.index", "bounds.keys", "records", "records.index",
                                                        "records.keys", "step"], model
    out = run(tmp_path / "hot", FT=ft, HOTSTART=t)
    assert not [line for line in out.stderr.splitlines() if "RuntimeWarning: hot start" in line], out.stderr[-3000:]
    numpy.testing.assert_array_equal(numpy.loadtxt(str(tmp_path / "hot" / "accepted.txt")),
                                     [a for a in numpy.loadtxt(str(tmp_path / "full" / "accepted.txt")) if a > t + 1e-12])
    for rank in range(2):
        a, b = (numpy.loadtxt(str(tmp_path / d / ("u%d.csv" % rank)), delimiter=",", skiprows=1) for d in ("full", "hot"))
        assert _worst(a, b) == 0.0


def _to_per_rank_datasets(path):
    """Rewrite an archive's solver state in the layout written before the records: one dataset per rank and item,
    ``solver_state/<model>/<key>_p<rank>`` (``fingerprint``, ``policy``, ``step``, ``<owner>/<a|s>.<key>``)."""
    import json
    import h5py
    with h5py.File(str(path), "r+") as f:
        for model in list(f["solver_state"]):
            g = f["solver_state"][model]
            meta = json.loads(bytes(g["records.keys"][...]).decode())
            keys, dtypes = meta["keys"], [numpy.dtype(d) for d in meta["dtypes"]]
            index, data, step = g["records.index"][...], g["records"][...], g["step"][...]
            maxndim = (index.shape[1] - 3) // len(keys) - 2
            for row in index:
                rank, start = int(row[0]), int(row[1])
                for j, (key, dtype) in enumerate(zip(keys, dtypes)):
                    c = 3 + j * (2 + maxndim)
                    shape = tuple(int(s) for s in row[c + 2:c + 2 + int(row[c + 1])])
                    n = int(numpy.prod(shape, dtype="int64")) * dtype.itemsize
                    g["%s_p%d" % (key, rank)] = data[start + row[c]:start + row[c] + n].view(dtype).reshape(shape)
                g["step_p%d" % rank] = step
            for name in ("records", "records.index", "records.keys", "bounds", "bounds.index", "bounds.keys", "step"):
                del g[name]


def test_an_archive_with_one_dataset_per_rank_and_item_still_continues(tmp_path):
    """Archives written before the records (main up to 266eb974) hold the solver state as one dataset per rank
    and item; a hot start from one still continues the uninterrupted run exactly."""
    import h5py
    dtout, t, ft = CASES["lagged"]
    full = _run(tmp_path / "full", FT=ft, DTOUT=dtout)
    _run(tmp_path / "hot", FT=t, DTOUT=dtout)
    _to_per_rank_datasets(tmp_path / "hot" / "damBreakLevelSet.h5")
    with h5py.File(str(tmp_path / "hot" / "damBreakLevelSet.h5"), "r") as f:
        assert "solver_state/rans2p/step_p0" in f and "solver_state/rans2p/records" not in f
    hot = _run(tmp_path / "hot", FT=ft, DTOUT=dtout, HOTSTART=t)
    assert _worst(full, hot) == 0.0


def test_a_driver_without_hot_start_mode_continues(tmp_path):
    """Options without ``hotStartMode`` (a parun installed before the option existed: setup.py copies the script
    at install time, editable install or not) take the default, continue, instead of failing in the restore."""
    dtout, t, ft = CASES["lagged"]
    full = _run(tmp_path / "full", FT=ft, DTOUT=dtout)
    _run(tmp_path / "hot", FT=t, DTOUT=dtout, NOHOTSTARTMODE=1)
    hot = _run(tmp_path / "hot", FT=ft, DTOUT=dtout, HOTSTART=t, NOHOTSTARTMODE=1)
    assert _worst(full, hot) == 0.0


def test_the_hot_start_time_meets_an_archived_time_in_floating_point():
    """-H -t 0.06 with archives every 0.02: the archived step is 0.06000000000000001 (a sum of steps), and the
    "latest archived step at or before t" rule used to restart from 0.04. An archived time counts as at t
    within a millionth of the smallest interval between archived times (NumericalSolution.hot_start_step)."""
    from proteus.NumericalSolution import hot_start_step
    times = [0.0, 0.02, 0.04, 0.06000000000000001, 0.08]
    assert hot_start_step(times, 0.06) == 3
    assert hot_start_step(times, 0.059) == 2
    assert hot_start_step(times, 0.0600001) == 3
    assert hot_start_step(times, float("inf")) == 4
    assert hot_start_step(times, -1.0) == 0
    assert hot_start_step([0.0], 1.0) == 0


def test_hot_start_at_an_archived_time_given_in_decimal(tmp_path):
    """The same rule end to end: damBreakLevelSet archived every 0.02 to 0.1, hot-started again from -t 0.06 (the
    archive holds 0.06000000000000001). It continues from 0.06, a restart (only the last archived step has its
    solver state), and its first step ends at 0.08; the old rule restarted from 0.04 and stepped to 0.06."""
    _run(tmp_path / "hot", FT=0.1, DTOUT=0.02)
    archived = numpy.loadtxt(str(tmp_path / "hot" / "accepted.txt"))
    at = archived[numpy.argmin(numpy.abs(archived - 0.06))]
    assert at != 0.06 and abs(at - 0.06) < 1e-15  # the case: the archived step is not 0.06 in floating point
    _run(tmp_path / "hot", FT=0.1, DTOUT=0.02, HOTSTART=0.06)
    first = numpy.atleast_1d(numpy.loadtxt(str(tmp_path / "hot" / "accepted.txt")))[0]
    assert abs(first - 0.08) < 1e-12, "the hot start did not continue from 0.06 (first step ended at %r)" % first
