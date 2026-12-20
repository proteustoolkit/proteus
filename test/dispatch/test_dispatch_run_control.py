"""C5 round 1: run control through ``pro run SPEC.ymf``.

What the runner passes on to Proteus that ``pro run MODEL.py`` always could: the command line's hot start, state, wall
limit, archive and PETSc options become the run's ``RunOptions`` and PETSc's options database; a run that stops for
``--wall-limit`` keeps the outputs that finished, leaves the one it stopped in out of the archive, and exits 75;
``--hot-start`` continues it from its checkpoint, bitwise the run that was not interrupted.
"""
import os

import numpy
import pytest

pytest.importorskip("ymf.explicit")

HERE = os.path.dirname(os.path.abspath(__file__))
DISC = "level_set_five"


def _load(name):
    from ymf.closure import load, plain
    doc, _, _ = load(os.path.join(HERE, name))
    return plain(doc)


def _entry(doc, name):
    return next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == name)


# ---- the command line ----------------------------------------------------------------------------------------------------

def _parse(*words):
    import argparse
    from proteus.cli import ymfrun
    parser = argparse.ArgumentParser()
    ymfrun.add_run_control_arguments(parser)
    return parser.parse_args(list(words))


def _options(args, tmp_path, entry=None):
    from proteus.cli import ymfrun
    words = ymfrun.run_words(args, entry or {"name": "d"}, str(tmp_path))
    return ymfrun.run_options(args, str(tmp_path), words), words


def test_the_run_control_options_are_the_runs_runoptions(tmp_path):
    opts, _ = _options(_parse(), tmp_path)
    assert (opts.dataDir, opts.hotStart, opts.hotStartMode, opts.stateEvery, opts.stateMode, opts.wallLimit) == (
        str(tmp_path), False, "continue", 0, "full", None)
    opts, _ = _options(_parse("-H", "--hot-start-mode", "restart", "-t", "0.02", "--state-every", "3",
                              "--state-mode", "dofs", "--wall-limit", "01:30:00", "--archive-mode", "split",
                              "--archive-driver", "serial"), tmp_path)
    assert (opts.hotStart, opts.hotStartMode, opts.hotStartTime, opts.stateEvery, opts.stateMode, opts.wallLimit,
            opts.archiveMode, opts.archiveDriver) == (True, "restart", 0.02, 3, "dofs", "01:30:00", "split", "serial")
    assert opts.wallStart > 0                    # when pro started: what the wall limit counts from


def test_the_entrys_run_block_fills_what_the_command_line_leaves_out(tmp_path):
    entry = {"name": "d", "run": {"hot_start": True, "hot_start_mode": "restart", "hot_start_time": 0.5,
                                  "wall_limit": "02:00:00", "state": "old/state.h5", "petsc_file": "p.options"}}
    opts, words = _options(_parse(), tmp_path, entry)
    assert (opts.hotStart, opts.hotStartMode, opts.hotStartTime, opts.wallLimit) == (True, "restart", 0.5, "02:00:00")
    assert words["state"] == str(tmp_path / "old" / "state.h5")        # from the spec's directory
    assert words["petsc_file"] == str(tmp_path / "p.options") and words["petsc_file_from_spec"]
    # what the command line gives wins
    opts, words = _options(_parse("--hot-start-mode", "continue", "-t", "0.25", "--wall-limit", "00:10:00"), tmp_path, entry)
    assert (opts.hotStartMode, opts.hotStartTime, opts.wallLimit) == ("continue", 0.25, "00:10:00")


def test_two_different_petsc_files_are_refused(tmp_path):
    entry = {"name": "d", "run": {"petsc_file": "p.options"}}
    with pytest.raises(SystemExit, match="state one"):
        _options(_parse("-O", str(tmp_path / "other.options")), tmp_path, entry)
    _, words = _options(_parse("-O", str(tmp_path / "p.options")), tmp_path, entry)        # the same file: fine
    assert words["petsc_file"] == str(tmp_path / "p.options") and not words["petsc_file_from_spec"]


def test_hot_start_names_the_checkpoint_it_lacks(tmp_path):
    from proteus.cli import ymfrun
    _, words = _options(_parse("-H"), tmp_path)
    message = ymfrun.hot_start_missing(words, str(tmp_path), "stem_abc")
    assert "no stem_abc.h5" in message and "--wall-limit" in message
    (tmp_path / "stem_abc.h5").write_bytes(b"")
    assert ymfrun.hot_start_missing(words, str(tmp_path), "stem_abc") is None
    _, none = _options(_parse(), tmp_path)
    assert ymfrun.hot_start_missing(none, str(tmp_path), "other") is None      # not hot starting: nothing needed


def _main(*words):
    from proteus.cli import ymfrun
    return ymfrun.main(list(words), prog="pro run")


def test_hot_start_does_not_combine_with_check(tmp_path):
    with pytest.raises(SystemExit) as stop:
        _main(os.path.join(HERE, "dambreak_short.ymf"), "--outdir", str(tmp_path), "-H", "--check")
    assert stop.value.code == 2


def test_hot_start_without_a_checkpoint_stops_before_computing(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        _main(os.path.join(HERE, "dambreak_short.ymf"), "--outdir", str(tmp_path), "--discretization", DISC, "-H")
    assert "no " in str(stop.value) and ".h5" in str(stop.value)
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".archive.ymf")]


# ---- a run stopped for the wall limit, and continued ---------------------------------------------------------------------

def _arrays(outdir):
    import h5py
    out = {}
    for name in sorted(os.listdir(outdir)):
        if name.endswith(".h5"):
            with h5py.File(os.path.join(outdir, name), "r") as f:
                def visit(key, item):
                    if isinstance(item, h5py.Dataset) and item.dtype.kind == "f":
                        out[key] = numpy.array(item)
                f.visititems(visit)
    return out


def _last_frames(arrays):
    """{field: its array at the last frame}, from {field_t<k>: array}."""
    last = {}
    for key, value in arrays.items():
        field, _, frame = key.rpartition("_t")
        if not field or not frame.isdigit():
            last[key] = value
        elif field not in last or int(frame) > last[field][0]:
            last[field] = (int(frame), value)
    return {k: (v[1] if isinstance(v, tuple) else v) for k, v in last.items()}


def _stop_after(monkeypatch, steps):
    """The run's wall clock is the number of checks it has made, and its limit ``steps`` + 0.5: it stops at a step
    boundary whatever the machine's speed (test/step_retry_mpi.py's WALLSTEPS)."""
    from proteus import NumericalSolution as NS, WallLimit
    calls = []

    def clock():
        calls.append(1)
        return float(len(calls))

    monkeypatch.setattr(NS.NS_base, "_makeWallClock",
                        staticmethod(lambda opts: WallLimit.WallClock(steps + 0.5, "test", clock=clock)))
    monkeypatch.setattr(NS.NS_base, "_checkpointCost", lambda self: 0.0)


def test_a_wall_limit_stop_leaves_the_output_out_and_a_hot_start_finishes_it_bitwise(tmp_path, monkeypatch, capsys):
    spec = os.path.join(HERE, "dambreak_short.ymf")
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    assert _main(spec, "--outdir", str(whole), "--discretization", DISC) == 0

    _stop_after(monkeypatch, 4)
    assert _main(spec, "--outdir", str(parts), "--discretization", DISC, "--wall-limit", "99:00:00") == 75
    text = capsys.readouterr().out
    assert "stopped for the wall limit" in text and "--hot-start" in text
    from ymf.closure import load
    archive = next(f for f in os.listdir(parts) if f.endswith(".archive.ymf"))
    _, outputs, _ = load(str(parts / archive), check_state=False)
    assert outputs == {}                                  # the interrupted output is not in the archive

    monkeypatch.undo()
    assert _main(spec, "--outdir", str(parts), "--discretization", DISC, "--hot-start") == 0
    _, outputs, _ = load(str(parts / archive), check_state=False)
    assert len(outputs) == 1
    # the continued run's archive holds the checkpoint's frame besides the run's own, so compare the last frame of every
    # field: the solution at the final time, bitwise
    # (and the continued leg's own copy of the mesh, nodesSpatial_Domain<k>)
    a, b = [{k: v for k, v in _last_frames(arrays).items() if not k.startswith("nodesSpatial_Domain") or k.endswith("0")}
            for arrays in (_arrays(whole), _arrays(parts))]
    assert a.keys() == b.keys() and "vof" in a and "nodesSpatial_Domain0" in a
    for key in a:
        assert numpy.array_equal(a[key], b[key]), key


# ---- PETSc options (-O, -P) --------------------------------------------------------------------------------------------

def test_the_petsc_file_and_command_line_reach_petscs_options_database(tmp_path):
    """``-O`` file's words, then ``-P``'s (which win), as ``pro run MODEL.py`` gives them. In a process of its own: PETSc
    takes its options when it starts, which a test process that has imported petsc4py has done."""
    import subprocess
    import sys
    options_file = tmp_path / "petsc.options"
    options_file.write_text("# a comment\n-c5r1_from_file 3\n-c5r1_both 1\n")
    code = ("import sys\n"
            "from proteus.cli import ymfrun\n"
            "try:\n"
            "    ymfrun.main(sys.argv[1:], prog='pro run')\n"
            "except SystemExit:\n"       # stops at the missing checkpoint, after PETSc has its options
            "    from petsc4py import PETSc\n"
            "    have = PETSc.Options().getAll()\n"
            "    print('GOT', have.get('c5r1_from_file'), have.get('c5r1_both'))\n")
    done = subprocess.run(
        [sys.executable, "-c", code, os.path.join(HERE, "dambreak_short.ymf"), "--outdir", str(tmp_path / "out"),
         "--discretization", DISC, "-H", "-O", str(options_file), "-P", "-c5r1_both 2"],
        capture_output=True, text=True, cwd=str(tmp_path), timeout=600)
    assert "GOT 3 2" in done.stdout, done.stdout[-1500:] + done.stderr[-1500:]


def test_a_petsc_file_with_options_for_a_model_keeps_them_over_the_deck_machinerys_defaults(tmp_path):
    """The two-phase realizer is told the options came from a file (``usePETScOptionsFileExternal``): a model whose
    prefix the file has options for is not given the machinery's defaults."""
    import copy
    from petsc4py import PETSc
    from proteus import DispatchRun
    from ymf.symbolic.split import split_problem
    from proteus.Dispatch import dispatch
    doc = _load("dambreak_short.ymf")
    entry = _entry(doc, DISC)
    entry["solver"] = dict(entry["solver"], linear_solver="iterative")
    found, split = dispatch(doc, DISC), split_problem(doc, DISC)
    options = PETSc.Options()
    seen = {}
    for from_file in (False, True):
        options.setValue("vof_c5r1_marker", "1")      # an option the file gave for vof's prefix
        try:
            with DispatchRun.petsc_options_restored():
                realized = DispatchRun.realize(copy.deepcopy(doc), found, split, {"h": 0.2576}, "pf%d" % from_file,
                                               str(tmp_path), 1, petsc_file=from_file)
                seen[from_file] = (realized.problem.SystemNumerics.usePETScOptionsFileExternal,
                                   options.getAll().get("vof_ksp_type"))
        finally:
            options.delValue("vof_c5r1_marker")
    assert seen[False][0] is False and seen[True][0] is True
    assert seen[True][1] is None          # vof had options in the file: the defaults (ksp_type ...) were not added
    assert seen[False][1] is not None     # without the file, the machinery gives vof its defaults
