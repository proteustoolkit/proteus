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


# ---- the words an entry's run block and the command line leave to functions (no run, no subprocess) ----------------------

def test_a_hot_start_the_spec_asks_for_does_not_combine_with_check(tmp_path):
    from proteus.cli import ymfrun
    args = _parse()
    args.check = True
    with pytest.raises(SystemExit, match="--check reruns outputs the archive has"):
        ymfrun.run_words(args, {"name": "d", "run": {"hot_start": True}}, str(tmp_path))
    args.check = False
    assert ymfrun.run_words(args, {"name": "d", "run": {"hot_start": True}}, str(tmp_path))["hot_start"]


class _Comm:
    """The part of Proteus's Comm that place_state uses, on one process."""
    def __init__(self):
        self.barriers = 0

    def isMaster(self):
        return True

    def barrier(self):
        self.barriers += 1


def test_the_state_a_hot_start_continues_is_placed_where_the_run_looks_for_its_own_archive(tmp_path):
    from proteus.cli import ymfrun
    state = tmp_path / "old" / "state.h5"
    state.parent.mkdir()
    state.write_bytes(b"the archive")
    out = tmp_path / "out"
    out.mkdir()
    comm = _Comm()
    words = {"hot_start": True, "state": str(state)}
    # nothing to place: no hot start, no state
    ymfrun.place_state({"hot_start": False, "state": str(state)}, str(out), "run_0", comm, 1)
    ymfrun.place_state({"hot_start": True, "state": None}, str(out), "run_0", comm, 1)
    assert not os.listdir(out)
    # one output: copied, the file it names untouched
    ymfrun.place_state(words, str(out), "run_0", comm, 1)
    assert (out / "run_0.h5").read_bytes() == b"the archive" and state.read_bytes() == b"the archive" and comm.barriers == 1
    # a rank that is not the master copies nothing (it waits at the barrier for the master's copy)
    class _Worker(_Comm):
        def isMaster(self):
            return False
    worker = _Worker()
    ymfrun.place_state(words, str(out), "run_3", worker, 1)
    assert not (out / "run_3.h5").exists() and worker.barriers == 1
    # an archive already there is the run's own and is left
    (out / "run_0.h5").write_bytes(b"the run's own")
    ymfrun.place_state(words, str(out), "run_0", comm, 1)
    assert (out / "run_0.h5").read_bytes() == b"the run's own"
    # several outputs: an archive is one output's; refused by name, before anything is copied
    with pytest.raises(SystemExit, match="solves 3 outputs"):
        ymfrun.place_state(words, str(out), "run_1", comm, 3)
    assert not (out / "run_1.h5").exists()
    # a state that is not there
    with pytest.raises(SystemExit, match="run.state: no such file"):
        ymfrun.place_state({"hot_start": True, "state": str(tmp_path / "missing.h5")}, str(out), "run_2", comm, 1)


def test_a_petsc_file_given_after_petsc_started_reaches_the_options_database_as_the_command_line_would(tmp_path):
    from petsc4py import PETSc
    from proteus.cli import ymfrun
    path = tmp_path / "p.options"
    path.write_text("# a comment\n-c5r1_apply_flag\n-c5r1_apply_value 7\n-c5r1_apply_negative -3\n")
    names = ("c5r1_apply_flag", "c5r1_apply_value", "c5r1_apply_negative")
    database = PETSc.Options()
    try:
        ymfrun.apply_petsc_file(str(path))
        assert database.hasName("c5r1_apply_flag") and database.getString("c5r1_apply_flag", "x") in ("", "true")
        assert database.getInt("c5r1_apply_value") == 7 and database.getInt("c5r1_apply_negative") == -3
    finally:
        for name in names:
            database.delValue(name)


# ---- the same words on the ADR path (one system, time marching) --------------------------------------------------------------

HEAT = """\
model:
  name: "Heat"
  physical_model: {provenance: human_specified}
  strong_form:
    provenance: human_specified
    unknowns: [T]
    equation_formulation: "heat equation"
    equations: ["∂T/∂t = ∇·(κ∇T)  in Ω"]
    domain: "Ω = [0, 1] × [0, 1],  t ∈ (0, 6]"
    boundary_regions: [{name: walls, where: "∂Ω"}]
    initial_conditions: [{field: T, type: function, formula: "300 + 10 sin(πx) sin(πy)"}]
    boundary_conditions: [{region: walls, variable: T, type: dirichlet, value: 300.0}]
    coefficients: {κ: 1.0e-3}
  weak_forms:
    - label: galerkin
      provenance: human_specified
      derivation: "integrate by parts"
      solution_spaces: {trial: H1, test: H1_0}
      bilinear: "m(dT/dt, v) + a(T, v)"
      linear: "l(v) = 0"
      stabilization_method: none
solution_paths:
  analytical:
    - name: exact
      provenance: human_specified
      method: separation_of_variables
      solution: {formula: "T(x, y, t) = 300 + 10 exp(-2π²κt) sin(πx) sin(πy)"}
  discretizations:
    - name: P1
      provenance: human_specified
      finite_element: {fields: {family: CG, order: 1}}
      discretization: {time_integration: backward_euler, dt: 1.0}
      mesh: {cells: [4]}
      solver: {type: time_marching, linear_solver: petsc, tolerance: 1.0e-10}
"""


def _heat(tmp_path, extra=""):
    path = tmp_path / "heat.ymf"
    text = HEAT if not extra else HEAT.replace("      mesh: {cells: [4]}\n", "      mesh: {cells: [4]}\n" + extra)
    path.write_text(text, encoding="utf-8")
    return str(path)


def _temperature(outdir):
    import h5py
    out = {}
    for name in sorted(os.listdir(outdir)):
        if name.endswith(".h5"):
            with h5py.File(os.path.join(outdir, name), "r") as f:
                def visit(key, item):
                    if isinstance(item, h5py.Dataset) and item.dtype.kind == "f" and "_t" in key:
                        stem, _, frame = key.rpartition("_t")
                        if frame.isdigit() and (stem not in out or int(frame) > out[stem][0]):
                            out[stem] = (int(frame), numpy.array(item))
                f.visititems(visit)
    return {k: v[1] for k, v in out.items()}


def test_a_single_adr_system_stops_for_the_wall_limit_and_a_hot_start_continues_it(tmp_path, monkeypatch, capsys):
    spec = _heat(tmp_path)
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    assert _main(spec, "--outdir", str(whole)) == 0

    _stop_after(monkeypatch, 3)
    assert _main(spec, "--outdir", str(parts), "--wall-limit", "99:00:00") == 75
    assert "stopped for the wall limit" in capsys.readouterr().out

    monkeypatch.undo()
    assert _main(spec, "--outdir", str(parts), "--hot-start") == 0
    a, b = _temperature(whole), _temperature(parts)
    assert a and a.keys() <= b.keys()
    for key in a:
        assert numpy.allclose(a[key], b[key], rtol=0, atol=1e-10), key


def test_a_hot_start_on_the_adr_path_names_the_checkpoint_it_lacks(tmp_path):
    with pytest.raises(SystemExit) as stop:
        _main(_heat(tmp_path), "--outdir", str(tmp_path / "out"), "--hot-start")
    assert "no " in str(stop.value) and ".h5" in str(stop.value)
