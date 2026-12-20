"""C5 round 1: the ``run`` block, ``step_control.dt_init`` / ``dt_fixed`` and ``solver.nonlinear_atol`` / ``nonlinear_rtol``
(ymf 0.3.11, ``ymf.vocabulary.RUN_KEYS``) through the dispatch path.

Each key is one Proteus option: ``run.hot_start``, ``hot_start_mode``, ``hot_start_time``, ``wall_limit``, ``petsc_file`` and
``state`` are the command line's (``test_dispatch_run_control.py``), from the spec; ``run.archive_all_steps`` is the
TwoPhaseFlow ``outputStepping.archiveAllSteps``; ``run.partition_type`` the domain's ``MeshOptions`` partitioning; ``dt_init`` and
``dt_fixed`` the app's ``outputStepping`` words (``so.tnList[1]``, ``so.dt_system_fixed``); the nonlinear words ``n.nl_atol_res``,
``n.tolFac`` (Newton's relative tolerance). All skip below the ymf that has the block.
"""
import copy
import os

import numpy
import pytest

pytest.importorskip("ymf.explicit")

import ymf.vocabulary as vocabulary  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(vocabulary, "RUN_KEYS"), reason="ymf before 0.3.11 has no run block")

from proteus.Dispatch import DispatchError, dispatch  # noqa: E402
from proteus.DispatchRun import RealizeError  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DISC = "level_set_five"


def _load(name):
    from ymf.closure import load, plain
    doc, _, _ = load(os.path.join(HERE, name))
    return plain(doc)


def _entry(doc, name):
    return next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == name)


def _realize(doc, name, tmp_path, realization):
    from proteus import DispatchRun
    from ymf.symbolic.split import split_problem
    found, split = dispatch(doc, name), split_problem(doc, name)
    with DispatchRun.petsc_options_restored():
        return found, DispatchRun.realize(doc, found, split, realization, "block", str(tmp_path), 1)


@pytest.fixture(scope="module")
def dambreak():
    return _load("dambreak_short.ymf")


@pytest.fixture(scope="module")
def dam3bumps():
    return _load("dam3bumps.ymf")


def _first(doc):
    return doc["solution_paths"]["discretizations"][0]["name"]


# ---- what the dispatch reads ----------------------------------------------------------------------------------------

def test_dt_init_and_the_fixed_step_are_the_systems(dambreak):
    doc = copy.deepcopy(dambreak)
    control = {"dt_init": 0.0005, "dt_fixed": 0.002}
    _entry(doc, DISC)["step_control"] = dict(control)
    found = dispatch(doc, DISC)
    assert found.system["dt_init"] == 0.0005 and found.system["dt_fixed"] == 0.002
    assert found.sources["dt_init"] == found.sources["dt_fixed"] == "spec"
    # ymf has the fixed step and a CFL number as two ways to set the step: the app's own CFL number stays
    assert found.system["runCFL"] == 0.33 and found.sources["runCFL"] == "default"
    assert "dt_init" not in dispatch(dambreak, DISC).system


def test_a_fixed_step_for_a_family_that_steps_by_cfl_is_refused_by_name(dam3bumps):
    name = _first(dam3bumps)
    doc = copy.deepcopy(dam3bumps)
    _entry(doc, name)["step_control"] = {"dt_fixed": 0.01}
    with pytest.raises(DispatchError, match="step_control.dt_fixed 0.01: the shallow_water family takes its step from the CFL"):
        dispatch(doc, name)


def test_the_nonlinear_words_are_the_models_tolerances(dambreak, tmp_path):
    doc = copy.deepcopy(dambreak)
    _entry(doc, DISC)["solver"].update(nonlinear_atol=3e-9, nonlinear_rtol=1e-6)
    found, realized = _realize(doc, DISC, tmp_path, {"h": 0.2576})
    assert all(m.numerics["nl_atol_res"] == 3e-9 and m.numerics["tolFac"] == 1e-6 for m in found.models)
    assert [(n.nl_atol_res, n.tolFac) for n in realized.nList] == [(3e-9, 1e-6)] * len(found.models)


def test_tolerance_and_nonlinear_atol_are_one_word_stated_twice(dambreak):
    doc = copy.deepcopy(dambreak)
    _entry(doc, DISC)["solver"].update(tolerance=1e-8, nonlinear_atol=1e-9)
    with pytest.raises(DispatchError, match="both Newton's absolute residual tolerance; state one"):
        dispatch(doc, DISC)
    _entry(doc, DISC)["solver"]["nonlinear_atol"] = 1e-8          # the same value: one word
    assert all(m.numerics["nl_atol_res"] == 1e-8 for m in dispatch(doc, DISC).models)


def test_a_relative_tolerance_for_an_explicit_shallow_water_solve_is_refused_by_name(dam3bumps):
    name = _first(dam3bumps)
    doc = copy.deepcopy(dam3bumps)
    _entry(doc, name)["solver"] = dict(_entry(doc, name).get("solver") or {}, nonlinear_rtol=1e-6)
    with pytest.raises(DispatchError, match="solver.nonlinear_rtol 1e-06; cell sw2dcv .* solves explicitly"):
        dispatch(doc, name)


# ---- what the realizers apply ---------------------------------------------------------------------------------------

def test_the_two_phase_app_gets_the_steps_the_archive_flag_and_the_partition(dambreak, tmp_path):
    from proteus.Archiver import ArchiveFlags
    doc = copy.deepcopy(dambreak)
    entry = _entry(doc, DISC)
    entry["step_control"] = {"dt_init": 0.0005, "dt_fixed": 0.002}
    entry["run"] = {"archive_all_steps": True, "partition_type": "element"}
    _, realized = _realize(doc, DISC, tmp_path, {"h": 0.2576})
    so = realized.so
    assert so.dt_system_fixed == 0.002 and so.tnList[1] == 0.0005
    assert so.archiveFlag == ArchiveFlags.EVERY_SEQUENCE_STEP
    from proteus.MeshTools import MeshParallelPartitioningTypes
    assert realized.problem.domain.MeshOptions.parallelPartitioningType == MeshParallelPartitioningTypes.element
    system = realized.record["system"]
    assert (system["dt_init"], system["dt_fixed"], system["archive_all_steps"], system["partition_type"]) == (
        0.0005, 0.002, True, "element")
    # unstated: the app's own
    _, plain = _realize(dambreak, DISC, tmp_path, {"h": 0.2576})
    assert plain.so.dt_system_fixed is None and plain.so.archiveFlag == ArchiveFlags.EVERY_USER_STEP
    assert "dt_fixed" not in plain.record["system"] and "partition_type" not in plain.record["system"]


def test_shallow_waters_first_step_and_partition_are_applied_and_a_frame_per_step_is_refused(dam3bumps, tmp_path):
    name = _first(dam3bumps)
    doc = copy.deepcopy(dam3bumps)
    entry = _entry(doc, name)
    entry["step_control"] = dict(entry.get("step_control") or {}, dt_init=0.0001)
    entry["run"] = {"partition_type": "node"}
    realization = {"h": 0.5} if "h" in (entry.get("mesh") or {}) or "cells" not in (entry.get("mesh") or {}) else {}
    _, realized = _realize(doc, name, tmp_path, realization or {"cells": entry["mesh"]["cells"]})
    assert realized.so.tnList[1] == pytest.approx(min(0.0001, 0.1 * realized.problem.outputStepping["dt_output"]))
    assert realized.record["system"]["dt_init"] == 0.0001 and realized.record["system"]["partition_type"] == "node"
    entry["run"] = {"archive_all_steps": True}
    from proteus import DispatchRun
    from ymf.symbolic.split import split_problem
    with pytest.raises(RealizeError, match="run.archive_all_steps; SWFlow archives at its output times only"):
        DispatchRun.precheck(doc, dispatch(doc, name), split_problem(doc, name), 1)


def test_an_adr_system_refuses_by_name_the_words_only_the_dispatch_reads():
    from proteus.cli import ymfrun
    entry = {"name": "p2", "step_control": {"dt_init": 0.1}, "run": {"archive_all_steps": True, "partition_type": "node"},
             "solver": {"nonlinear_rtol": 1e-6, "tolerance": 1e-8, "nonlinear_atol": 1e-9}}
    said = ymfrun.adr_run_blockers(entry)
    assert len(said) == 5
    for word in ("step_control.dt_init", "run.archive_all_steps", "run.partition_type", "solver.nonlinear_rtol",
                 "solver.tolerance 1e-08 and solver.nonlinear_atol 1e-09"):
        assert any(word in line for line in said), word
    assert ymfrun.adr_run_blockers({"name": "p2", "run": {"hot_start": True, "wall_limit": "01:00:00"},
                                    "solver": {"nonlinear_atol": 1e-9}}) == []


# ---- the spec's own run block, end to end ---------------------------------------------------------------------------

def _spec_with_run(tmp_path, directory, run):
    """A copy of dambreak_short.ymf (and the specs it extends) whose level_set_five states ``run``."""
    import shutil
    target = tmp_path / directory
    target.mkdir(exist_ok=True)
    for name in os.listdir(HERE):                          # what the spec extends, whole
        if name.endswith(".ymf"):
            shutil.copy(os.path.join(HERE, name), target)
    text = open(os.path.join(HERE, "dambreak_short.ymf")).read()
    marker = "      discretization: {outputs: 3}\n"
    assert marker in text
    text = text.replace(marker, marker + "      run: {%s}\n" % ", ".join("%s: %s" % kv for kv in run.items()))
    path = target / "dambreak_short.ymf"
    path.write_text(text)
    return str(path)


def _main(*words):
    from proteus.cli import ymfrun
    return ymfrun.main(list(words), prog="pro run")


def _final_fields(outdir):
    import h5py
    import re
    out = {}
    for name in sorted(os.listdir(outdir)):
        if not name.endswith(".h5"):
            continue
        with h5py.File(os.path.join(outdir, name), "r") as f:
            def visit(key, item):
                if isinstance(item, h5py.Dataset) and item.dtype.kind == "f":
                    m = re.match(r"(.*)_t(\d+)$", key)
                    if m and (m.group(1) not in out or int(m.group(2)) > out[m.group(1)][0]):
                        out[m.group(1)] = (int(m.group(2)), numpy.array(item))
            f.visititems(visit)
    return {k: v[1] for k, v in out.items()}


def _stop_after(monkeypatch, steps):
    from proteus import NumericalSolution as NS, WallLimit
    calls = []

    def clock():
        calls.append(1)
        return float(len(calls))

    monkeypatch.setattr(NS.NS_base, "_makeWallClock",
                        staticmethod(lambda opts: WallLimit.WallClock(steps + 0.5, "test", clock=clock)))
    monkeypatch.setattr(NS.NS_base, "_checkpointCost", lambda self: 0.0)


def test_the_specs_run_block_stops_and_continues_the_run_bitwise(tmp_path, monkeypatch, capsys):
    """``run: {wall_limit}`` stops it (exit 75), the same spec with ``run: {hot_start: true}`` continues it: the last frame
    of every field is the uninterrupted run's."""
    whole_spec = _spec_with_run(tmp_path, "whole", {"wall_limit": '"99:00:00"'})
    stop_spec = _spec_with_run(tmp_path, "leg1", {"wall_limit": '"99:00:00"'})
    go_spec = _spec_with_run(tmp_path, "leg2", {"hot_start": "true", "wall_limit": '"99:00:00"'})   # one key, two words
    whole, parts = tmp_path / "whole_out", tmp_path / "parts"
    assert _main(whole_spec, "--outdir", str(whole), "--discretization", DISC) == 0
    _stop_after(monkeypatch, 4)
    assert _main(stop_spec, "--outdir", str(parts), "--discretization", DISC) == 75
    assert "stopped for the wall limit" in capsys.readouterr().out
    monkeypatch.undo()
    assert _main(go_spec, "--outdir", str(parts), "--discretization", DISC) == 0
    a, b = _final_fields(whole), _final_fields(parts)
    assert a.keys() == b.keys() and "vof" in a
    for key in a:
        if key.startswith("nodesSpatial_Domain") and not key.endswith("0"):
            continue
        assert numpy.array_equal(a[key], b[key]), key


def test_the_specs_state_is_the_archive_a_hot_start_continues(tmp_path, monkeypatch, capsys):
    """``run: {hot_start: true, state: <an earlier run's .h5>}`` continues that archive in another directory: the run
    that stopped there is finished, bitwise."""
    stop_spec = _spec_with_run(tmp_path, "leg1", {"wall_limit": '"99:00:00"'})
    first, second, whole = tmp_path / "first", tmp_path / "second", tmp_path / "whole"
    assert _main(stop_spec, "--outdir", str(whole), "--discretization", DISC) == 0
    _stop_after(monkeypatch, 4)
    assert _main(stop_spec, "--outdir", str(first), "--discretization", DISC) == 75
    monkeypatch.undo()
    state = next(str(first / f) for f in os.listdir(first) if f.endswith(".h5"))
    go_spec = _spec_with_run(tmp_path, "leg2", {"hot_start": "true", "state": '"%s"' % state})
    assert _main(go_spec, "--outdir", str(second), "--discretization", DISC) == 0
    a, b = _final_fields(whole), _final_fields(second)
    for key in a:
        if key.startswith("nodesSpatial_Domain") and not key.endswith("0"):
            continue
        assert numpy.array_equal(a[key], b[key]), key
    assert any(f.endswith(".h5") for f in os.listdir(first))        # the archive it continued is untouched, a copy was used


# ---- run.petsc_file, and the ADR path's refusals through the runner ------------------------------------------------------------

def _control():
    """test_dispatch_run_control.py, whose heat-equation spec the ADR tests here extend (tests are not importable by name)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("c5r1_run_control", os.path.join(HERE, "test_dispatch_run_control.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_OPTIONS = "# a comment\n-c5r1_spec_flag\n-c5r1_spec_value 7\n-c5r1_spec_negative -3\n"


def test_a_spec_petsc_file_reaches_petsc_on_the_split_path(tmp_path, monkeypatch):
    spec = _spec_with_run(tmp_path, "leg", {"wall_limit": '"99:00:00"', "petsc_file": '"p.options"'})
    (tmp_path / "leg" / "p.options").write_text(_OPTIONS)
    applied = []
    from proteus.cli import ymfrun
    real = ymfrun.apply_petsc_file
    monkeypatch.setattr(ymfrun, "apply_petsc_file", lambda path: (applied.append(path), real(path)))
    _stop_after(monkeypatch, 2)
    assert _main(spec, "--outdir", str(tmp_path / "out"), "--discretization", DISC) == 75
    assert applied == [str(tmp_path / "leg" / "p.options")]


def test_a_spec_petsc_file_reaches_petsc_on_the_adr_path(tmp_path, monkeypatch):
    control = _control()
    spec = control._heat(tmp_path, "      run: {petsc_file: \"p.options\"}\n")
    (tmp_path / "p.options").write_text(_OPTIONS)
    applied = []
    from proteus.cli import ymfrun
    real = ymfrun.apply_petsc_file
    monkeypatch.setattr(ymfrun, "apply_petsc_file", lambda path: (applied.append(path), real(path)))
    assert _main(spec, "--outdir", str(tmp_path / "out")) == 0
    assert applied == [str(tmp_path / "p.options")]


def test_the_runner_refuses_an_adr_entry_that_states_a_dispatch_word_before_it_computes(tmp_path):
    control = _control()
    spec = control._heat(tmp_path, "      step_control: {dt_init: 0.5}\n")
    from proteus.cli import ymfrun
    from ymf.closure import load, plain
    doc, problem, entry = load(spec)
    reasons = ymfrun.blockers(plain(doc), problem, next(e for e in plain(doc)["solution_paths"]["discretizations"]))
    assert len(reasons) == 1 and "step_control.dt_init" in reasons[0]
    out = tmp_path / "out"
    assert _main(spec, "--outdir", str(out)) != 0                 # nothing was run
    assert not out.exists() or not [f for f in os.listdir(out) if f.endswith(".h5")]
