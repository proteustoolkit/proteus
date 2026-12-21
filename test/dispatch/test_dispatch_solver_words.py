"""C5 round 1: spec words the dispatch read nowhere before (``Dispatch.py``, ``DispatchTable.py``, ``DispatchRun.py``).

* ``solver.tolerance`` is Newton's absolute residual tolerance ``n.nl_atol_res`` (``max_iterations`` was read already);
* ``stabilization.metric`` (ymf 0.3.10) is read, not dropped: ``reference`` is what the kernels compute, ``equilateral``
  is refused by name;
* ``proteus: {LINEAR_FRICTION: 1}`` on a shallow-water sub-problem reaches SWFlow's ``physical_parameters``.
"""
import copy
import os

import pytest

pytest.importorskip("ymf.explicit")

from proteus.Dispatch import DispatchError, dispatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DISC = "level_set_five"


def _load(name):
    from ymf.closure import load, plain
    doc, _, _ = load(os.path.join(HERE, name))
    return plain(doc)


def _entry(doc, name):
    return next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == name)


def _sub(doc, name, sub):
    return next(s for s in _entry(doc, name)["subproblems"] if s["name"] == sub)


@pytest.fixture(scope="module")
def dambreak():
    return _load("dambreak_short.ymf")


@pytest.fixture(scope="module")
def dam3bumps():
    return _load("dam3bumps.ymf")


# ---- stabilization.metric -------------------------------------------------------------------------------------------

def _stabilization_resolves_metric():
    try:
        from ymf import stabilization
        return "metric" in stabilization.resolve({"method": "SUPG", "tau": "metric", "metric": "reference"}, "t")
    except Exception:
        return False


needs_metric_word = pytest.mark.skipif(not _stabilization_resolves_metric(),
                                       reason="ymf before 0.3.10 has no stabilization.metric")


@needs_metric_word
def test_a_stated_reference_metric_is_read_and_recorded(dambreak):
    doc = copy.deepcopy(dambreak)
    _sub(doc, DISC, "vof")["stabilization"] = {"method": "SUPG", "tau": "metric", "metric": "reference"}
    vof = next(m for m in dispatch(doc, DISC).models if m.subproblem == "vof")
    assert vof.sources["stabilization.metric"] == "spec"
    assert vof.coefficients["useMetrics"] == 1.0
    # not stated: the dispatch is what it was
    plain = next(m for m in dispatch(dambreak, DISC).models if m.subproblem == "vof")
    assert "stabilization.metric" not in plain.sources


@needs_metric_word
@pytest.mark.parametrize("sub", ["vof", "ncls", "rdls"])
def test_the_equilateral_metric_is_refused_by_name_not_dropped(dambreak, sub):
    doc = copy.deepcopy(dambreak)
    _sub(doc, DISC, sub)["stabilization"] = {"method": "SUPG", "tau": "metric", "metric": "equilateral"}
    with pytest.raises(DispatchError, match=r"%s: stabilization.metric equilateral; the kernel of cell .* reference "
                                            r"simplex only" % sub):
        dispatch(doc, DISC)


# ---- solver.tolerance -------------------------------------------------------------------------------------------------

def test_the_tolerance_is_every_models_nl_atol_res(dambreak, tmp_path):
    from proteus import DispatchRun
    from ymf.symbolic.split import split_problem
    doc = copy.deepcopy(dambreak)
    _entry(doc, DISC)["solver"]["tolerance"] = 2.5e-9
    found, split = dispatch(doc, DISC), split_problem(doc, DISC)
    assert all(m.numerics["nl_atol_res"] == 2.5e-9 and m.sources["nl_atol_res"] == "spec" for m in found.models)
    with DispatchRun.petsc_options_restored():
        realized = DispatchRun.realize(doc, found, split, {"h": 0.2576}, "tol", str(tmp_path), 1)
    assert [n.nl_atol_res for n in realized.nList] == [2.5e-9] * len(found.models)
    # what is not stated keeps the deck machinery's own (a function of the element size)
    plain = dispatch(dambreak, DISC)
    assert all("nl_atol_res" not in m.numerics for m in plain.models)


def test_a_sub_problems_tolerance_is_its_models_alone(dambreak, tmp_path):
    from proteus import DispatchRun
    from ymf.symbolic.split import split_problem
    doc = copy.deepcopy(dambreak)
    _sub(doc, DISC, "vof")["solver"] = {"tolerance": 1e-11}
    found, split = dispatch(doc, DISC), split_problem(doc, DISC)
    stated = {m.subproblem: m.numerics.get("nl_atol_res") for m in found.models}
    assert stated == {"flow": None, "vof": 1e-11, "ncls": None, "rdls": None, "mcorr": None}
    with DispatchRun.petsc_options_restored():
        realized = DispatchRun.realize(doc, found, split, {"h": 0.2576}, "tol1", str(tmp_path), 1)
    by_model = {m.subproblem: n.nl_atol_res for m, n in zip(found.models, realized.nList)}
    assert by_model["vof"] == 1e-11 and by_model["flow"] != 1e-11


def test_a_tolerance_for_an_explicit_shallow_water_solve_is_refused_by_name(dam3bumps):
    name = dam3bumps["solution_paths"]["discretizations"][0]["name"]
    doc = copy.deepcopy(dam3bumps)
    _entry(doc, name)["solver"] = dict(_entry(doc, name).get("solver") or {}, tolerance=1e-8)
    with pytest.raises(DispatchError, match="solver.tolerance 1e-08; cell sw2dcv .* solves explicitly"):
        dispatch(doc, name)


# ---- LINEAR_FRICTION ---------------------------------------------------------------------------------------------------

def test_the_linear_friction_hint_reaches_swflows_physical_parameters(dam3bumps, tmp_path):
    from proteus import DispatchRun
    from ymf.symbolic.split import split_problem
    name = dam3bumps["solution_paths"]["discretizations"][0]["name"]
    doc = copy.deepcopy(dam3bumps)
    entry = _entry(doc, name)
    target = entry["subproblems"][0] if entry.get("subproblems") else entry
    target["proteus"] = dict(target.get("proteus") or {}, LINEAR_FRICTION=1)
    found, split = dispatch(doc, name), split_problem(doc, name)
    (model,) = found.models
    assert model.coefficients["LINEAR_FRICTION"] == 1 and model.sources["LINEAR_FRICTION"] == "hint"
    realized = DispatchRun.realize(doc, found, split, {"h": 0.5}, "linfric", str(tmp_path), 1)
    assert realized.problem.physical_parameters["LINEAR_FRICTION"] == 1
    assert realized.pList[0].coefficients.LINEAR_FRICTION == 1
    # unstated: SWFlow's own 0, and the dispatch carries no such flag (its record is as it was)
    plain = dispatch(dam3bumps, name)
    assert "LINEAR_FRICTION" not in plain.models[0].coefficients


