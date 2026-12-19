"""C51 tail: ``ymf_run`` passes a spec's ``stabilization.metric`` (ymf 0.3.10) and ``tau`` to the ADR path.

``ADRProblem.run``/``emit_pn`` take ``metric=`` (``reference`` | ``equilateral``, the element metric of the metric taus) and
``tau=`` (``metric`` | ``element_size``). The spec states them in the ``stabilization`` block of the weak form a
discretization solves (or of the entry); ``proteus.cli.ymfrun.stabilization_words`` reads them. Here: a spec that states
``metric: equilateral`` gives, through ymfrun, the tau of ``ADRProblem`` called with ``metric='equilateral'`` (bitwise: the
same code path), an unstated spec gives the default's, a stated tau reaches the run the same way, an unknown word is refused
by name, and the weak form the archive records says the metric it was solved with (so the input's agrees with it).
"""
import copy
import os
import tempfile

import numpy
import pytest

ymf_symbolic = pytest.importorskip("ymf.symbolic")
vocabulary = pytest.importorskip("ymf.vocabulary")
if "METRICS" not in dir(vocabulary):
    pytest.skip("ymf before 0.3.10 has no stabilization.metric word", allow_module_level=True)
from ymf import closure  # noqa: E402

from proteus import ADRProblem  # noqa: E402
from proteus.cli import ymfrun  # noqa: E402

import test_weak_closure  # noqa: E402

TERMS = """        terms: {momentum: "+ Σ_K ∫K τ_v R_m·(ρ (v·∇)w + μ Δw + ∇q) dx + Σ_K ∫K τ_v ρ v·((∇w) R_m) dx"}"""
BLOCK = """      stabilization:
        method: ASGS
        tau: metric
        metric: equilateral
        lagged: false
        shock_capturing: none
        constants: {Ct: 4.0, Cd: 36.0, epsilon: 1.0}
""" + TERMS
#: the weak form states the method and its terms, and the metric or tau word under test
WORDS = """      stabilization:
        method: ASGS
%s
        lagged: false
        shock_capturing: none
""" + TERMS

REALIZATION = {"cells": 4}
SPACES = {"v_0": ("CG", 1), "v_1": ("CG", 1), "p": ("CG", 1)}


def load(block):
    path = os.path.join(tempfile.mkdtemp(), "channel.ymf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(test_weak_closure.POISEUILLE % block)
    doc, _, _ = closure.load(path)
    return doc, ymf_symbolic.adr_problem(doc), doc["solution_paths"]["discretizations"][0]


def run_model(problem, **words):
    return ADRProblem.run(problem, SPACES, 4, stabilization="supg/pspg", **words)[1]


def test_a_spec_stating_the_equilateral_metric_gives_the_tau_of_adrproblem_with_that_metric(tmp_path):
    os.chdir(tmp_path)
    doc, problem, entry = load(BLOCK)
    kwargs = ymfrun.run_arguments(doc, problem, entry["name"], REALIZATION)
    assert kwargs["metric"] == "equilateral" and kwargs["tau"] == "metric"       # both stated in BLOCK
    through_ymfrun = ADRProblem.run(problem, name="adr", **kwargs)[1]
    direct = run_model(problem, metric="equilateral")
    default = run_model(problem)
    assert through_ymfrun.stabilization.metric == "equilateral"
    assert (through_ymfrun.stabilization.tau[0] == direct.stabilization.tau[0]).all()
    assert not numpy.allclose(through_ymfrun.stabilization.tau[0], default.stabilization.tau[0], rtol=1e-3)
    # the weak form Proteus derives for it states the metric, and the input's (which states it) agrees
    record, disagreements = ymfrun.weak_record(doc, problem, entry)
    assert record["weak_form"]["stabilization"]["metric"] == "equilateral" and disagreements == []
    assert ymfrun.blockers(doc, problem, entry) == []


def test_an_unstated_metric_changes_nothing(tmp_path):
    os.chdir(tmp_path)
    doc, problem, entry = load("")
    kwargs = ymfrun.run_arguments(doc, problem, entry["name"], REALIZATION)
    assert "metric" not in kwargs and "tau" not in kwargs
    through_ymfrun = ADRProblem.run(problem, name="adr", **kwargs)[1]
    default = run_model(problem)
    assert through_ymfrun.stabilization.metric == "reference"
    assert (through_ymfrun.stabilization.tau[0] == default.stabilization.tau[0]).all()
    assert (through_ymfrun.stabilization.tau[1] == default.stabilization.tau[1]).all()
    # a spec that states the default metric is the default too
    doc, problem, entry = load(WORDS % "        metric: reference")
    assert ymfrun.run_arguments(doc, problem, entry["name"], REALIZATION)["metric"] == "reference"
    stated = ADRProblem.run(problem, name="adr", **ymfrun.run_arguments(doc, problem, entry["name"], REALIZATION))[1]
    assert (stated.stabilization.tau[0] == default.stabilization.tau[0]).all()


def test_a_stated_tau_reaches_the_run(tmp_path):
    os.chdir(tmp_path)
    doc, problem, entry = load(WORDS % "        tau: element_size")
    kwargs = ymfrun.run_arguments(doc, problem, entry["name"], REALIZATION)
    assert kwargs["tau"] == "element_size" and "metric" not in kwargs
    through_ymfrun = ADRProblem.run(problem, name="adr", **kwargs)[1]
    direct = run_model(problem, tau="element_size")
    # not bitwise: the spec states a solver tolerance (1e-10) the direct call leaves at its default, and tau is lagged
    assert numpy.allclose(through_ymfrun.stabilization.tau[0], direct.stabilization.tau[0], rtol=1e-12, atol=0)
    assert not numpy.allclose(through_ymfrun.stabilization.tau[0], run_model(problem).stabilization.tau[0], rtol=1e-3)


def test_an_unknown_word_is_refused_by_name(tmp_path):
    os.chdir(tmp_path)
    doc, problem, entry = load(BLOCK)
    for key, value in (("metric", "cubic"), ("tau", "gauss")):
        bad = copy.deepcopy(doc)
        bad["model"]["weak_forms"][0]["stabilization"][key] = value
        with pytest.raises(ValueError, match="stabilization.%s %r is not one of" % (key, value)):
            ymfrun.stabilization_words(bad, entry)
        (reason,) = ymfrun.blockers(bad, problem, entry)
        assert value in reason
    # the entry and its weak form must not state two metrics
    two = copy.deepcopy(doc)
    two["solution_paths"]["discretizations"][0]["stabilization"] = {"method": "ASGS", "metric": "reference"}
    with pytest.raises(ValueError, match="states stabilization.metric reference, and the weak form"):
        ymfrun.stabilization_words(two, two["solution_paths"]["discretizations"][0])


def test_the_archive_of_a_run_records_the_metric_it_was_solved_with(tmp_path):
    spec = tmp_path / "case.ymf"
    spec.write_text(test_weak_closure.POISEUILLE % BLOCK, encoding="utf-8")
    run = test_weak_closure.pro("run", str(spec), "--outdir", "out", cwd=tmp_path)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert "ymf_state: closed" in run.stdout
    (output,) = test_weak_closure._archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    block = output["transformations"]["discrete_to_weak"]["weak_form"]["stabilization"]
    assert block["metric"] == "equilateral"
