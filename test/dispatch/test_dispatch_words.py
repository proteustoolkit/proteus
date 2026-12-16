"""The words of ymf 0.3.8 (C42 round 10) in a sub-problem record: ``pin`` and ``stabilization.background_diffusion`` (C0 round 33).

An older reader ignored both silently (they are new keys of a sub-problem record). ``Dispatch`` now sends each to the model
setting that implements it, RDLS, and refuses it by name for a cell that has none:

* ``pin: {unknown, within}`` is RDLS's weak Dirichlet condition (``setZeroLSweakDirichletBCsSimple``): the dofs within
  ``epsFact h`` of zero keep their starting value. ``within`` can only be the sign's own width (the kernel reads ``epsFact``).
* ``stabilization.background_diffusion: {factor, of, beyond}`` is ``Coefficients.backgroundDiffusionFactor``: RDLS.h adds the
  viscosity ``factor h_e`` where ``|phi| > 2 epsFact h``; ``beyond`` can only be that band, ``of`` the level set it reads.

Nothing is solved; the spec is dambreak_short.ymf's ``level_set_five`` (VOF, NCLS, RDLS with ``εr = 0.75 h``, MCorr).
"""
import copy
import os

import pytest

pytest.importorskip("ymf.explicit")

from proteus.Dispatch import DispatchError, dispatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DISC = "level_set_five"
BLOCK = {"factor": 0.02, "of": "φs", "beyond": "2 εr"}


@pytest.fixture(scope="module")
def spec():
    from ymf.closure import load, plain
    doc, _, _ = load(os.path.join(HERE, "dambreak_short.ymf"))
    return plain(doc)


def _with(spec, sub, **words):
    """A copy of the spec whose sub-problem ``sub`` has the words: ``pin=`` and ``background_diffusion=``."""
    doc = copy.deepcopy(spec)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISC)
    target = next(s for s in entry["subproblems"] if s["name"] == sub)
    if "pin" in words:
        target["pin"] = words["pin"]
    if "background_diffusion" in words:
        target["stabilization"] = dict(target.get("stabilization") or {"method": "SUPG"},
                                       background_diffusion=words["background_diffusion"])
    return doc


def _model(found, sub):
    return next(m for m in found.models if m.subproblem == sub)


def test_the_spec_without_the_words_is_dispatched_as_before(spec):
    rdls = _model(dispatch(spec, DISC), "rdls")
    assert "backgroundDiffusionFactor" not in rdls.coefficients and "pin" not in rdls.sources
    assert rdls.sources["weakDirichletConditions"] == "cell"


# ---- pin ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("within", ["εr", "0.75 h"])
def test_a_pin_of_the_signs_width_is_rdls_weak_dirichlet_condition(spec, within):
    found = dispatch(_with(spec, "rdls", pin={"unknown": "φ", "within": within}), DISC)
    rdls = _model(found, "rdls")
    assert rdls.sources["pin"] == "spec" and rdls.sources["weakDirichletConditions"] == "spec"
    assert rdls.physics["weakDirichletConditions"] == {0: "{module}.setZeroLSweakDirichletBCsSimple"}
    assert rdls.coefficients["epsFact"] == 0.75


@pytest.mark.parametrize("pin,message", [
    ({"unknown": "φ", "within": "2 εr"}, r"pin.within '2 εr' is 1.5 h; RDLS freezes the dofs within epsFact h = 0.75 h"),
    ({"unknown": "φ", "within": "h"}, r"pin.within 'h' is 1 h; RDLS freezes the dofs within epsFact h = 0.75 h"),
    ({"unknown": "p", "within": "εr"}, r"pin.unknown is 'p', and the sub-problem solves φ"),
    ({"unknown": "φ", "within": "εr", "to": "zero"}, r"pin.to is 'zero'; the only value is start_value"),
    ({"unknown": "φ", "within": "nonsense"}, r"width nonsense is not bound by the discretization"),
])
def test_a_pin_rdls_does_not_implement_is_refused_by_name(spec, pin, message):
    with pytest.raises(DispatchError, match=message) as raised:
        dispatch(_with(spec, "rdls", pin=pin), DISC)
    assert raised.value.subproblem == "rdls"


@pytest.mark.parametrize("sub", ["vof", "ncls", "mcorr", "flow"])
def test_a_pin_on_a_cell_without_one_is_refused_naming_the_cell_and_who_has_it(spec, sub):
    with pytest.raises(DispatchError, match=r"%s: the sub-problem states pin, and cell \w+ \(\w+\) has no setting that "
                                            r"implements it .*cells that do: rdls\)" % sub) as raised:
        dispatch(_with(spec, sub, pin={"unknown": "φ", "within": "εr"}), DISC)
    assert raised.value.subproblem == sub


# ---- stabilization.background_diffusion -------------------------------------------------------------------------

def test_background_diffusion_is_rdls_background_diffusion_factor(spec):
    rdls = _model(dispatch(_with(spec, "rdls", background_diffusion=BLOCK), DISC), "rdls")
    assert rdls.coefficients["backgroundDiffusionFactor"] == 0.02
    assert rdls.sources["backgroundDiffusionFactor"] == "spec"
    # the rest of the stabilization is what it was
    assert rdls.numerics["shockCapturing.shockCapturingFactor"] == 0.9 and rdls.numerics["subgridError.lag"] is False


@pytest.mark.parametrize("block,message", [
    (dict(BLOCK, beyond="εr"), r"beyond 'εr' is 0.75 h; RDLS adds the viscosity where \|phi\| > 2 epsFact h = 1.5 h"),
    (dict(BLOCK, beyond="3 εr"), r"beyond '3 εr' is 2.25 h; RDLS adds the viscosity where \|phi\| > 2 epsFact h = 1.5 h"),
    (dict(BLOCK, of="φ"), r"background_diffusion.of is 'φ', and the sub-problem reads φs"),
    (dict(BLOCK, beyond="2 nonsense"), r"width nonsense is not bound by the discretization"),
])
def test_a_background_diffusion_rdls_does_not_implement_is_refused_by_name(spec, block, message):
    with pytest.raises(DispatchError, match=message) as raised:
        dispatch(_with(spec, "rdls", background_diffusion=block), DISC)
    assert raised.value.subproblem == "rdls"


@pytest.mark.parametrize("sub", ["vof", "ncls", "flow"])
def test_background_diffusion_on_a_cell_without_it_is_refused_naming_the_cell_and_who_has_it(spec, sub):
    with pytest.raises(DispatchError, match=r"%s: the sub-problem states stabilization.background_diffusion, and cell "
                                            r"\w+ \(\w+\) has no setting that implements it .*cells that do: rdls\)" % sub) as raised:
        dispatch(_with(spec, sub, background_diffusion=BLOCK), DISC)
    assert raised.value.subproblem == sub


def test_background_diffusion_reaches_the_model_the_run_builds(spec, tmp_path):
    """Through ``DispatchRun.realize``: the RDLS coefficients object the run solves with carries the stated factor (the
    kernel reads ``coefficients.backgroundDiffusionFactor`` at every residual), the other models do not have one."""
    from ymf.symbolic.split import split_problem
    from proteus import DispatchRun
    out = {}
    for factor in (None, 0.02):
        doc = _with(spec, "rdls", background_diffusion=dict(BLOCK, factor=factor)) if factor else copy.deepcopy(spec)
        found, split = dispatch(doc, DISC), split_problem(doc, DISC)
        with DispatchRun.petsc_options_restored():
            run = DispatchRun.realize(doc, found, split, {"h": 0.2576}, "words%s" % factor, str(tmp_path), 1)
        out[factor] = {type(p.coefficients).__module__.rpartition(".")[2]: p.coefficients for p in run.pList}
    assert out[None]["RDLS"].backgroundDiffusionFactor == 0.01      # the kernel's own default
    assert out[0.02]["RDLS"].backgroundDiffusionFactor == 0.02
    assert not any(hasattr(c, "backgroundDiffusionFactor") for k, c in out[0.02].items() if k != "RDLS")
