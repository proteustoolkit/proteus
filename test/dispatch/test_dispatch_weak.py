"""C51 round 2: a dispatched run records the weak form each of its models solves, and the record is the kernel's.

* every family of the dam-break deck (RANS2P, VOF, NCLS, RDLS, MCorr; CLSVOF; the RANS3PF projection cell with
  PresInc, Pres, PresInit) has a weak form that ymf's schema accepts, with the stabilization as terms;
* the tau (and the shock-capturing viscosity) the recorded formulas give at a quadrature point is the kernel's, to
  rounding, from a run of the deck (``weak_tau_probe.py``, in a process of its own);
* ``pro run`` writes the record with the output, ``--check`` reruns and compares it, and an archive from before the
  record is given it without a solve;
* a lag the kernel cannot honour (VOF's tau always takes the current velocity) is refused, not recorded as stated.
"""
import copy
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic.split")
pytest.importorskip("strictyaml")
numpy = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))


def _doc(name="dambreak.ymf"):
    from ymf.closure import load
    doc, _, _ = load(os.path.join(HERE, name))
    return doc


def _forms(discretization):
    from proteus import DispatchWeak
    from proteus.Dispatch import dispatch
    return DispatchWeak.weak_forms(dispatch(_doc(), discretization))


@pytest.mark.parametrize("discretization, expected", [
    ("level_set_five", {"flow": ("ASGS", "metric", True), "vof": ("SUPG", "metric", False),
                        "ncls": ("SUPG", "metric", False), "rdls": ("SUPG", "metric", False),
                        "mcorr": ("none", None, None)}),
    ("level_set_clsvof", {"flow": ("ASGS", "metric", True), "clsvof": ("none", None, None)}),
    ("clsvof_projection", {"clsvof": ("none", None, None), "flow": ("graph_viscosity_smoothness", None, None),
                           "pressureInc": ("none", None, None), "pressure": ("none", None, None),
                           "pressureInit": ("none", None, None)}),
])
def test_every_family_records_a_weak_form_ymf_accepts(discretization, expected):
    import strictyaml
    from ymf import stabilization
    from ymf.schema import WeakFormDef
    forms = _forms(discretization)
    assert {k: (v["stabilization"]["method"], v["stabilization"].get("tau"), v["stabilization"].get("lagged"))
            for k, v in forms.items()} == expected
    for name, entry in forms.items():
        # the schema's own check of the entry, and the stabilization block's own (terms for a residual-based method)
        strictyaml.as_document(entry, WeakFormDef)
        stabilization.weak_check(entry["stabilization"], name)
        assert entry["provenance"] == "proteus_derived"


def test_the_scalar_families_state_the_shock_capturing_the_dispatch_set():
    forms = _forms("level_set_five")
    vof = forms["vof"]["stabilization"]
    assert vof["shock_capturing"] == {"factor": 0.5, "lagged": True, "beta": 1.5, "reference": 1.0}
    rdls = forms["rdls"]["stabilization"]
    assert rdls["shock_capturing"] == {"factor": 0.9, "lagged": False, "beta": 1.0}
    assert forms["flow"]["stabilization"]["shock_capturing"] == {"factor": 0.5, "lagged": True}
    assert forms["mcorr"]["stabilization"]["shock_capturing"] == "none"


def test_the_element_size_tau_is_recorded_when_the_metric_is_off():
    from proteus import DispatchWeak
    from proteus.Dispatch import dispatch
    doc = _doc()
    entry = [d for d in doc["solution_paths"]["discretizations"] if d["name"] == "level_set_five"][0]
    for sub in entry["subproblems"]:
        if sub["name"] == "vof":
            sub["stabilization"] = dict(sub["stabilization"], tau="element_size")
    found = dispatch(doc, "level_set_five")
    assert found["vof"].coefficients["useMetrics"] == 0.0
    forms = DispatchWeak.weak_forms(found)
    vof = forms["vof"]["stabilization"]
    assert vof["tau"] == "element_size"
    assert DispatchWeak.evaluate(vof["tau_formulas"]["tau"], A0=3.0, nrm_a=2.0, h=0.5) == pytest.approx(
        1.0 / (2 * 2.0 / 0.5 + 3.0 + 1e-8), rel=1e-14)


def test_a_blend_of_taus_is_refused():
    from proteus import DispatchWeak
    from proteus.Dispatch import dispatch
    found = dispatch(_doc(), "level_set_five")
    found["vof"].coefficients["useMetrics"] = 0.5          # a hint can state it; the spec's tau word cannot
    with pytest.raises(ValueError, match="blends the metric tau"):
        DispatchWeak.weak_forms(found)


@pytest.mark.parametrize("sub_name", ["vof", "ncls"])
def test_a_lag_the_kernel_does_not_implement_is_refused(sub_name):
    from proteus.Dispatch import DispatchError, dispatch
    doc = _doc()
    entry = [d for d in doc["solution_paths"]["discretizations"] if d["name"] == "level_set_five"][0]
    for sub in entry["subproblems"]:
        if sub["name"] == sub_name:
            sub["stabilization"] = dict(sub["stabilization"], lagged=True)
    with pytest.raises(DispatchError, match="current time level"):
        dispatch(doc, "level_set_five")


def test_rdls_lagged_true_is_dispatched_and_recorded():
    """RDLS's kernel lags tau's dH (lag_subgridError = 1) and its SubgridError takes ``lag``: C0 r24 (it was refused
    until then). The dispatch sets ``subgridError.lag`` (TwoPhaseFlow's SubgridErrorOptions), the weak form records it."""
    from proteus import DispatchWeak
    from proteus.Dispatch import dispatch
    doc = _doc()
    entry = [d for d in doc["solution_paths"]["discretizations"] if d["name"] == "level_set_five"][0]
    for sub in entry["subproblems"]:
        if sub["name"] == "rdls":
            sub["stabilization"] = dict(sub["stabilization"], lagged=True)
    found = dispatch(doc, "level_set_five")
    assert found["rdls"].numerics["subgridError.lag"] is True
    forms = DispatchWeak.weak_forms(found)
    assert forms["rdls"]["stabilization"]["lagged"] is True
    # the other scalar transport models still state what their kernels do
    assert forms["vof"]["stabilization"]["lagged"] is False and forms["ncls"]["stabilization"]["lagged"] is False


def _probe(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current",
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    env.setdefault("FI_PROVIDER", "tcp")
    ran = subprocess.run([sys.executable, os.path.join(HERE, "weak_tau_probe.py")], cwd=str(tmp_path),
                         capture_output=True, text=True, timeout=900, env=env)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    (line,) = [x for x in ran.stdout.splitlines() if x.startswith("WEAK_TAU ")]
    return json.loads(line[len("WEAK_TAU "):])


def test_the_recorded_tau_is_the_one_the_kernel_uses(tmp_path):
    """VOF, NCLS: tau from the residual difference on 40 elements; RANS2P: tau_v from the kernel's own
    ``numerical_viscosity`` at every quadrature point far from the interface, where the lagged velocity differs from the
    current one (so the check tells the two apart); the shock-capturing viscosity of VOF, NCLS and RDLS against the
    kernel's stored one. RDLS's tau is not probed (the dispatched RDLS has no time term to difference), and
    RANS2P's tau_p and shock capturing are not either."""
    result = _probe(tmp_path)
    for family, minimum in (("vof", 40), ("ncls", 40), ("flow", 100), ("vof_shock_capturing", 100),
                            ("ncls_shock_capturing", 100), ("rdls_shock_capturing", 100)):
        kernel, recorded = numpy.array(result[family]["kernel"]), numpy.array(result[family]["recorded"])
        assert len(kernel) >= minimum, family
        assert numpy.allclose(kernel, recorded, rtol=1e-9, atol=0), (family, numpy.abs(kernel / recorded - 1).max())
    assert result["flow"]["lagged"] is True
    assert max(result["flow"]["lag_difference"]) > 1e-2       # the lagged velocity is not the current one there
    assert max(result["vof"]["fit"]) < 1e-9                   # the three test functions agree on one tau


def _env(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current",
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    env.setdefault("FI_PROVIDER", "tcp")
    return env


def _pro(args, cwd, tmp_path):
    return subprocess.run([sys.executable, "-m", "proteus.cli"] + args, cwd=str(cwd), capture_output=True,
                          text=True, timeout=900, env=_env(tmp_path))


def test_pro_run_records_the_weak_forms_and_an_old_archive_is_given_them(tmp_path):
    from ymf.archive import read_ymf  # noqa: F401 (the archive is ymf text)
    import yaml
    spec = os.path.join(HERE, "dambreak_short.ymf")
    ran = _pro(["run", spec, "--outdir", str(tmp_path)], tmp_path, tmp_path)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    (record,) = [f for f in os.listdir(str(tmp_path)) if f.endswith(".archive.ymf")]
    text = (tmp_path / record).read_text()
    archive = yaml.safe_load(text)
    (output,) = archive["outputs"].values()
    step = output["transformations"]["discrete_to_weak"]
    assert sorted(step["weak_forms"]) == ["flow", "mcorr", "ncls", "rdls", "vof"]
    assert step["weak_forms"]["flow"]["stabilization"]["lagged"] is True
    assert "closed" in text.split("ymf_state:")[1].splitlines()[0]
    # an archive from before the record: the step removed, as an older proteus wrote it
    del output["transformations"]["discrete_to_weak"]
    old = tmp_path / "old.archive.ymf"
    old.write_text(yaml.safe_dump(archive, allow_unicode=True, sort_keys=False))
    ran = _pro(["run", str(old), "--outdir", str(tmp_path)], tmp_path, tmp_path)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    assert "weak form added" in ran.stdout
    again = yaml.safe_load(old.read_text())
    (output,) = again["outputs"].values()
    assert output["transformations"]["discrete_to_weak"]["weak_forms"] == step["weak_forms"]
