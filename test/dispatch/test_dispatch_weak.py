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


def _probe(tmp_path, *args):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current",
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    env.setdefault("FI_PROVIDER", "tcp")
    ran = subprocess.run([sys.executable, os.path.join(HERE, "weak_tau_probe.py"), *args], cwd=str(tmp_path),
                         capture_output=True, text=True, timeout=900, env=env)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    (line,) = [x for x in ran.stdout.splitlines() if x.startswith("WEAK_TAU ")]
    return json.loads(line[len("WEAK_TAU "):])


def test_the_recorded_tau_is_the_one_the_kernel_uses(tmp_path):
    """VOF, NCLS: tau from the residual difference on 40 elements; RANS2P: tau_v from the kernel's own
    ``numerical_viscosity`` at every quadrature point far from the interface, where the lagged velocity differs from the
    current one (so the check tells the two apart); the shock-capturing viscosity of VOF, NCLS, RDLS and RANS2P
    against the kernel's stored one; RANS2P's tau_p from the pressure-stabilizing term of the residual (the
    difference between PRESSURE_SGE 1 and 0, on 128 velocity rows). RDLS's tau is not probed (the dispatched RDLS has
    no time term to difference)."""
    result = _probe(tmp_path)
    for family, minimum in (("vof", 40), ("ncls", 40), ("flow", 100), ("vof_shock_capturing", 100),
                            ("ncls_shock_capturing", 100), ("rdls_shock_capturing", 100),
                            ("flow_shock_capturing", 100), ("flow_tau_p", 100)):
        kernel, recorded = numpy.array(result[family]["kernel"]), numpy.array(result[family]["recorded"])
        assert len(kernel) >= minimum, family
        # rows of a residual difference can be zero where the recorded sum is: compare to the largest entry
        assert numpy.abs(kernel - recorded).max() <= 1e-9 * numpy.abs(recorded).max(), (family,)
    assert result["flow"]["lagged"] is True
    assert max(result["flow"]["lag_difference"]) > 1e-2       # the lagged velocity is not the current one there
    low, high = result["flow_tau_p"]["tau_p_range"]
    assert high > 2 * low                                     # tau_p varies over the points: the check tells formulas apart
    assert max(result["vof"]["fit"]) < 1e-9                   # the three test functions agree on one tau


def _rans3pf_forms(method, **extra):
    from proteus import DispatchWeak
    from proteus.Dispatch import dispatch
    doc = _doc("dambreak_short_projection.ymf")
    entry = [d for d in doc["solution_paths"]["discretizations"] if d["name"] == "clsvof_projection"][0]
    for sub in entry["subproblems"]:
        if sub["name"] == "flow":
            sub["stabilization"] = dict({"method": method}, **extra)
    return DispatchWeak.weak_forms(dispatch(doc, "clsvof_projection"))["flow"]


@pytest.mark.parametrize("method, tau", [("SUPG", "metric"), ("residual_shock_capturing", "metric")])
def test_rans3pf_records_its_taus_in_a_form_ymf_accepts(method, tau):
    import strictyaml
    from ymf import stabilization
    from ymf.schema import WeakFormDef
    entry = _rans3pf_forms(method)
    block = entry["stabilization"]
    assert block["method"] == method and block["tau"] == tau
    strictyaml.as_document(entry, WeakFormDef)
    stabilization.weak_check(block, "flow")
    if method == "SUPG":
        assert block["lagged"] is True and "tau_v" in block["tau_formulas"] and "tau_p" not in block["tau_formulas"]
        assert "commented out" in entry["derivation"]     # tau_p is computed by the kernel and unused
        assert block["constants"]["hFactor"] == 0.5       # P2 velocity
    else:
        assert block["shock_capturing"] == {"factor": 0.5, "lagged": True}


def test_rans3pf_lagged_false_is_refused_because_the_kernel_always_uses_the_extrapolated_velocity():
    from proteus.Dispatch import DispatchError
    with pytest.raises(DispatchError, match="extrapolated velocity"):
        _rans3pf_forms("SUPG", lag=False)
    assert _rans3pf_forms("SUPG", lag=True)["stabilization"]["lagged"] is True


def test_the_rans3pf_recorded_taus_are_the_kernels(tmp_path):
    """RANS3PF (the projection deck, flow sub-problem set to SUPG): the residual with USE_SUPG 1 minus with 0 on a
    state of known strong residual (zero velocity, random time history, the model's velocityStar random) is the SUPG
    term with tau_v at every quadrature point, summed per velocity row (1188 rows); and ``residual_shock_capturing``:
    the viscosity the kernel stores at each point (1911) against ``C_dc |R_m| / sqrt(G:G)``."""
    for mode, family, minimum in (("--rans3pf", "rans3pf_tau_v", 1000),
                                  ("--rans3pf-shock-capturing", "rans3pf_shock_capturing", 1000)):
        result = _probe(tmp_path, mode)[family]
        kernel, recorded = numpy.array(result["kernel"]), numpy.array(result["recorded"])
        assert len(kernel) >= minimum, family
        assert numpy.abs(kernel - recorded).max() <= 1e-9 * numpy.abs(recorded).max(), family
        assert numpy.abs(recorded).max() > 0


def test_the_element_size_taus_are_the_kernels(tmp_path):
    """C51 round 4: the element-size taus (``tau: element_size``, ``useMetrics`` 0) of RANS2P and RANS3PF, probed the way
    the metric ones are. RANS2P (the dam-break deck's flow sub-problem): tau_v from the kernel's ``numerical_viscosity``
    at the quadrature points far from the interface (661), tau_p from the pressure-stabilizing term of the residual
    (128 rows), the shock-capturing viscosity (661); RANS3PF (the projection deck, SUPG): tau_v from the SUPG term of the
    residual (1188 rows) and ``residual_shock_capturing`` (1911 points). Each is also not the metric tau's number: the
    kernel's values change by 80-250 % between the two settings, so a record of the wrong one would fail."""
    result = _probe(tmp_path, "--element-size")
    assert result["flow"]["tau"] == "element_size"
    assert result["flow"]["tau_v_formula"] == "1/(4 mu/h**2 + 2 nrm_a/h + abs(A0))"
    for family, minimum in (("flow", 100), ("flow_tau_p", 100), ("flow_shock_capturing", 100)):
        kernel, recorded = numpy.array(result[family]["kernel"]), numpy.array(result[family]["recorded"])
        assert len(kernel) >= minimum, family
        assert numpy.abs(kernel - recorded).max() <= 1e-9 * numpy.abs(recorded).max(), family
    for mode, family, minimum in (("--rans3pf-element-size", "rans3pf_tau_v", 1000),
                                  ("--rans3pf-element-size-shock-capturing", "rans3pf_shock_capturing", 1000)):
        found = _probe(tmp_path, mode)[family]
        assert found["form"]["tau"] == "element_size"
        kernel, recorded = numpy.array(found["kernel"]), numpy.array(found["recorded"])
        assert len(kernel) >= minimum, family
        assert numpy.abs(kernel - recorded).max() <= 1e-9 * numpy.abs(recorded).max(), family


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


# --- C51 close-out (c): the momentum and pressure terms at a quadrature point, 1, 2 and 4 ranks ---------------------------

def _probe_lines(tmp_path, ranks, *args):
    """The ``WEAK_TAU`` objects every rank of ``weak_tau_probe.py`` prints (``mpiexec -n ranks`` when ranks > 1; the
    ranks share one directory for the deck's output)."""
    shared = tmp_path / ("ranks%d" % ranks)
    shared.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current",
               WEAK_PROBE_DIR=str(shared), PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    env.setdefault("FI_PROVIDER", "tcp")
    command = [sys.executable, os.path.join(HERE, "weak_tau_probe.py"), *args]
    if ranks > 1:
        import shutil
        if shutil.which("mpiexec") is None:
            pytest.skip("no mpiexec")
        command = ["mpiexec", "-n", str(ranks)] + command
    ran = subprocess.run(command, cwd=str(tmp_path), capture_output=True, text=True, timeout=1500, env=env)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    lines = [json.loads(x[len("WEAK_TAU "):]) for x in ran.stdout.splitlines() if x.startswith("WEAK_TAU ")]
    assert len(lines) == ranks
    return lines


def _pooled(lines, key, name):
    """``(kernel, recorded, recorded with the plain mu)`` pooled over the ranks' rows."""
    parts = [line[key][name] if isinstance(line[key][name], dict) and "kernel" in line[key][name] else line[key][name]
             for line in lines]
    return tuple(numpy.concatenate([numpy.array(p[k]) for p in parts]) for k in ("kernel", "recorded", "recorded_mu_not_scaled"))


@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("mode, tau", [("--rans2p-terms", "metric"), ("--rans2p-terms-element-size", "element_size")])
def test_the_rans2p_momentum_and_pressure_terms_are_the_recorded_ones(tmp_path, ranks, mode, tau):
    """RANS2P (the dam-break deck's flow, serial and on 2 and 4 ranks): the kernel's stabilization terms, isolated by
    residual differences (``VELOCITY_SGE`` for ``τ_v R_m·(ρ ε (v_τ·∇)w)``, ``PRESSURE_SGE`` for ``ε τ_p R_c ∇·w``,
    ``PRESSURE_PROJECTION_STABILIZATION`` for ``ε τ_v R_m·∇q`` on a constant pressure), against the recorded terms with the
    strong residual written out (nonconservative form, a linear velocity and pressure, a random lagged velocity and time
    history), at ε = 1 and with a porosity that differs from element to element (1 and 0.7), and with viscosities that make
    tau's diffusive part as large as its time part. Rows: 68 + 68 velocity rows and 34 pressure rows far from the
    interface, whatever the number of ranks. The recorded ``mu`` is the momentum diffusion tensor's (1, 1) entry, which
    carries ε: with the plain ``μ`` the viscous case is off by 24 to 56 %."""
    lines = _probe_lines(tmp_path, ranks, mode)
    assert all(line["rans2p_terms"]["tau"] == tau for line in lines)
    for variant in ("eps_1", "eps_varying", "eps_varying_viscous"):
        for name, rows in (("momentum", 68), ("continuity", 68), ("pressure", 34)):
            kernel, recorded, plain = _pooled(
                [{"x": line["rans2p_terms"][variant]} for line in lines], "x", name)
            assert len(kernel) == rows, (variant, name)
            assert numpy.abs(kernel - recorded).max() <= 1e-9 * numpy.abs(recorded).max(), (variant, name)
            if variant == "eps_varying_viscous":
                assert numpy.abs(kernel - plain).max() > 1e-2 * numpy.abs(recorded).max(), (variant, name)


@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("mode, tau", [("--rans3pf-terms", "metric"), ("--rans3pf-terms-element-size", "element_size")])
def test_the_rans3pf_supg_term_with_a_velocity_is_the_recorded_one(tmp_path, ranks, mode, tau):
    """RANS3PF (the projection deck's flow, P2 velocity, SUPG), serial and on 2 and 4 ranks: ``USE_SUPG`` 1 minus 0 in a
    state with a linear velocity (so ``R_m = ρ ε (α v + β) + ρ ε (v*·∇)v - ρ ε g`` with the extrapolated velocity ``v*``
    random at every point, a random history), 1188 velocity rows, ε = 1, and with a large viscosity. The pressure is not an
    unknown of this model, and the porosity (1 - q_vos) is probed for RANS2P only: a solid fraction brings in the sediment
    closure's drag, which the record states in words."""
    lines = _probe_lines(tmp_path, ranks, mode)
    assert all(line["rans3pf_terms"]["tau"] == tau for line in lines)
    for variant in ("v_nonzero", "v_nonzero_viscous"):
        kernel, recorded, _ = _pooled([{"x": {"x": line["rans3pf_terms"][variant]}} for line in lines], "x", "x")
        assert len(kernel) == 1188, variant
        assert numpy.abs(kernel - recorded).max() <= 1e-9 * numpy.abs(recorded).max(), variant
