"""C51: the weak form Proteus solved is part of the closure.

``pro run`` records, with every output, the weak form it solved (``transformations.discrete_to_weak``): derived by
:mod:`proteus.cli.weak`, the module ``pro weak`` writes with, so that the two give the same entry, byte for byte, for
the same spec. A Galerkin, a weak-Dirichlet (SIPG) and a SUPG/PSPG example each check that; the other tests read what
the record is compared with: the input's own weak form, an old archive, ``--check``.
"""
import json
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic")
pytest.importorskip("strictyaml")
import yaml  # noqa: E402

from ymf import closure  # noqa: E402

GALERKIN = """\
model:
  name: "Poisson"
  physical_model: {provenance: human_specified}
  strong_form:
    provenance: human_specified
    unknowns: [u]
    equation_formulation: "Poisson"
    equations: ["-Δu = 2π² sin(πx) sin(πy)  in Ω"]
    domain: "Ω = [0, 1] × [0, 1]"
    boundary_regions: [{name: wall, where: "∂Ω"}]
    boundary_conditions: [{region: wall, variable: u, type: dirichlet, value: 0.0}]
solution_paths:
  analytical:
    - name: exact
      provenance: human_specified
      method: closed_form
      solution: {formula: "u = sin(πx) sin(πy)"}
  discretizations:
    - name: P1
      provenance: human_specified
      finite_element: {fields: {family: CG, order: 1}}
      mesh: {cells: 4}
      solver: {type: linear}
"""

SIPG = """\
model:
  name: "Poisson equation on the unit square, u = 0 imposed weakly"
  physical_model: {provenance: human_specified, processes: [diffusion], assumptions: [steady]}
  strong_form:
    provenance: human_specified
    unknowns: [u]
    equation_formulation: "isotropic diffusion with constant source"
    equations:
      - "∇·(−a∇u) + r = 0  in Ω"
    domain: "Ω = [0, 1] × [0, 1]"
    boundary_regions:
      - {name: boundary, where: "∂Ω"}
    boundary_conditions:
      - {region: boundary, variable: u, type: dirichlet, value: 0.0, imposed: weak, form: symmetric}
    initial_conditions:
      - {field: u, type: constant, value: 0.0}
    coefficients:
      a: 1.0
      r: {formula: "16π sin(4πx) sin(4πy)"}
solution_paths:
  analytical:
    - name: sines
      provenance: human_specified
      method: closed_form
      solution:
        formula: "u = −sin(4πx) sin(4πy)/(2π)"
  discretizations:
    - name: P1
      provenance: human_specified
      finite_element: {fields: {family: CG, order: 1}}
      mesh: {cells: 8}
      quadrature: {degree: 3}
      solver: {type: nonlinear, nonlinear_solver: newton, linear_solver: superlu, tolerance: 1.0e-12}
"""

#: the scalar SUPG: a boundary layer at the outflow of a steady advection-diffusion problem (mesh Péclet number 31),
#: its weak form named by the discretization and stating only the method
ADVECTION_DIFFUSION = """\
model:
  name: "Advection-diffusion layer"
  physical_model: {provenance: human_specified, assumptions: [steady]}
  strong_form:
    provenance: human_specified
    unknowns: [u]
    equation_formulation: "scalar advection-diffusion"
    equations:
      - "∇·(β u − ε ∇u) = 0  in Ω"
    domain: "Ω = [0, 1] × [0, 1]"
    boundary_regions:
      - {name: inflow, where: "x = 0"}
      - {name: outflow, where: "x = 1"}
    boundary_conditions:
      - {region: inflow, variable: u, type: dirichlet, value: 1.0}
      - {region: outflow, variable: u, type: dirichlet, value: 0.0}
    coefficients:
      β: {formula: "(1, 0)"}
      ε: {value: 0.002}
  weak_forms:
    - label: stabilized
      provenance: human_specified
      derivation: "SUPG on the Galerkin form"
      solution_spaces: {trial: "H1", test: "H1_0"}
      bilinear: "Galerkin + Σ_K τ_K ∫K R (β·∇w)"
      linear: "l(w)"
      stabilization_method: "SUPG"
solution_paths:
  analytical: []
  discretizations:
    - name: p1_supg
      provenance: human_specified
      from_weak_form: stabilized
      finite_element: {fields: {family: CG, order: 1}}
      mesh: {cells: 16}
      solver: {type: nonlinear, nonlinear_solver: newton, linear_solver: superlu, tolerance: 1.0e-10}
"""

#: plane Poiseuille flow (ymf's example), equal-order P1 with SUPG/PSPG, on one coarse mesh; the input's weak form is
#: written by hand and states its stabilization as terms, which must agree with what Proteus solves
POISEUILLE = """\
model:
  name: "Plane Poiseuille flow"
  physical_model: {provenance: human_specified, assumptions: [steady]}
  strong_form:
    provenance: human_specified
    unknowns: [{name: v, rank: 1}, p]
    equation_formulation: "incompressible Navier-Stokes, primitive variables"
    equations:
      - "ρ ∂v/∂t + ∇·(ρ v⊗v) − μΔv + ∇p = f  in Ω"
      - "∇·v = 0  in Ω"
    domain: "Ω = [0, 4] × [0, 1]"
    boundary_regions:
      - {name: walls, where: "y = 0 or y = 1"}
      - {name: ends, where: "x = 0 or x = 4"}
      - {name: pressure_datum, where: "x = 0 and y = 0 or x = 4 and y = 0"}
    boundary_conditions:
      - {region: walls, variable: v, type: dirichlet, value: 0.0}
      - {region: ends, variable: v, type: periodic}
      - {region: ends, variable: p, type: periodic}
      - {region: pressure_datum, variable: p, type: dirichlet, value: 0.0}
    coefficients:
      ρ: {value: 1.0}
      μ: {value: 1.0}
      f: {formula: "(8, 0)"}
  weak_forms:
    - label: stabilized
      provenance: human_specified
      derivation: "residual-based SUPG/PSPG on the Galerkin form"
      solution_spaces: {trial: "H1", test: "H1"}
      bilinear: "Galerkin + Σ_K τ_K ∫K R·(ρ (v·∇)w + ∇q)"
      linear: "l(w)"
      stabilization_method: "SUPG/PSPG"
%s
solution_paths:
  analytical:
    - name: exact
      provenance: human_specified
      method: closed_form
      solution: {formula: "v = (4 y (1 - y), 0)\\np = 0"}
  discretizations:
    - name: equal_order_p1
      provenance: human_specified
      from_weak_form: stabilized
      finite_element: {velocity: {family: CG, order: 1}, pressure: {family: CG, order: 1}}
      mesh: {cells: 8}
      solver: {type: nonlinear, nonlinear_solver: newton, linear_solver: petsc, tolerance: 1.0e-10}
"""

AGREEING_BLOCK = """\
      stabilization:
        method: ASGS
        tau: metric
        lagged: false
        shock_capturing: none
        constants: {Ct: 4.0, Cd: 36.0, epsilon: 1.0}
        terms: {momentum: "+ Σ_K ∫K τ_v R_m·(ρ (v·∇)w + μ Δw + ∇q) dx + Σ_K ∫K τ_v ρ v·((∇w) R_m) dx"}"""


def pro(*args, cwd):
    return subprocess.run([sys.executable, "-m", "proteus.cli"] + list(args), cwd=cwd,
                          capture_output=True, text=True, timeout=900)


def _write(tmp_path, text, name):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _archive_outputs(tmp_path, name):
    _, outputs, _ = closure.load(str(tmp_path / name), check_state=False)
    return outputs


def _weak_forms(path):
    return {w["label"]: w for w in yaml.safe_load(path.read_text(encoding="utf-8"))["model"]["weak_forms"]}


def _text(entry):
    return yaml.safe_dump(entry, allow_unicode=True, sort_keys=False)


@pytest.mark.parametrize("spec, label", [
    (GALERKIN, "proteus_galerkin"),
    (SIPG, "proteus_galerkin"),
    (POISEUILLE % "", "proteus_supg_pspg"),
    (ADVECTION_DIFFUSION, "proteus_supg"),
], ids=["galerkin", "weak_dirichlet_sipg", "supg_pspg", "supg"])
def test_the_archived_weak_form_is_the_one_pro_weak_writes_byte_for_byte(tmp_path, spec, label):
    path = _write(tmp_path, spec, "case.ymf")
    run = pro("run", str(path), "--outdir", "out", cwd=tmp_path)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert "ymf_state: closed" in run.stdout
    weak = pro("weak", str(path), "--only", label, "-o", "case.weak.ymf", cwd=tmp_path)
    assert weak.returncode == 0, weak.stdout[-1500:] + weak.stderr[-1500:]
    written = _weak_forms(tmp_path / "case.weak.ymf")[label]
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    step = output["transformations"]["discrete_to_weak"]
    assert step["by"].startswith("proteus.cli.weak ")
    assert step["weak_form"] == written
    assert _text(step["weak_form"]) == _text(written)
    assert json.dumps(step["weak_form"], ensure_ascii=False) == json.dumps(written, ensure_ascii=False)


def test_the_supg_pspg_record_states_its_tau_as_terms_not_prose(tmp_path):
    path = _write(tmp_path, POISEUILLE % "", "case.ymf")
    assert pro("run", str(path), "--outdir", "out", cwd=tmp_path).returncode == 0
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    weak = output["transformations"]["discrete_to_weak"]["weak_form"]
    block = weak["stabilization"]
    assert (block["method"], block["tau"], block["lagged"], block["shock_capturing"]) == (
        "ASGS", "metric", False, "none")
    assert block["constants"] == {"Ct": 4.0, "Cd": 36.0, "epsilon": 1.0}
    assert set(block["tau_formulas"]) == {"tau_v", "tau_p"} and set(block["terms"]) == {"momentum", "pressure"}
    assert "NavierStokesASGS" not in weak["bilinear"] and "τ_v" in weak["bilinear"]
    assert output["transformations"]["discrete_to_weak"]["input_weak_form"] == "stabilized"


def test_the_scalar_supg_record_states_its_metric_tau_and_that_it_is_not_lagged(tmp_path):
    path = _write(tmp_path, ADVECTION_DIFFUSION, "case.ymf")
    assert pro("run", str(path), "--outdir", "out", cwd=tmp_path).returncode == 0
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    weak = output["transformations"]["discrete_to_weak"]["weak_form"]
    block = weak["stabilization"]
    assert (block["method"], block["tau"], block["lagged"], block["shock_capturing"]) == (
        "SUPG", "metric", False, "none")
    assert block["constants"] == {"CI": 1296.0}
    assert set(block["tau_formulas"]) == {"tau"} and set(block["terms"]) == {"supg"}
    assert "τ R" in weak["bilinear"]


def test_a_galerkin_output_says_it_has_no_stabilization_and_no_shock_capturing(tmp_path):
    path = _write(tmp_path, GALERKIN, "case.ymf")
    assert pro("run", str(path), "--outdir", "out", cwd=tmp_path).returncode == 0
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    step = output["transformations"]["discrete_to_weak"]
    assert step["weak_form"]["stabilization"] == {"method": "none", "shock_capturing": "none"}
    assert "input_weak_form" not in step           # the spec had no weak form: this one is derived from nothing but it


def test_a_weak_dirichlet_output_carries_the_boundary_terms_in_its_weak_form(tmp_path):
    path = _write(tmp_path, SIPG, "case.ymf")
    assert pro("run", str(path), "--outdir", "out", cwd=tmp_path).returncode == 0
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    weak = output["transformations"]["discrete_to_weak"]["weak_form"]
    assert weak["solution_spaces"]["test"] == "H1(Ω)"
    assert "imposed weakly (Nitsche, symmetric form)" in weak["boundary_conditions"]


# --- the input's own weak form ------------------------------------------------------------------------------------


def test_an_input_weak_form_that_states_what_is_solved_agrees(tmp_path):
    path = _write(tmp_path, POISEUILLE % AGREEING_BLOCK, "case.ymf")
    run = pro("run", str(path), "--outdir", "out", cwd=tmp_path)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]


@pytest.mark.parametrize("block, message", [
    # a stated tau is what Proteus solves (ymfrun passes it on): element_size is solved, so the tau agrees, and what
    # disagrees is the metric tau's constants, which the element-size tau does not have
    (AGREEING_BLOCK.replace("tau: metric", "tau: element_size"),
     "states stabilization constants {'Ct': 4.0, 'Cd': 36.0, 'epsilon': 1.0}, and Proteus solved {'Ct': None"),
    (AGREEING_BLOCK.replace("lagged: false", "lagged: true"), "states stabilization lagged True"),
    (AGREEING_BLOCK.replace("Ct: 4.0", "Ct: 8.0"), "states stabilization constants"),
    (AGREEING_BLOCK.replace("method: ASGS", "method: none").replace("        tau: metric\n", "")
     .replace("        lagged: false\n", "").replace("        constants: {Ct: 4.0, Cd: 36.0, epsilon: 1.0}\n", "")
     .replace('        terms: {momentum: "+ Σ_K ∫K τ_v R_m·(ρ (v·∇)w + μ Δw + ∇q) dx + Σ_K ∫K τ_v ρ v·((∇w) R_m) dx"}', ""),
     "states stabilization method none, and Proteus solved ASGS"),
], ids=["tau", "lagged", "constants", "method"])
def test_an_input_weak_form_that_states_another_stabilization_stops_the_run(tmp_path, block, message):
    path = _write(tmp_path, POISEUILLE % block, "case.ymf")
    run = pro("run", str(path), "--outdir", "out", cwd=tmp_path)
    assert run.returncode == 2, run.stdout[-1500:] + run.stderr[-1500:]
    assert message in run.stderr
    assert not (tmp_path / "out" / "case.archive.ymf").exists()      # nothing was solved


def test_a_prose_stabilization_method_that_disagrees_stops_the_run(tmp_path):
    # the discretization names this weak form, which says none: Proteus solves none, and the record agrees
    # (the weak form says none, so the spaces are Taylor-Hood: unstabilized equal-order P1 is singular and its Krylov
    # solve diverges, which ADRProblem now refuses as a result)
    spec = POISEUILLE.replace('stabilization_method: "SUPG/PSPG"', 'stabilization_method: "none"') % ""
    spec = spec.replace("velocity: {family: CG, order: 1}", "velocity: {family: CG, order: 2}")
    path = _write(tmp_path, spec, "case.ymf")
    run = pro("run", str(path), "--outdir", "out", cwd=tmp_path)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    assert output["transformations"]["discrete_to_weak"]["weak_form"]["stabilization"]["method"] == "none"


# --- an archive, --check, an archive from before the record ---------------------------------------------------------


def test_check_compares_the_weak_form_and_names_a_difference(tmp_path):
    path = _write(tmp_path, GALERKIN, "case.ymf")
    assert pro("run", str(path), "--outdir", "out", cwd=tmp_path).returncode == 0
    archive = tmp_path / "out" / "case.archive.ymf"
    ok = pro("run", str(archive), "--check", cwd=tmp_path)
    assert ok.returncode == 0 and "same weak form" in ok.stdout, ok.stdout[-1500:] + ok.stderr[-1500:]
    text = archive.read_text(encoding="utf-8")
    assert "∫Ω ∇u·∇w dx" in text
    archive.write_text(text.replace("∫Ω ∇u·∇w dx", "∫Ω 2 ∇u·∇w dx"), encoding="utf-8")
    bad = pro("run", str(archive), "--check", cwd=tmp_path)
    assert bad.returncode == 1
    assert "the weak form differs" in bad.stdout


def test_an_archive_from_before_the_record_loads_and_gets_it_without_a_solve(tmp_path):
    path = _write(tmp_path, GALERKIN, "case.ymf")
    assert pro("run", str(path), "--outdir", "out", cwd=tmp_path).returncode == 0
    archive = tmp_path / "out" / "case.archive.ymf"
    doc, outputs, _ = closure.load(str(archive), check_state=False)
    (key, output), = outputs.items()
    del output["transformations"]["discrete_to_weak"]
    closure.write(archive, doc, outputs, weak_forms=True)
    assert "ymf_state: discretized" in archive.read_text(encoding="utf-8")       # a writer does not claim closed
    again = pro("run", str(archive), cwd=tmp_path)                                  # no --check: nothing is solved
    assert again.returncode == 0, again.stdout[-1500:] + again.stderr[-1500:]
    assert "in the archive, weak form added" in again.stdout and "ymf_state: closed" in again.stdout
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    assert output["transformations"]["discrete_to_weak"]["weak_form"]["label"] == "proteus_galerkin"
    assert "reproduced" not in output


def test_check_adds_the_record_to_an_old_output_it_reproduces(tmp_path):
    path = _write(tmp_path, GALERKIN, "case.ymf")
    assert pro("run", str(path), "--outdir", "out", cwd=tmp_path).returncode == 0
    archive = tmp_path / "out" / "case.archive.ymf"
    doc, outputs, _ = closure.load(str(archive), check_state=False)
    del next(iter(outputs.values()))["transformations"]["discrete_to_weak"]
    closure.write(archive, doc, outputs, weak_forms=True)
    checked = pro("run", str(archive), "--check", cwd=tmp_path)
    assert checked.returncode == 0, checked.stdout[-1500:] + checked.stderr[-1500:]
    assert "reproduced, bitwise" in checked.stdout and "ymf_state: closed" in checked.stdout
    (output,) = _archive_outputs(tmp_path / "out", "case.archive.ymf").values()
    assert "discrete_to_weak" in output["transformations"]



def test_stale_ok_runs_a_stale_weak_form_and_records_the_one_solved(tmp_path):
    """A generated weak form out of date with its spec is refused; --stale-ok runs it, says so, and the archive holds
    the weak form that was solved, not the stale text."""
    bare = GALERKIN[:GALERKIN.index("  discretizations:")] + "  discretizations: []\n"
    spec = _write(tmp_path, bare, "case.ymf")
    assert pro("weak", str(spec), cwd=tmp_path).returncode == 0
    assert pro("dis", "case.weak.ymf", cwd=tmp_path).returncode == 0
    spec.write_text(bare.replace("2π²", "π²"), encoding="utf-8")
    refused = pro("run", "case.discrete.ymf", cwd=tmp_path)
    assert refused.returncode == 2 and "is stale" in refused.stderr
    run = pro("run", "case.discrete.ymf", "--stale-ok", "--outdir", "out", cwd=tmp_path)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert "note (--stale-ok)" in run.stdout and "differs from what Proteus solved in linear" in run.stdout
    outputs = _archive_outputs(tmp_path / "out", "case.discrete.archive.ymf")
    (output,) = [o for o in outputs.values()]
    solved = output["transformations"]["discrete_to_weak"]["weak_form"]
    assert "π²" in solved["linear"] and "2 π²" not in solved["linear"]
