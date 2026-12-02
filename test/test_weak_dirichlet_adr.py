"""A weakly imposed Dirichlet condition and a stated quadrature degree in proteus.ADRProblem.

A ``dirichlet`` entry that says ``imposed: weak`` (with ``form`` and ``penalty`` when the spec states them) is imposed
through the exterior interior-penalty numerical flux of NumericalFlux: ``Diffusion_SIPG_exterior`` for the symmetric
form, the one the 1.x Introduction notebook uses. A stated quadrature degree is the degree of the element and facet
rules. The plain data is built by hand, as in test_adr_problem.py, so none of this needs ymf; the last tests read the
spec through ymf and skip on a ymf that does not carry a weak condition (before the release with it).

The pinned errors are the L2 errors of the notebook's linear Poisson example (a = 1, f = -16 pi sin(4 pi x) sin(4 pi y),
u = 0 on the boundary, P1, quadrature 3, nn = 41 and one refinement), measured with the 1.x objects themselves
(NumericalSolution.NS_base, PoissonEquationCoefficients, Diffusion_SIPG_exterior, Norms.L2errorSFEMvsAF) on the Mac,
2026-11-30.
"""
import numpy
import pytest

from proteus import ADRProblem, NumericalFlux

#: L2 errors of the 1.x solve of the notebook's example on 41 x 41 and 81 x 81 nodes
NOTEBOOK_1X = (2.22315236225385489e-03, 5.67778131016844737e-04)

#: the strong-Dirichlet solve of the same problem on 20 and 40 cells, measured on the Mac on strong-form f83c2c27 and on
#: this branch: bitwise the same there. Another platform's libm and BLAS round differently in the last digits (the Linux
#: legs differ), so a pin from another build is compared to a relative 1e-12, not bitwise.
STRONG_20_40 = [0.008913054693133476, 0.0023378428066718198]

SPACES = {"u": ("CG", 1)}


def poisson(imposed=None, **kind):
    """-div(grad u) = f on the unit square, u = 0 on the whole boundary, u = -sin(4 pi x) sin(4 pi y) / (2 pi)."""
    dirichlet = {"component": "u", "region": "boundary", "where": None, "value": "0.0"}
    if imposed:
        dirichlet.update(imposed=imposed, **kind)
    return {
        "adr": {
            "dim": 2, "components": ["u"],
            "equations": [{
                "component": "u",
                "diffusion": {"u": {"rowptr": [0, 1, 2], "colind": [0, 1], "a": ["1.0", "1.0"],
                                    "da": {}, "depends_on": {}}},
                "reaction": {"r": "16.0*numpy.pi*numpy.sin(4.0*numpy.pi*x)*numpy.sin(4.0*numpy.pi*y)",
                             "dr": {}, "depends_on": {}},
            }],
        },
        "domain": {"lower": [0.0, 0.0], "upper": [1.0, 1.0]},
        "dirichlet": [dirichlet],
        "exact": {"u": "-numpy.sin(4.0*numpy.pi*x)*numpy.sin(4.0*numpy.pi*y)/(2.0*numpy.pi)"},
    }


@pytest.fixture(autouse=True)
def in_a_scratch_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def errors(problem, cells=(40, 80), spaces=SPACES, **kw):
    return [ADRProblem.run(problem, spaces, c, **kw)[2]["u"] for c in cells]


# --- the 1.x notebook's solve, as a problem ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", [{"form": "symmetric"}, {}, {"form": "symmetric", "penalty": 2.0}])
def test_the_weak_symmetric_problem_gives_the_1x_errors_to_rounding(kind):
    """Diffusion_SIPG_exterior with its own penalty (2.0), quadrature 3: the 1.x notebook's solve."""
    assert numpy.allclose(errors(poisson("weak", **kind), quadrature=3), NOTEBOOK_1X, rtol=1e-12, atol=0.0)


def test_the_symmetric_flux_is_the_class_1x_uses():
    problem = poisson("weak", form="symmetric")
    n = ADRProblem.numerics(problem, SPACES, 4, quadrature_order=3)
    assert n.numericalFluxType is NumericalFlux.Diffusion_SIPG_exterior
    assert ADRProblem.describe(problem, n)["numerical_flux"] == "Diffusion_SIPG_exterior"


def test_the_nonsymmetric_flux_is_the_class_of_numerical_flux():
    """Diffusion_NIPG_exterior: the IIPG exterior flux with the boundary adjoint of sign -1 (ADRProblem used to build it here)."""
    problem = poisson("weak", form="nonsymmetric")
    n = ADRProblem.numerics(problem, SPACES, 4, quadrature_order=3)
    assert n.numericalFluxType is NumericalFlux.Diffusion_NIPG_exterior
    assert issubclass(NumericalFlux.Diffusion_NIPG_exterior, NumericalFlux.Diffusion_IIPG_exterior)
    _, model, _ = ADRProblem.run(problem, SPACES, 8, quadrature=3)
    assert ADRProblem.describe(problem, n, model)["weak_dirichlet"] == {"form": "nonsymmetric", "penalty": 2.0,
                                                                        "boundary_adjoint_sign": -1.0}
    assert model.numericalFlux.includeBoundaryAdjoint


def test_the_degree_the_spec_states_is_the_degree_used():
    problem = poisson("weak", form="symmetric")
    n = ADRProblem.numerics(problem, SPACES, 4, quadrature_order=3)
    assert ADRProblem.describe(problem, n)["quadrature"] == {"element": 3, "boundary": 3}
    n = ADRProblem.numerics(problem, SPACES, 4)
    assert ADRProblem.describe(problem, n)["quadrature"] == {"element": 4, "boundary": 4}   # 2k + 2, as before


def test_the_quadrature_of_the_solve_is_the_quadrature_of_the_error():
    coarse = errors(poisson("weak", form="symmetric"), cells=(40,))[0]       # degree 4
    assert abs(coarse - NOTEBOOK_1X[0]) / NOTEBOOK_1X[0] > 1e-3               # the notebook's ~3%: a different rule


def test_the_record_says_the_penalty_the_flux_used():
    _, model, _ = ADRProblem.run(poisson("weak", form="symmetric"), SPACES, 8, quadrature=3)
    n = ADRProblem.numerics(poisson("weak", form="symmetric"), SPACES, 8, quadrature_order=3)
    record = ADRProblem.describe(poisson("weak", form="symmetric"), n, model)["weak_dirichlet"]
    assert record == {"form": "symmetric", "penalty": 2.0, "boundary_adjoint_sign": 1.0}


# --- the strong condition is untouched --------------------------------------------------------------------------------

@pytest.mark.parametrize("stated", [None, "strong"])
def test_a_strong_condition_is_imposed_as_before(stated):
    problem = poisson(stated)
    n = ADRProblem.numerics(problem, SPACES, 8)
    assert n.weakDirichlet is None and n.numericalFluxType is None
    description = ADRProblem.describe(problem, n)
    assert "weak_dirichlet" not in description and "numerical_flux" not in description


def test_a_strong_condition_gives_the_pinned_errors():
    """Measured on the branch this one is stacked on (strong-form, f83c2c27): the strong solve does not move.

    The pin is from the Mac, so it is compared to a relative 1e-12 (platform libm/BLAS rounding); the bitwise check
    is against the same build, in the next test."""
    assert numpy.allclose(errors(poisson(), cells=(20, 40)), STRONG_20_40, rtol=1e-12, atol=0.0)


def test_saying_strong_is_the_same_solve_bitwise():
    """`imposed: strong` is the default: same code path, same build, so the errors are equal bit for bit."""
    assert errors(poisson("strong"), cells=(20, 40)) == errors(poisson(), cells=(20, 40))


# --- the other forms and penalties ------------------------------------------------------------------------------------

@pytest.mark.parametrize("form, penalty", [("symmetric", 10.0), ("nonsymmetric", 10.0), ("incomplete", 10.0)])
def test_each_form_converges_at_second_order(form, penalty):
    e = errors(poisson("weak", form=form, penalty=penalty), cells=(32, 64), quadrature=3)
    assert numpy.log2(e[0] / e[1]) > 1.9


def test_a_stated_penalty_and_the_flux_penalty_agree_when_equal():
    stated = errors(poisson("weak", form="symmetric", penalty=2.0), cells=(8,), quadrature=3)
    own = errors(poisson("weak", form="symmetric"), cells=(8,), quadrature=3)
    assert stated == own


def test_a_different_penalty_is_a_different_answer():
    assert errors(poisson("weak", penalty=20.0), cells=(8,))[0] != errors(poisson("weak"), cells=(8,))[0]


@pytest.mark.parametrize("form, advective, base, adjoint", [
    ("symmetric", False, "Diffusion_SIPG_exterior", None),
    ("incomplete", False, "Diffusion_IIPG_exterior", None),
    ("nonsymmetric", False, "Diffusion_NIPG_exterior", None),
    ("symmetric", True, "Advection_DiagonalUpwind_Diffusion_SIPG_exterior", None),
    ("nonsymmetric", True, "Advection_DiagonalUpwind_Diffusion_NIPG_exterior", None),
    ("incomplete", True, "Advection_DiagonalUpwind_Diffusion_IIPG_exterior", None),
])
def test_the_flux_of_each_form(form, advective, base, adjoint):
    problem = poisson("weak", form=form, penalty=5.0)
    if advective:
        problem["adr"]["equations"][0]["advection"] = {"f": ["1.0", "0.0"], "df": {}, "depends_on": {}}
    flux = ADRProblem.weak_flux(problem, ADRProblem.weak_dirichlet(problem))
    assert issubclass(flux, getattr(NumericalFlux, base)) and flux.recipe == (base, adjoint, 5.0)


# --- what is refused, by name -----------------------------------------------------------------------------------------

def test_weak_and_strong_conditions_in_one_system_are_refused():
    problem = poisson("weak", form="symmetric")
    problem["dirichlet"][0].update(region="left", where="x <= tol")
    problem["dirichlet"].append({"component": "u", "region": "right", "where": "x >= 1.0 - tol", "value": "1.0"})
    with pytest.raises(ValueError, match=r"weakly \(on left\) and strongly \(on right\)|weakly .*left.* strongly .*right"):
        ADRProblem.numerics(problem, SPACES, 4)


def test_two_penalties_in_one_system_are_refused():
    problem = poisson("weak", penalty=5.0)
    problem["dirichlet"][0].update(region="left", where="x <= tol")
    problem["dirichlet"].append(dict(problem["dirichlet"][0], region="right", where="x >= 1.0 - tol", penalty=7.0))
    with pytest.raises(ValueError, match="different forms or penalties"):
        ADRProblem.weak_dirichlet(problem)


def test_a_weak_condition_with_a_dg_space_is_refused():
    with pytest.raises(ValueError, match="with a DG space"):
        ADRProblem.numerics(poisson("weak"), {"u": ("DG", 1)}, 4)


def test_a_weak_condition_with_robin_or_periodic_is_refused():
    for key in ("robin", "periodic"):
        problem = poisson("weak")
        problem[key] = [{"component": "u"}]
        with pytest.raises(ValueError, match="Robin or periodic"):
            ADRProblem.weak_dirichlet(problem)


# --- the emitted files say the same -----------------------------------------------------------------------------------

def test_emitted_files_carry_the_weak_flux(tmp_path):
    for form, penalty in (("symmetric", None), ("symmetric", 10.0), ("nonsymmetric", 10.0)):
        name = "weak_%s_%s" % (form, penalty)
        kind = {"form": form} if penalty is None else {"form": form, "penalty": penalty}
        ADRProblem.emit_pn(poisson("weak", **kind), SPACES, 4, name=name, directory=str(tmp_path), quadrature=3)
        text = (tmp_path / (name + "_n.py")).read_text()
        assert "Quadrature.SimplexGaussQuadrature(nd, 3)" in text
        if penalty is None:
            assert "numericalFluxType = NumericalFlux.Diffusion_SIPG_exterior" in text
        else:
            assert "class numericalFluxType(NumericalFlux.%s):" % (
                "Diffusion_SIPG_exterior" if form == "symmetric" else "Diffusion_NIPG_exterior") in text
            assert "self.penalty_constant = 10.0" in text
            assert "boundaryAdjoint_sigma" not in text    # the sign is the class's (Diffusion_NIPG_exterior), not the file's


def test_the_emitted_numerics_build_the_same_flux(tmp_path, monkeypatch):
    import importlib
    import sys
    ADRProblem.emit_pn(poisson("weak", form="nonsymmetric", penalty=10.0), SPACES, 4, name="emitted",
                       directory=str(tmp_path), quadrature=3)
    monkeypatch.syspath_prepend(str(tmp_path))
    n = importlib.import_module("emitted_n")
    try:
        flux = n.numericalFluxType
        assert issubclass(flux, NumericalFlux.Diffusion_NIPG_exterior)
        assert n.elementQuadrature.order == 3 and n.elementBoundaryQuadrature.order == 3
    finally:
        for module in ("emitted_n", "emitted_p"):
            sys.modules.pop(module, None)


# --- through ymf ------------------------------------------------------------------------------------------------------

SPEC = """\
ymf_state: discretized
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
      mesh: {cells: [40, 80]}
      quadrature: {degree: 3}
      solver: {type: nonlinear, nonlinear_solver: newton, linear_solver: superlu, tolerance: 1.0e-12}
"""


def test_the_spec_solves_to_the_1x_errors(tmp_path):
    """The Introduction notebook's linear Poisson example as a spec: ``pro run`` gives the 1.x notebook's errors."""
    pytest.importorskip("sympy")
    pytest.importorskip("strictyaml")
    from ymf import closure
    from proteus.cli import main as pro
    spec = tmp_path / "poisson.ymf"
    spec.write_text(SPEC, encoding="utf-8")
    try:
        problem = __import__("ymf.symbolic", fromlist=["adr_problem"]).adr_problem(closure.load(str(spec))[0])
    except Exception as e:
        pytest.skip("this ymf does not carry a weak Dirichlet condition: %s" % e)
    assert problem["dirichlet"][0]["imposed"] == "weak"
    pro(["run", str(spec), "--outdir", str(tmp_path)])
    doc, outputs, _ = closure.load(str(tmp_path / "poisson.archive.ymf"), check_state=False)
    found = [outputs[k]["verification"]["l2_errors"]["u"] for k, _, _ in closure.planned_outputs(doc)]
    assert numpy.allclose(found, NOTEBOOK_1X, rtol=1e-12, atol=0.0)
    record = outputs[next(iter(outputs))]["transformations"]["adr_to_discrete"]
    assert record["quadrature"] == {"element": 3, "boundary": 3}
    assert record["numerical_flux"] == "Diffusion_SIPG_exterior"
    assert record["weak_dirichlet"] == {"form": "symmetric", "penalty": 2.0, "boundary_adjoint_sign": 1.0}


def test_pro_weak_says_a_weak_value_is_carried_by_boundary_terms(tmp_path):
    """The weak form `pro weak` writes: test space H1 (not H1_0) and the boundary terms, for a weak condition; the strong
    spec's is unchanged."""
    pytest.importorskip("sympy")
    pytest.importorskip("strictyaml")
    import yaml
    from ymf import closure
    from proteus.cli import main as pro
    weak = tmp_path / "weak.ymf"
    weak.write_text(SPEC, encoding="utf-8")
    strong = tmp_path / "strong.ymf"
    strong.write_text(SPEC.replace(", imposed: weak, form: symmetric", "").replace(
        "      quadrature: {degree: 3}\n", ""), encoding="utf-8")
    try:
        __import__("ymf.symbolic", fromlist=["adr_problem"]).adr_problem(closure.load(str(weak))[0])
    except Exception as e:
        pytest.skip("this ymf does not carry a weak Dirichlet condition: %s" % e)
    forms = {}
    for path in (weak, strong):
        pro(["weak", str(path)])
        text = (tmp_path / (path.stem + ".weak.ymf")).read_text(encoding="utf-8")
        forms[path.stem] = yaml.safe_load(text)["model"]["weak_forms"][0]
    assert forms["weak"]["solution_spaces"]["test"] == "H1(Ω)"
    assert "imposed weakly (Nitsche, symmetric form)" in forms["weak"]["boundary_conditions"]
    assert forms["strong"]["solution_spaces"]["test"] == "H1_0(Ω)"
    assert forms["strong"]["boundary_conditions"].startswith("Dirichlet values are imposed strongly")


# --- pro weak, from plain data (no ymf needed) ------------------------------------------------------------------------

def _entry(**kind):
    return dict(poisson("weak", **kind), unknowns={"u": ["u"]})


@pytest.mark.parametrize("kind, words", [
    ({"form": "symmetric", "penalty": 10.0}, ["symmetric form", "sign +1", "(10.0)/h"]),
    ({"form": "nonsymmetric", "penalty": 5.0}, ["nonsymmetric form", "sign -1", "(5.0)/h"]),
    ({"form": "incomplete"}, ["incomplete form", "sign 0", "penalty/h (the constant is the numerical flux's own)"]),
    ({}, ["symmetric form", "sign +1", "the numerical flux's own"]),
])
def test_the_weak_form_text_of_a_weak_condition_names_its_boundary_terms(kind, words):
    from proteus.cli import weak
    text = weak._dirichlet_text(_entry(**kind))
    assert text.startswith("Dirichlet values are imposed weakly (Nitsche")
    for word in words:
        assert word in text


def test_the_weak_form_text_of_a_strong_condition_is_unchanged():
    from proteus.cli import weak
    assert weak._dirichlet_text(dict(poisson(), unknowns={"u": ["u"]})) == (
        "Dirichlet values are imposed strongly, so the test functions vanish where they are given.")


def test_a_weak_condition_leaves_the_test_space_unconstrained():
    from proteus.cli import weak
    strong, weak_problem = dict(poisson(), unknowns={"u": ["u"]}), _entry(form="symmetric")
    assert weak._spaces(strong, None, False) == ("H1(Ω)", "H1_0(Ω)")
    assert weak._spaces(weak_problem, None, False) == ("H1(Ω)", "H1(Ω)")
