"""A condition on part of a boundary in proteus.ADRProblem (C42 round 9).

ymf's ``adr_problem`` gives a ``dirichlet``, ``neumann`` or ``robin`` entry a ``part`` (boolean code over the point,
beside the region's ``where`` or ``flags``) when its condition has one, and a condition without one ``excluding`` the
parts other conditions on its variable claim: an entry holds where its region does and, with a part, where the part
does, or, without, where none of the excluded parts do. ``ADRProblem`` reads them in every place it reads a region.

The problem is Poisson on the unit square, -div grad u = 2 pi^2 cos(pi x) cos(pi y), whose solution
u = cos(pi x) cos(pi y) has no flux through any side, so the value cos(pi y) is imposed on the part
``x = 0 and 0.25 <= y <= 0.75`` of the side x = 0 and the natural condition holds elsewhere. The reference is the
hand-written 1.x setup of the same problem (``adr_boundary_part_run.py``: PoissonEquationCoefficients and a getDBC of
the part, no ADRProblem), measured on the Mac, 2026-12-02, P1 and P2 on 10, 20 and 40 cells:

    P1  1.5922163185477994e-02  3.975824314206134e-03  1.0067722572527852e-03   (rates 2.00, 1.98)
    P2  2.87131982526963e-04    3.52336179299392e-05    4.409592502539246e-06    (rates 3.03, 3.00)

The plain data is built by hand (as in test_weak_dirichlet_adr.py), so none of this needs ymf; the last tests read a spec
through ymf and skip on a ymf that does not carry a part in one system (before its release).
"""
import importlib.util
import json
import os
import shutil
import sys

import numpy
import pytest

from proteus import ADRProblem

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_output", os.path.join(HERE, "launch_output.py"))
launch_output = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch_output)
HELPER = os.path.join(HERE, "adr_boundary_part_run.py")

#: how far another platform's last-digit rounding moves a pinned error (7e-10 measured for P2 on 40 cells on Linux x86)
PLATFORM = 1e-6

#: the hand-written 1.x setup's L2 errors on the Mac, 10, 20, 40 cells
ONE_X = {1: [1.5922163185477994e-02, 3.975824314206134e-03, 1.0067722572527852e-03],
         2: [2.87131982526963e-04, 3.52336179299392e-05, 4.409592502539246e-06]}


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        if os.path.exists(os.path.join(bindir, name)):
            return os.path.join(bindir, name)
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(tmp_path, ranks=1, **case):
    cwd = tmp_path / ("_".join("%s%s" % kv for kv in sorted(case.items())) + "_r%d" % ranks)
    cwd.mkdir()
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    env.update({k: str(v) for k, v in case.items()})
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    out = launch_output.run(argv, cwd=cwd, env=env, timeout=900)
    (line,) = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    return [v for _, v in sorted(json.loads(line[len("RESULT "):])["l2"].items(), key=lambda kv: int(kv[0]))]


def _rate(errors):
    return [numpy.log(a / b) / numpy.log(2.0) for a, b in zip(errors, errors[1:])]


# --- the problem on part of a side is the hand-written 1.x setup -------------------------------------------------------

@pytest.mark.parametrize("order", [1, 2])
def test_the_value_on_part_of_a_side_gives_the_1x_errors_to_rounding(tmp_path, order):
    """The two paths are the same solve: run in one process on this platform, the solution (every dof) is bitwise equal
    and the errors differ only by the evaluator of the exact solution (scalar per point in 1.x, vectorized in ADRProblem),
    <= 3e-15 relative. The pinned numbers are the Mac's: another platform's libm and BLAS round the assembled system
    differently in the last digits, which the error (a difference of numbers of order 1, 4e-6 for P2 on 40 cells) shows
    as 7e-10 relative on Linux x86 (measured 2026-12-02 on ceds-model: the two paths still bitwise equal there), so a
    pin is compared to 1e-6: a different quadrature, penalty, part or space moves the error by 1e-3 or more."""
    found = _run(tmp_path, MODE="adr", ORDER=order)
    one_x = _run(tmp_path, MODE="1x", ORDER=order)
    assert numpy.allclose(found, one_x, rtol=1e-11, atol=0.0), (found, one_x)
    assert numpy.allclose(found, ONE_X[order], rtol=PLATFORM, atol=0.0), (found, ONE_X[order])


@pytest.mark.parametrize("order,expected", [(1, 2.0), (2, 3.0)])
def test_the_rates_are_those_of_the_space(tmp_path, order, expected):
    assert all(abs(r - expected) < 0.1 for r in _rate(ONE_X[order]))
    assert all(abs(r - expected) < 0.1 for r in _rate(_run(tmp_path, MODE="adr", ORDER=order)))


def test_the_part_is_what_is_imposed(tmp_path):
    """The same value on the whole boundary is another problem (0.75, not 1e-2): the part reaches the solve."""
    whole = _run(tmp_path, MODE="adr", KIND="whole", CELLS="10")
    assert whole[0] > 0.5


def test_the_natural_condition_may_be_said_or_left_unsaid(tmp_path):
    said = _run(tmp_path, MODE="adr", KIND="part+natural", CELLS="10,20")
    unsaid = _run(tmp_path, MODE="adr", KIND="part", CELLS="10,20")
    assert said == unsaid


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("order", [1, 2])
def test_two_ranks_give_the_serial_solution(tmp_path, order):
    serial = _run(tmp_path, MODE="adr", ORDER=order)
    parallel = _run(tmp_path, ranks=2, MODE="adr", ORDER=order)
    assert numpy.allclose(parallel, serial, rtol=1e-9, atol=0.0), (serial, parallel)


# --- the selector: where an entry holds ---------------------------------------------------------------------------------

PART = "(abs(x) <= tol and 0.25 - y <= tol and y - 0.75 <= tol)"


def _holds(entry, x, y, flag=1):
    return ADRProblem._selector(entry)({"tol": 1e-8, "x": x, "y": y}, flag)


def test_an_entry_with_a_part_holds_on_the_part_of_its_region():
    entry = {"where": None, "part": PART}
    assert _holds(entry, 0.0, 0.5) and _holds(entry, 0.0, 0.25) and _holds(entry, 0.0, 0.75)
    assert not _holds(entry, 0.0, 0.2) and not _holds(entry, 1.0, 0.5) and not _holds(entry, 0.5, 0.5)


def test_an_entry_excluding_a_part_holds_on_the_rest_of_its_region():
    entry = {"where": None, "excluding": [PART, "(abs(y - 1) <= tol)"]}
    assert not _holds(entry, 0.0, 0.5) and not _holds(entry, 0.3, 1.0)
    assert _holds(entry, 0.0, 0.2) and _holds(entry, 1.0, 0.5)


def test_a_part_is_within_the_region_by_position_or_by_flag():
    assert not _holds({"where": "(abs(y) <= tol)", "part": PART}, 0.0, 0.5)         # the part is off the region
    assert _holds({"where": "(abs(x) <= tol)", "part": PART}, 0.0, 0.5)
    tagged = {"flags": [2], "part": PART}
    assert _holds(tagged, 0.0, 0.5, flag=2) and not _holds(tagged, 0.0, 0.5, flag=3)
    assert not _holds({"flags": [2], "excluding": [PART]}, 0.0, 0.5, flag=2)
    assert _holds({"flags": [2], "excluding": [PART]}, 0.0, 0.1, flag=2)


def test_an_entry_without_either_holds_on_all_of_its_region():
    """The additive guarantee: an entry without the keys selects exactly as before."""
    assert _holds({"where": None}, 0.3, 0.9) and _holds({"flags": [1]}, 0.3, 0.9, flag=1)
    assert not _holds({"where": "(abs(x) <= tol)"}, 0.3, 0.9)


def test_the_test_text_of_the_emitted_files_says_the_same():
    for entry in ({"where": None, "part": PART}, {"where": "(abs(x) <= tol)", "excluding": [PART]},
                  {"flags": [2], "part": PART}):
        text = ADRProblem._test_text(entry)
        for x, y, flag in ((0.0, 0.5, 2), (0.0, 0.1, 2), (1.0, 0.5, 1), (0.0, 0.75, 2)):
            assert bool(eval(text, {"abs": abs}, {"x": x, "y": y, "tol": 1e-8, "flag": flag})) == _holds(
                entry, x, y, flag)


def test_a_robin_condition_may_have_a_part():
    """Robin entries are selected like the others; alpha u + beta q.n = g with u = cos(pi x) cos(pi y), on the side
    x = 1 (outward flux 0, u = cos(pi y) * -1): g = alpha u there."""
    problem = {"where": None, "part": "(abs(x - 1) <= tol)"}
    get = ADRProblem._robin([dict(problem, alpha="1.0", beta="1.0", g="0.0")], 2, 1e-8)
    assert get(numpy.array([1.0, 0.5, 0.0]), 1) is not None
    assert get(numpy.array([0.0, 0.5, 0.0]), 1) is None


# --- the emitted files --------------------------------------------------------------------------

def test_the_emitted_files_select_where_the_problem_does(tmp_path, monkeypatch):
    """parun's p file holds the same part: its getDBC and getDFBC claim the same points as the in-memory problem's."""
    import importlib
    monkeypatch.syspath_prepend(HERE)
    problem = importlib.import_module("adr_boundary_part_run").problem()
    spaces = {"u": ("CG", 1)}
    ADRProblem.emit_pn(problem, spaces, 10, name="emitted_part", directory=str(tmp_path))
    text = (tmp_path / "emitted_part_p.py").read_text()
    assert PART in text and "and not (%s)" % PART in text
    monkeypatch.syspath_prepend(str(tmp_path))
    emitted = importlib.import_module("emitted_part_p")
    try:
        here = ADRProblem.physics(problem, "part")
        for x, y in ((0.0, 0.5), (0.0, 0.25), (0.0, 0.1), (0.0, 0.9), (1.0, 0.5), (0.5, 0.0), (0.0, 1.0)):
            point = numpy.array([x, y, 0.0])
            for found, wanted in ((emitted.dirichletConditions[0], here.dirichletConditions[0]),
                                  (emitted.diffusiveFluxBoundaryConditions[0][0],
                                   here.diffusiveFluxBoundaryConditions[0][0])):
                assert (found(point, 1) is None) == (wanted(point, 1) is None), (x, y)
        # and the part is where the value is claimed, the rest is the natural condition's
        assert emitted.dirichletConditions[0](numpy.array([0.0, 0.5, 0.0]), 1) is not None
        assert emitted.dirichletConditions[0](numpy.array([0.0, 0.1, 0.0]), 1) is None
        assert emitted.diffusiveFluxBoundaryConditions[0][0](numpy.array([0.0, 0.5, 0.0]), 1) is None
        assert emitted.diffusiveFluxBoundaryConditions[0][0](numpy.array([0.0, 0.1, 0.0]), 1) is not None
    finally:
        for module in ("emitted_part_p", "adr_boundary_part_run"):
            sys.modules.pop(module, None)


# --- through ymf ---------------------------------------------------------------------------------------------------------

SPEC = """\
ymf_state: discretized
model:
  name: "Poisson equation on the unit square, a value on part of one side"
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
      - {region: boundary, part: "x = 0 and 0.25 ≤ y ≤ 0.75", variable: u, type: dirichlet, formula: "cos(πy)"}
      - {region: boundary, variable: u, type: neumann, value: 0.0}
    initial_conditions:
      - {field: u, type: constant, value: 0.0}
    coefficients:
      a: 1.0
      r: {formula: "−2π² cos(πx) cos(πy)"}
solution_paths:
  analytical:
    - name: cosines
      provenance: human_specified
      method: closed_form
      solution:
        formula: "u = cos(πx) cos(πy)"
  discretizations:
    - name: P1
      provenance: human_specified
      finite_element: {fields: {family: CG, order: 1}}
      mesh: {cells: [10, 20, 40]}
      solver: {type: nonlinear, nonlinear_solver: newton, linear_solver: superlu, tolerance: 1.0e-12}
"""


def test_the_spec_solves_to_the_1x_errors(tmp_path):
    """The spec through ymf and ``pro run`` gives the hand-written 1.x setup's errors."""
    pytest.importorskip("sympy")
    pytest.importorskip("strictyaml")
    from ymf import closure
    from proteus.cli import main as pro
    spec = tmp_path / "part.ymf"
    spec.write_text(SPEC, encoding="utf-8")
    try:
        problem = __import__("ymf.symbolic", fromlist=["adr_problem"]).adr_problem(closure.load(str(spec))[0])
    except Exception as e:
        pytest.skip("this ymf does not carry a part of a boundary in one system: %s" % e)
    assert problem["dirichlet"][0]["part"] and problem["neumann"][0]["excluding"]
    pro(["run", str(spec), "--outdir", str(tmp_path)])
    doc, outputs, _ = closure.load(str(tmp_path / "part.archive.ymf"), check_state=False)
    found = [outputs[k]["verification"]["l2_errors"]["u"] for k, _, _ in closure.planned_outputs(doc)]
    assert numpy.allclose(found, ONE_X[1], rtol=PLATFORM, atol=0.0), (found, ONE_X[1])
    one_x = _run(tmp_path, MODE="1x", ORDER=1)            # the same platform's 1.x solve
    assert numpy.allclose(found, one_x, rtol=1e-11, atol=0.0), (found, one_x)
