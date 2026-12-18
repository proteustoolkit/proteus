"""C51 close-out (b): the element metric of the ADR path's taus, ``reference`` (default) or ``equilateral``.

The metric ``G = J^-T J^-1`` of every metric tau of Proteus has been that of the map from the right reference simplex, which is
not equilateral: renumbering an element's vertices changes ``G`` and tau (C53 round 2 finding 1, dolfinx = proteus but
Firedrake not). ``equilateral`` takes ``J_eq^-1 = R J^-1``. Here: the vertex-permutation spread of tau (round-off with
``equilateral``, order one with ``reference``), through ``SubgridError.metric_asgs_taus`` and through the C kernel of the scalar SUPG,
``G h^2 = I`` on an equilateral element, the default untouched, and the options reaching the classes, the record and the files.
"""
import itertools

import numpy
import pytest

from proteus import ADRProblem, SubgridError

#: the unit-edge equilateral simplex (the vertices of SubgridError.EQUILATERAL_R)
EQUILATERAL_VERTICES = {2: [(0, 0), (1, 0), (0.5, 3**0.5 / 2)],
                        3: [(0, 0, 0), (1, 0, 0), (0.5, 3**0.5 / 2, 0), (0.5, 3**0.5 / 6, 6**0.5 / 3)]}


def orderings(vertices):
    """The inverse Jacobian of the map from the right simplex onto the same physical element, for every vertex numbering."""
    for perm in itertools.permutations(range(len(vertices))):
        x = numpy.array([vertices[i] for i in perm], dtype=float)
        yield numpy.linalg.inv((x[1:] - x[0]).T)


def element(dim):
    rng = numpy.random.default_rng(3)
    return rng.uniform(0.0, 1.0, (dim + 1, dim)) * [1.0, 0.2, 2.0][:dim]       # a skewed random simplex


def spread(values):
    values = numpy.array(values)
    return numpy.max(numpy.abs(values - values[0])) / numpy.max(numpy.abs(values))


@pytest.mark.parametrize("dim", [2, 3])
def test_the_taus_of_an_element_do_not_depend_on_its_vertex_numbering_with_the_equilateral_metric(dim):
    rng = numpy.random.default_rng(1)
    v, rho, dmt, nu = rng.uniform(-1, 1, dim), 1.3, 40.0, 0.2
    results = {}
    for metric in SubgridError.METRICS:
        out = [numpy.array(SubgridError.metric_asgs_taus(v, numpy.array(rho), numpy.array(dmt), j, numpy.array(nu),
                                                         metric=metric)) for j in orderings(element(dim))]
        results[metric] = spread(out)
    print("metric_asgs_taus vertex-permutation spread (%dD, %d orderings): %s" % (dim, len(out), results))
    assert results["equilateral"] < 1e-13
    assert results["reference"] > 1e-2


@pytest.mark.parametrize("dim", [2, 3])
def test_the_scalar_supg_kernel_does_not_depend_on_the_vertex_numbering_with_the_equilateral_metric(dim):
    """``calculateSubgridError_ADR_generic_tau_sd`` (the scalar SUPG's tau), handed what the class hands it."""
    csubgridError = pytest.importorskip("proteus.csubgridError")
    rng = numpy.random.default_rng(5)
    df, grad_phi = rng.uniform(-1, 1, (1, 1, dim)), rng.uniform(-1, 1, (1, 1, dim))
    a, da = rng.uniform(0.05, 0.3, (1, 1, dim)), rng.uniform(-0.2, 0.2, (1, 1, dim))
    dphi, dr, dmt = (rng.uniform(0.5, 2.0, (1, 1)) for _ in range(3))
    rowptr = numpy.arange(dim + 1, dtype=ADRProblem.CSR_INDEX_DTYPE)
    colind = numpy.arange(dim, dtype=ADRProblem.CSR_INDEX_DTYPE)
    results = {}
    for metric in SubgridError.METRICS:
        taus = []
        for j in orderings(element(dim)):
            tau, pe, cfl = (numpy.zeros((1, 1)) for _ in range(3))
            inverse_j = SubgridError.metric_inverse_j(j.reshape(1, 1, dim, dim).copy(), metric)
            csubgridError.calculateSubgridError_ADR_generic_tau_sd(
                rowptr, colind, inverse_j.reshape(1, 1, dim * dim), dmt, df, a, da, grad_phi, dphi, dr, pe, cfl, tau)
            taus.append([tau[0, 0], pe[0, 0], cfl[0, 0]])
        results[metric] = spread(taus)
    print("scalar SUPG kernel vertex-permutation spread (%dD): %s" % (dim, results))
    assert results["equilateral"] < 1e-13
    assert results["reference"] > 1e-2


@pytest.mark.parametrize("dim", [2, 3])
def test_g_h_squared_is_the_identity_on_an_equilateral_element(dim):
    h = 0.37
    x = h * numpy.array(EQUILATERAL_VERTICES[dim], dtype=float)
    j = numpy.linalg.inv((x[1:] - x[0]).T)
    inverse_j = SubgridError.metric_inverse_j(j, "equilateral")
    assert numpy.allclose(h * h * inverse_j.T @ inverse_j, numpy.eye(dim), atol=1e-14)
    assert not numpy.allclose(h * h * j.T @ j, numpy.eye(dim), atol=1e-3)         # the right simplex's is not isotropic


def test_the_reference_metric_is_the_array_it_was_given_and_one_dimension_has_one_metric():
    j = numpy.random.default_rng(0).uniform(1, 2, (4, 3, 2, 2))
    assert SubgridError.metric_inverse_j(j) is j and SubgridError.metric_inverse_j(j, "reference") is j
    j1 = numpy.random.default_rng(0).uniform(1, 2, (4, 3, 1, 1))
    assert (SubgridError.metric_inverse_j(j1, "equilateral") == j1).all()
    with pytest.raises(ValueError, match="metric 'cubic'"):
        SubgridError.metric_inverse_j(j, "cubic")


def test_the_default_taus_are_bitwise_what_they_were():
    rng = numpy.random.default_rng(2)
    j = rng.uniform(-1, 1, (5, 4, 2, 2)) + 3 * numpy.eye(2)
    v, rho, dmt, nu = rng.uniform(-1, 1, (5, 4, 2)), rng.uniform(1, 2, (5, 4)), rng.uniform(0, 9, (5, 4)), rng.uniform(.1, 1, (5, 4))
    new = SubgridError.metric_asgs_taus(v, rho, dmt, j, nu)
    G = numpy.einsum("...ki,...kj->...ij", j, j)                       # the function as it was
    a = rho[..., None] * v
    tau_v = 1.0 / numpy.sqrt(4.0 * dmt * dmt + numpy.einsum("...i,...ij,...j->...", a, G, a) + 1.0e-12
                             + 36.0 * nu * nu * numpy.einsum("...ij,...ij->...", G, G))
    assert (new[0] == tau_v).all()
    assert (new[1] == 1.0 / (1.0 * numpy.einsum("...ii->...", G) * tau_v)).all()


def test_the_classes_and_numerics_take_the_metric():
    import inspect
    for cls in (SubgridError.NavierStokesASGS_velocity_pressure, SubgridError.AdvectionDiffusionReaction_ASGS):
        assert inspect.signature(cls.__init__).parameters["metric"].default == "reference"
    for function in (ADRProblem.numerics, ADRProblem.setup, ADRProblem.run, ADRProblem.emit_pn, ADRProblem.stabilization_record):
        assert inspect.signature(function).parameters["metric"].default == "reference"
    with pytest.raises(ValueError, match="metric 'cubic'"):
        ADRProblem.stabilization_record("supg", "cubic")


@pytest.mark.parametrize("method", ["supg", "supg/pspg"])
def test_the_record_states_the_metric_only_when_it_is_not_the_default(method):
    default = ADRProblem.stabilization_record(method)
    assert "metric" not in default and ADRProblem.stabilization_record(method, "reference") == default
    eq = ADRProblem.stabilization_record(method, "equilateral")
    assert eq["metric"] == "equilateral" and eq["tau_formulas"] == default["tau_formulas"]
    assert eq["constants"] == default["constants"] and eq["terms"] == default["terms"]
    assert "equilateral" in eq["symbols"]["vGv"] and "equilateral" not in default["symbols"]["vGv"]
    assert {k: v for k, v in eq.items() if k not in ("metric", "symbols")} == {k: v for k, v in default.items() if k != "symbols"}
    assert ADRProblem.stabilization_record("none", "equilateral") == ADRProblem.stabilization_record("none")


def test_the_pro_weak_entry_carries_the_metric():
    from proteus.cli import weak
    import inspect
    assert inspect.signature(weak.derive).parameters["metric"].default == "reference"
    assert "metric" in weak._STATED


def test_the_files_emit_pn_writes_name_the_metric_only_when_it_is_not_the_default():
    assert ADRProblem._metric_argument("reference") == ""
    assert ADRProblem._metric_argument("equilateral") == ", metric='equilateral'"


def test_a_run_with_the_equilateral_metric_has_the_taus_of_the_equilateral_metric(tmp_path):
    """Equal-order SUPG/PSPG on a 4-cell channel (the skewed 1 x 0.25 elements of test_weak_stabilization_terms), serial:
    the class ``numerics()`` installs holds the metric, its tau at every quadrature point is the formula with
    ``G = (R J^-1)^T (R J^-1)``, and it is not the reference one."""
    import os
    import tempfile
    ymf = pytest.importorskip("ymf.symbolic")
    from ymf.closure import load
    import test_weak_closure
    from proteus import DispatchWeak
    os.chdir(tmp_path)
    path = os.path.join(tempfile.mkdtemp(), "channel.ymf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(test_weak_closure.POISEUILLE % "")
    doc, _, _ = load(path)
    problem = ymf.adr_problem(doc)
    spaces = {"v_0": ("CG", 1), "v_1": ("CG", 1), "p": ("CG", 1)}
    models = {m: ADRProblem.run(problem, spaces, 4, stabilization="supg/pspg", metric=m)[1] for m in SubgridError.METRICS}
    record = ADRProblem.stabilization_record("supg/pspg", "equilateral")
    model = models["equilateral"]
    sge, q = model.stabilization, model.q
    assert sge.metric == "equilateral" and models["reference"].stabilization.metric == "reference"
    j = SubgridError.metric_inverse_j(q["inverse(J)"], "equilateral")
    G = numpy.einsum("...ki,...kj->...ij", j, j)
    a = q[("dm", 1, 1)][..., None] * q[("f", 0)]
    for e in range(G.shape[0]):
        for k in range(G.shape[1]):
            g = G[e, k]
            values = dict(record["constants"], vGv=a[e, k] @ g @ a[e, k], GdG=numpy.sum(g * g), trG=numpy.trace(g),
                          mu=q[("a", 1, 1)][e, k].min(), A0=q[("dmt", 1, 1)][e, k])
            tau_v = DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values)
            assert sge.tau[0][e, k] == pytest.approx(tau_v, rel=1e-12)
    assert not numpy.allclose(sge.tau[0], models["reference"].stabilization.tau[0], rtol=1e-3)


# --- the element-size tau of NavierStokesASGS_velocity_pressure (oldTau=True), recorded and probed (C51 close-out (c)) ---------

def test_the_element_size_record_states_the_kernels_taus():
    record = ADRProblem.stabilization_record("supg/pspg", tau="element_size")
    assert record["tau"] == "element_size" and record["constants"] == {"hFactor": 1.0}
    assert record["tau_formulas"] == {"tau_v": "1/(4 mu/h**2 + 2 nrm_a/h + abs(A0))",
                                      "tau_p": "4 mu + 2 nrm_a h + abs(A0) h**2"}
    assert record["terms"] == ADRProblem.stabilization_record("supg/pspg")["terms"]
    assert not {"vGv", "GdG", "trG", "epsilon"} & set(record["symbols"])
    assert ADRProblem.stabilization_record("supg/pspg", tau="metric") == ADRProblem.stabilization_record("supg/pspg")
    with pytest.raises(ValueError, match="no element metric"):
        ADRProblem.stabilization_record("supg/pspg", "equilateral", "element_size")
    with pytest.raises(ValueError, match="SUPG/PSPG only"):
        ADRProblem.stabilization_record("supg", tau="element_size")
    with pytest.raises(ValueError, match="tau 'cubic'"):
        ADRProblem.stabilization_record("supg/pspg", tau="cubic")


def test_the_element_size_taus_of_a_run_are_the_recorded_formulas(tmp_path):
    """``numerics(tau="element_size")`` installs ``oldTau=True``; its tau_v and tau_p at every quadrature point of the 4-cell
    channel's last iterate (32 x 6 points; skewed 1 x 0.25 elements, a time term, ρ = 1) are the recorded formulas', and are
    not the metric tau's."""
    import os
    import tempfile
    ymf = pytest.importorskip("ymf.symbolic")
    from ymf.closure import load
    import test_weak_closure
    from proteus import DispatchWeak
    os.chdir(tmp_path)
    path = os.path.join(tempfile.mkdtemp(), "channel.ymf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(test_weak_closure.POISEUILLE % "")
    doc, _, _ = load(path)
    problem = ymf.adr_problem(doc)
    spaces = {"v_0": ("CG", 1), "v_1": ("CG", 1), "p": ("CG", 1)}
    model = ADRProblem.run(problem, spaces, 4, stabilization="supg/pspg", tau="element_size")[1]
    metric_model = ADRProblem.run(problem, spaces, 4, stabilization="supg/pspg")[1]
    sge, q = model.stabilization, model.q
    assert sge.oldTau and not metric_model.stabilization.oldTau
    record = ADRProblem.stabilization_record("supg/pspg", tau="element_size")
    checked = 0
    for e in range(q["dV"].shape[0]):
        h = record["constants"]["hFactor"] * model.mesh.elementDiametersArray[e]
        for k in range(q["dV"].shape[1]):
            a = q[("dm", 1, 1)][e, k] * q[("f", 0)][e, k]
            values = dict(record["constants"], mu=q[("a", 1, 1)][e, k][1], h=h, A0=abs(q[("dmt", 1, 1)][e, k]),
                          nrm_a=float(numpy.linalg.norm(a)))
            assert sge.tau[0][e, k] == pytest.approx(DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values), rel=1e-12)
            assert sge.tau[1][e, k] == pytest.approx(DispatchWeak.evaluate(record["tau_formulas"]["tau_p"], **values), rel=1e-12)
            checked += 1
    assert checked == 32 * 6
    assert not numpy.allclose(sge.tau[0], metric_model.stabilization.tau[0], rtol=1e-3)


# --- dolfinx = proteus with the metric option (C51 close-out (b), last item) -----------------------------------------------

#: Pe 1000 SUPG, b = (1, 0.5), eps = 1e-3, u = sin(pi x) sin(pi y), P1, right-diagonal triangles: the L2 errors of dolfinx 0.11
#: through ymf's UFL (ymf cekees/ymf#32, ``stabilization.metric``; scratch-c53-close/fd_dx_series.py), 2026-12-18, and the
#: range of the element tau at 16 cells (dolfinx: ``1/sqrt(b.G b + CI nu^2 G:G + 1e-8)``, G from ``K`` or ``R K``)
DOLFINX_PE1000_P1 = {("reference", 16): 2.630865e-03, ("reference", 32): 6.336273e-04,
                     ("equilateral", 16): 2.554744e-03, ("equilateral", 32): 6.165016e-04}
DOLFINX_TAU_16 = {"reference": (0.033067246427587536, 0.03720217005606564), "equilateral": (0.04973114415556969,) * 2}


def _pe1000():
    import test_weak_dirichlet_adr as base
    problem = base.poisson("strong")
    problem["adr"]["equations"] = [{
        "component": "u",
        "advection": {"f": ["1.0*u", "0.5*u"], "df": {"u": ["1.0", "0.5"]}, "depends_on": {"u": "linear"}},
        "diffusion": {"u": {"rowptr": [0, 1, 2], "colind": [0, 1], "a": ["1.0e-3", "1.0e-3"], "da": {}, "depends_on": {}}},
        "reaction": {"r": "-(2.0*numpy.pi**2*1.0e-3*numpy.sin(numpy.pi*x)*numpy.sin(numpy.pi*y)"
                          " + numpy.pi*(numpy.cos(numpy.pi*x)*numpy.sin(numpy.pi*y) + 0.5*numpy.sin(numpy.pi*x)*numpy.cos(numpy.pi*y)))",
                     "dr": {}, "depends_on": {}}}]
    problem["exact"] = {"u": "numpy.sin(numpy.pi*x)*numpy.sin(numpy.pi*y)"}
    return problem


@pytest.mark.parametrize("metric", SubgridError.METRICS)
def test_the_pe1000_supg_errors_and_taus_are_dolfinxs_with_the_same_metric(metric, tmp_path):
    """Proteus's ADR path with ``metric=`` against dolfinx with ymf's ``stabilization.metric`` of the same word, 16 and 32 cells:
    L2 error to 1e-4 (measured 5.3e-5 relative at worst: 2.631005e-03 / 2.630865e-03 reference, 2.554889e-03 / 2.554744e-03
    equilateral; 64 cells and P2 and Kovasznay in the PR), and the element tau of 16 cells in dolfinx's range to 1e-14
    (measured identical). ``equilateral`` is closer than ``reference`` only in being the metric both mean: the two metrics
    differ by 3 % in the error here and by 34 % in tau, dolfinx and proteus agree with the same one."""
    import os
    os.chdir(tmp_path)
    for cells in (16, 32):
        error = ADRProblem.run(_pe1000(), {"u": ("CG", 1)}, cells, stabilization="supg", metric=metric,
                               linear_solver="superlu")[2]["u"]
        assert error == pytest.approx(DOLFINX_PE1000_P1[(metric, cells)], rel=1e-4)
        if cells == 16:
            model = ADRProblem.run(_pe1000(), {"u": ("CG", 1)}, cells, stabilization="supg", metric=metric,
                                   linear_solver="superlu")[1]
            tau = model.stabilization.tau[0]
            assert tau.min() == pytest.approx(DOLFINX_TAU_16[metric][0], rel=1e-14)
            assert tau.max() == pytest.approx(DOLFINX_TAU_16[metric][1], rel=1e-14)
