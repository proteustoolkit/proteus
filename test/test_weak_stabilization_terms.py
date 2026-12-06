"""C51: the stabilization a weak form states is Proteus's: its tau against the kernel's (``pro weak``, ``pro run``)."""
import numpy
import pytest

from proteus import ADRProblem


def _formula(text, **values):
    """A record's tau formula, evaluated: ``|x|`` the symbols' norms, products written side by side."""
    from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations
    text = (text.replace("|ρ_t|", "abs_rho_t").replace("|v|", "nrm_v")
            .replace("ρ", "rho").replace("μ", "mu").replace("²", "**2"))
    expr = parse_expr(text, transformations=standard_transformations + (implicit_multiplication_application,),
                      local_dict={})
    return float(expr.subs({k: float(v) for k, v in values.items()}))


@pytest.mark.parametrize("dim", [2, 3])
def test_the_recorded_tau_is_the_kernels(dim):
    """The formulas of ADRProblem.stabilization_record, evaluated, equal calculateSubgridErrorNavierStokes2D_GLS_tau (the
    kernel's name; SubgridError calls it for nd 3 too, it reads nSpace from its arrays) and its ``_sd`` twin, on a sample
    element, for steady and transient solves."""
    csubgridError = pytest.importorskip("proteus.csubgridError")
    record = ADRProblem.stabilization_record("supg/pspg")
    c = record["constants"]
    rng = numpy.random.default_rng(3)
    for dmt in (0.0, 50.0):
        rho, mu, h_k = 1.3, 0.07, 0.21
        v = rng.uniform(-1, 1, dim)
        h = c["hFactor"] * h_k
        nrm = float(numpy.linalg.norm(v))
        values = dict(c_nu=c["c_nu"], c_a=c["c_a"], rho=rho, mu=mu, h=h, nrm_v=nrm, abs_rho_t=abs(dmt))
        tau_v = _formula(record["tau_formulas"]["tau_v"], **values)
        tau_p = _formula(record["tau_formulas"]["tau_p"], **values)
        n = 1
        elementDiameter = numpy.array([h_k])
        dm = numpy.full((1, n), rho)
        dmt_ = numpy.full((1, n), dmt)
        f = v.reshape(1, n, dim).copy()
        a = numpy.zeros((1, n, dim, dim))
        a[..., :, :] = numpy.diag([mu] * dim)
        a = a.reshape(1, n, dim * dim)
        tau0, tau1, cfl = (numpy.zeros((1, n)) for _ in range(3))
        kernel = csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau
        kernel(c["hFactor"], elementDiameter, dmt_, dm, f, a, tau0, tau1, cfl)
        assert tau0[0, 0] == pytest.approx(tau_v, rel=1e-13)
        assert tau1[0, 0] == pytest.approx(tau_p, rel=1e-13)
        # the diagonal-diffusion twin reads the entries of a on the diagonal only
        sd0, sd1 = numpy.zeros((1, n)), numpy.zeros((1, n))
        csubgridError.calculateSubgridErrorNavierStokes2D_GLS_tau_sd(
            c["hFactor"], elementDiameter, dmt_, dm, f, numpy.full((1, n, dim), mu), sd0, sd1, cfl)
        assert (sd0[0, 0], sd1[0, 0]) == (tau0[0, 0], tau1[0, 0])


def test_the_asgs_numbers_are_the_ones_numerics_gives_the_class():
    import inspect
    from proteus import SubgridError
    signature = inspect.signature(SubgridError.NavierStokesASGS_velocity_pressure.__init__)
    assert signature.parameters["hFactor"].default == ADRProblem.ASGS["hFactor"]
    assert signature.parameters["lag"].default == ADRProblem.ASGS["lag"]


@pytest.mark.parametrize("dim", [2, 3])
def test_the_scalar_supg_tau_is_the_kernels(dim):
    """The formula of ADRProblem.stabilization_record("supg"), evaluated with the element metric G = J⁻ᵀ J⁻¹, equals
    ``calculateSubgridError_ADR_generic_tau_sd`` (the kernel the dispatched ADR coefficients' ``sd`` path calls), at
    random quadrature points with a nonlinear-diffusion drift, a reaction and a time derivative."""
    csubgridError = pytest.importorskip("proteus.csubgridError")
    from proteus import DispatchWeak
    record = ADRProblem.stabilization_record("supg")
    assert (record["method"], record["tau"], record["lagged"]) == ("SUPG", "metric", ADRProblem.SUPG["lag"])
    assert record["constants"] == {"CI": ADRProblem.SUPG["CI"]}
    rng = numpy.random.default_rng(5)
    n = 6
    inverse_j = rng.uniform(-1, 1, (1, n, dim, dim)) + 3 * numpy.eye(dim)
    df, grad_phi = rng.uniform(-1, 1, (1, n, dim)), rng.uniform(-1, 1, (1, n, dim))
    a = rng.uniform(0.01, 0.3, (1, n, dim))          # the diagonal of the diffusion tensor (rowptr 0..dim)
    da = rng.uniform(-0.2, 0.2, (1, n, dim))
    dphi, dr, dmt = (rng.uniform(0.5, 2.0, (1, n)) for _ in range(3))
    rowptr = numpy.arange(dim + 1, dtype=ADRProblem.CSR_INDEX_DTYPE)
    colind = numpy.arange(dim, dtype=ADRProblem.CSR_INDEX_DTYPE)
    tau, pe, cfl = (numpy.zeros((1, n)) for _ in range(3))
    csubgridError.calculateSubgridError_ADR_generic_tau_sd(
        rowptr, colind, inverse_j.reshape(1, n, dim * dim), dmt, df, a, da, grad_phi, dphi, dr, pe, cfl, tau)
    for k in range(n):
        g = inverse_j[0, k].T @ inverse_j[0, k]
        v = df[0, k] - da[0, k] * grad_phi[0, k]      # f' - a' ∇φ, a' diagonal
        recorded = DispatchWeak.evaluate(
            record["tau_formulas"]["tau"], vGv=v @ g @ v, GdG=numpy.sum(g * g), nu=a[0, k].max() * dphi[0, k],
            R0=dr[0, k], A0=dmt[0, k], CI=record["constants"]["CI"])
        assert tau[0, k] == pytest.approx(recorded, rel=1e-13)


def test_the_scalar_supg_numbers_are_the_ones_numerics_gives_the_class():
    import inspect
    from proteus import SubgridError
    signature = inspect.signature(SubgridError.AdvectionDiffusionReaction_ASGS.__init__)
    assert signature.parameters["lag"].default == ADRProblem.SUPG["lag"]
    assert signature.parameters["stabFlag"].default == "1"      # the generic metric tau ignores the flag
