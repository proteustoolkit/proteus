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
