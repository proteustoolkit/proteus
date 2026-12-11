"""C51: the stabilization a weak form states is Proteus's: its tau against the kernel's (``pro weak``, ``pro run``)."""
import numpy
import pytest

from proteus import ADRProblem


def _channel_run():
    """A steady equal-order SUPG/PSPG run of plane Poiseuille flow (periodic ends), serial: ``(model, record)``."""
    import os
    import tempfile
    ymf = pytest.importorskip("ymf.symbolic")
    from ymf.closure import load
    import test_weak_closure
    path = os.path.join(tempfile.mkdtemp(), "channel.ymf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(test_weak_closure.POISEUILLE % "")
    doc, _, _ = load(path)
    problem = ymf.adr_problem(doc)
    spaces = {"v_0": ("CG", 1), "v_1": ("CG", 1), "p": ("CG", 1)}
    _, model, _ = ADRProblem.run(problem, spaces, 4, stabilization="supg/pspg")
    return model, ADRProblem.stabilization_record("supg/pspg")


def test_the_recorded_asgs_tau_is_the_one_the_class_computes_in_a_run():
    """The formulas of ADRProblem.stabilization_record("supg/pspg"), evaluated at every quadrature point of a run's last
    iterate (G = J⁻ᵀ J⁻¹, a = ρ v), equal the tau_v and tau_p of ``NavierStokesASGS_velocity_pressure(oldTau=False)``, which ``numerics()`` installs."""
    from proteus import DispatchWeak
    model, record = _channel_run()
    sge, q = model.stabilization, model.q
    from proteus import SubgridError
    assert type(sge) is SubgridError.NavierStokesASGS_velocity_pressure and not sge.oldTau
    assert record["tau"] == "metric"
    c = record["constants"]
    assert c == {"Ct": ADRProblem.ASGS["Ct"], "Cd": ADRProblem.ASGS["Cd"], "epsilon": ADRProblem.ASGS["epsilon"]}
    G = numpy.einsum("...ki,...kj->...ij", q["inverse(J)"], q["inverse(J)"])
    a = q[("dm", 1, 1)][..., None] * q[("f", 0)]
    checked = 0
    for e in range(G.shape[0]):
        for k in range(G.shape[1]):
            g = G[e, k]
            values = dict(c, vGv=a[e, k] @ g @ a[e, k], GdG=numpy.sum(g * g), trG=numpy.trace(g),
                          mu=q[("a", 1, 1)][e, k].min(), A0=q[("dmt", 1, 1)][e, k])
            tau_v = DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values)
            tau_p = DispatchWeak.evaluate(record["tau_formulas"]["tau_p"], tau_v=tau_v, **values)
            assert sge.tau[0][e, k] == pytest.approx(tau_v, rel=1e-12)
            assert sge.tau[1][e, k] == pytest.approx(tau_p, rel=1e-12)
            checked += 1
    assert checked == 32 * 6


def _kovasznay_run(tmp_path, spec):
    """A steady equal-order SUPG/PSPG run of Kovasznay flow (4 cells a side, P1/P1), serial: the model after its last
    Newton iteration. The strong residual, the tau and the adjoint are nonzero at every quadrature point."""
    ymf = pytest.importorskip("ymf.symbolic")
    from ymf.closure import load
    import test_adr_problem
    test_adr_problem._equal_order_kovasznay(spec, 4)
    doc, _, _ = load(str(spec))
    problem = ymf.adr_problem(doc)
    spaces = {"v_0": ("CG", 1), "v_1": ("CG", 1), "p": ("CG", 1)}
    return ADRProblem.run(problem, spaces, 4, stabilization="supg/pspg")[1]


from test_adr_problem import kovasznay_spec  # noqa: E402,F401  (the fixture)


def test_the_recorded_asgs_terms_are_the_ones_the_kernel_assembles(tmp_path, kovasznay_spec):
    """The terms of ADRProblem.stabilization_record("supg/pspg"), evaluated at every quadrature point of a run's last
    iterate with the kernel's own tau, equal what ``Transport`` assembles from ``subgridError`` and ``Lstar*w*dV``
    for every test function of every row (C51 round 4). Without the transposed term ``ρ v·((∇w) R_m)`` the momentum
    rows differ by 0.18 (the conservative flux's adjoint has it; ρ (v·∇)w does not), which is the 3-15 % the
    dolfinx run of the older record showed in the equal-order Kovasznay errors."""
    model = _kovasznay_run(tmp_path, kovasznay_spec)
    record = ADRProblem.stabilization_record("supg/pspg")
    q, sge = model.q, model.stabilization
    assert "ρ v·((∇w) R_m)" in record["terms"]["momentum"]
    tau_v, tau_p = sge.tau[0], sge.tau[1]
    rho = q[("dm", 1, 1)]
    v = numpy.stack([q[("u", 1)], q[("u", 2)]], axis=-1)
    grad_v = numpy.stack([q[("grad(u)", 1)], q[("grad(u)", 2)]], axis=-2)        # [e, k, i, j] = d_j v_i
    div_v = grad_v[..., 0, 0] + grad_v[..., 1, 1]
    # R_m = rho ((v.grad) v + v div v) + grad p (mu lap v = 0 for P1), and the kernel's own residual is the same
    R_m = rho[..., None] * (numpy.einsum("ekj,ekij->eki", v, grad_v) + v * div_v[..., None]) + q[("grad(u)", 0)]
    for i in range(2):
        assert q[("pdeResidual", 1 + i)] == pytest.approx(R_m[..., i], abs=1e-12)
    dV = q["dV"]
    grad_w = {c: q[("grad(v)", c)] for c in range(3)}                              # [e, k, node, j]
    # the pressure row: tau_v R_m . grad q
    kernel = sum((q[("subgridError", cj)][..., None] * q[("Lstar*w*dV", cj, 0)]).sum(axis=1) for cj in range(3))
    recorded = numpy.einsum("ek,eki,ekni,ek->en", tau_v, R_m, grad_w[0], dV)
    assert kernel == pytest.approx(recorded, abs=1e-14)
    for i in range(2):                                                             # the momentum rows
        c = 1 + i
        kernel = sum((q[("subgridError", cj)][..., None] * q[("Lstar*w*dV", cj, c)]).sum(axis=1) for cj in range(3))
        supg = numpy.einsum("ek,ek,ekj,eknj,ek->en", tau_v * rho, R_m[..., i], v, grad_w[c], dV)
        cross = numpy.einsum("ek,ek,ekj,eknj,ek->en", tau_v * rho, v[..., i], R_m, grad_w[c], dV)
        grad_div = numpy.einsum("ek,ek,ekn,ek->en", tau_p, div_v, grad_w[c][..., i], dV)
        assert numpy.abs(cross).max() > 1e-3                                        # the term is not negligible here
        assert kernel == pytest.approx(supg + cross + grad_div, abs=1e-14)
        assert not numpy.allclose(kernel, supg + grad_div, atol=1e-6)               # and the old record missed it


def test_the_asgs_tau_is_the_generators_template_and_rans2ps():
    """One example (a skewed element, a ρ that is not 1, a time term): ``SubgridError.metric_asgs_taus`` against the template's own
    words (written out here, not run: the compiled template needs the adrh build; c19's vms_test.py checks it against
    RANS2P's kernel, and weak_tau_probe.py checks this record's formula against that kernel) (``experimental/adrh/vms.h``: a*_I = ρ v_I, nu_a the smallest diagonal diffusion entry, tau_v = 1/sqrt(Ct dm_t² +
    a*ᵀG a* + 1e-12 + Cd nu_a² G:G), tau_p = 1/(c_p tr(G) tau_v)), and the constants against the ones RANS2P's record
    (verified against the kernel, test/dispatch) states."""
    from proteus import DispatchWeak, SubgridError
    rng = numpy.random.default_rng(11)
    for dim in (2, 3):
        J_inv = rng.uniform(-1, 1, (dim, dim)) + 2 * numpy.eye(dim)
        v, rho, dmt, nu = rng.uniform(-1, 1, dim), 1.7, 60.0, 0.3
        tau_v, tau_p, _ = SubgridError.metric_asgs_taus(v, numpy.array(rho), numpy.array(dmt), J_inv, numpy.array(nu))
        Gm = [[sum(J_inv[K][I] * J_inv[K][J] for K in range(dim)) for J in range(dim)] for I in range(dim)]
        astar = [rho * x for x in v]
        vGv = sum(astar[I] * astar[K] * Gm[I][K] for I in range(dim) for K in range(dim))
        G_dd_G = sum(Gm[I][K] ** 2 for I in range(dim) for K in range(dim))
        tr_G = sum(Gm[I][I] for I in range(dim))
        ref_v = 1.0 / numpy.sqrt(4.0 * dmt * dmt + vGv + 1.0e-12 + nu * nu * (36.0 * G_dd_G))
        assert float(tau_v) == pytest.approx(ref_v, rel=1e-13)
        assert float(tau_p) == pytest.approx(1.0 / (1.0 * tr_G * ref_v), rel=1e-13)
    assert (ADRProblem.ASGS["Ct"], ADRProblem.ASGS["Cd"]) == (DispatchWeak.RANS2P_CT, DispatchWeak.RANS2P_CD)


def test_the_asgs_numbers_are_the_ones_numerics_gives_the_class():
    import inspect
    from proteus import SubgridError
    signature = inspect.signature(SubgridError.NavierStokesASGS_velocity_pressure.__init__)
    assert signature.parameters["lag"].default == ADRProblem.ASGS["lag"]
    assert signature.parameters["oldTau"].default is True          # numerics() asks for the metric tau: oldTau=False
    assert {k: ADRProblem.ASGS[k] for k in ("Ct", "Cd", "epsilon")} == SubgridError.METRIC_TAU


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


def test_the_element_size_tau_is_still_the_default_and_differs_from_the_metric_one(monkeypatch):
    """``NavierStokesASGS_velocity_pressure()`` keeps its element-size tau (``oldTau=True``): the same run with it
    in the place of what ``supg/pspg`` installs solves, and to another tau on a skewed mesh (the channel's 4 cells
    make 1 x 0.25 elements), which is what ``oldTau=False`` changes."""
    from proteus import SubgridError
    metric = _channel_run()[0]
    original = SubgridError.NavierStokesASGS_velocity_pressure
    monkeypatch.setattr(SubgridError, "NavierStokesASGS_velocity_pressure",
                        lambda *args, **kwargs: original(*args, **dict(kwargs, oldTau=True)))
    element_size = _channel_run()[0]
    assert element_size.stabilization.oldTau and not metric.stabilization.oldTau
    # the velocity solves in both; the stabilization parameters are different numbers
    assert numpy.isfinite(element_size.u[1].dof).all() and numpy.isfinite(metric.u[1].dof).all()
    assert not numpy.allclose(element_size.stabilization.tau[0], metric.stabilization.tau[0], rtol=1e-3)
