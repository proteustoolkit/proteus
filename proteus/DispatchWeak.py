"""The weak form each dispatched sub-problem solves, as the closure records it (C51 round 2).

:mod:`proteus.Dispatch` says which mprans module a sub-problem runs and with which flags; this module says what
that module solves, in the words of a ymf weak form (``model.weak_forms``): the Galerkin terms, and the stabilization
as formulas, constants and terms (``ymf.stabilization.weak_check``), read off the dispatched values and the kernel's
own formulas, not off a spec's prose. ``pro run`` records ``weak_forms(found)`` with every dispatched output
(``transformations.discrete_to_weak.weak_forms``, one entry per sub-problem), as it records the ADR path's
(:mod:`proteus.cli.weak`).

What each family records (the tau of each is the kernel's, :mod:`proteus.kernels`):

* ``vof`` and ``ncls``: SUPG with the metric tau (``useMetrics`` 1: ``1/sqrt(Ct A0² + a·G a + 1e-8)``, ``Ct`` 4) or the
  element-size tau (``useMetrics`` 0), the shock-capturing viscosity ``factor |R| ...`` (``beta``, ``reference`` in the
  metric form) and its lag. The tau uses the advective velocity at the current time level (``lagged: false``: the
  kernel has no other: its SubgridError class is a placeholder).
* ``rdls``: SUPG with the redistancing tau (metric: ``1/(sqrt(a·G a) + 1e-8)``), classical shock capturing. Not
  lagged by default; ``lagged: true`` builds ``RDLS.SubgridError(lag=True)`` and the kernel's ``lag_subgridError = 1``:
  tau's dH from the previous accepted step, residual and adjoint current (the decided meaning).
* ``rans2p``: ASGS, ``tau_v`` and ``tau_p`` (metric: ``1/sqrt(Ct A0² + a·G a + 1e-12 + Cd μ² G:G)``,
  ``1/(ε tr(G) tau_v)``), the shock-capturing viscosity ``C_dc |R_v| / sqrt(G:G)``. Kernel = record at quadrature
  points on the dam-break deck: ``tau_v`` 8e-12 (661 points), ``tau_p`` 5e-15 (128 velocity rows of the residual's
  pressure-stabilizing term, ``tau_p`` between 1.26 and 6.95), the shock-capturing viscosity 2e-15 (661 points). ``lagged: true`` is the
  decided meaning: the velocity of tau is the previous time level's (``SubgridError(lag=True)``; the first step is
  unlagged, as the class says). The kernel's adjoint terms take the lagged velocity too (``q_velocity_sge``), which
  the decided meaning does not say; the record says so in the symbol ``a``. The element-size tau (``useMetrics`` 0,
  ``tau: element_size``) is checked the same way (C51 round 4): ``tau_v`` 9.5e-12 (661 points), ``tau_p`` 5.6e-15 (128
  rows), the shock-capturing viscosity 2e-15 (661 points).
* ``sw2dcv``, ``gn_sw2dcv``: no weak form in the residual-based sense: the low-order scheme's graph viscosity, an
  entropy viscosity of coefficient ``cE`` and a convex-limited blend of the two (EV/FCT), recorded as that.
* ``mcorr``, ``clsvof``, ``pres``, ``presinc``, ``presinit``: no stabilization (``method: none``).
* ``rans3pf``: the flags the dispatch set (``ARTIFICIAL_VISCOSITY``, ``USE_SUPG``) as words; with ``SUPG``,
  ``tau_v`` (metric ``1/sqrt(Ct A0² + a·G a + Cd μ² G:G + 1e-12)``, or the element-size one) and the SUPG term, with
  ``tau_p`` recorded as computed and unused; with ``residual_shock_capturing`` the viscosity ``C_dc |R_m| / sqrt(G:G)``.
  The advective velocity of tau is the kernel's extrapolated ``velocityStar`` (the previous levels' only), so
  the lag is always on and ``lagged: false`` is refused. The element-size ``tau_v`` equals the kernel's at 1188 SUPG
  rows (1.6e-14; the metric one 3.8e-14) and its shock-capturing viscosity at 1911 points (2e-16); ``mu`` in them is the
  kernel's blend ρ₀ν₀(1-H) + ρ₁ν₁H, not (blended ρ)(blended ν).

:func:`evaluate` evaluates a recorded formula with given values, which is how the tests compare it with the kernel.
"""
import re

__all__ = ["weak_forms", "weak_form", "evaluate", "FAMILIES"]

#: the kernel's tau constants (``Ct_sge`` in VOF.h and NCLS.h; ``Ct_sge`` and ``Cd_sge`` of the RANS2P LevelModel)
SCALAR_CT = 4.0
RANS2P_CT, RANS2P_CD = 4.0, 36.0

_BOUNDARY = ("Boundary terms: the numerical flux's (an upwind advective flux, the diffusive flux with the "
             "interior-penalty treatment); where a face carries no condition the natural flux.")


def _tau_kind(coefficients, where):
    """``metric`` (``useMetrics`` 1) or ``element_size`` (0): a value between would blend the two taus, which no
    recorded formula states."""
    use = coefficients.get("useMetrics", 1.0)
    if use not in (0.0, 1.0):
        raise ValueError("%s: useMetrics %r blends the metric tau with the element-size tau; the weak form records "
                         "one of them (1 or 0)" % (where, use))
    return "metric" if use == 1.0 else "element_size"


def _spaces(model):
    names = {"fields": "H1(Ω)", "velocity": "H1(Ω)", "pressure": "H1(Ω)"}
    trial = []
    for slot in model.components:
        space = model.spaces[slot]
        trial.append("%s^%s" % (names[slot], "d") if slot == "velocity" else names[slot])
    return " × ".join(trial), " × ".join(trial)


def _shock_capturing(model, kind, classical=False):
    """The shock-capturing entry of a scalar SUPG record: ``(block for the record, formula text, constants)``."""
    factor = float(model.numerics.get("shockCapturing.shockCapturingFactor", 0.0))
    lag = bool(model.numerics.get("shockCapturing.lag", False))
    if factor == 0.0:
        return None
    block = {"factor": factor, "lagged": lag}
    constants = {"sc_factor": factor}
    if kind == "metric":
        if classical:
            block["beta"] = 1.0
            formula = "sc_factor abs(R) / sqrt(gGg + 1e-12)"
        else:
            beta = float(model.coefficients.get("sc_beta", 1.0))
            ref = float(model.coefficients.get("sc_uref", 1.0))
            block["beta"], block["reference"] = beta, ref
            constants.update(sc_beta=beta, sc_uref=ref)
            formula = ("sc_factor abs(R) (1/sqrt(gGg + 1e-12))**(2 - sc_beta) "
                       "(1/(sc_uref sqrt(GdG + 1e-12)))**(sc_beta - 1)")
    else:
        formula = "sc_factor h abs(R) / (2 sqrt(grad_u2 + 1e-12))"
    return block, formula, constants


_SC_SYMBOLS = {
    "R": "the strong residual of the equation at the current iterate",
    "gGg": "∇uᵀ G ∇u, G the element metric (G = J⁻ᵀ J⁻¹ of the reference map)",
    "GdG": "G:G, the squared Frobenius norm of the metric",
    "grad_u2": "|∇u|²",
    "ν_sc": "the shock-capturing viscosity, the formula of the constants sc_*, taken from the previous time level "
            "where the shock-capturing block says lagged: true (after the first step)",
}


def _entry(model, label_extra, bilinear, linear, stabilization, notes, inf_sup=None):
    trial, test = _spaces(model)
    entry = {
        "label": "%s_%s" % (model.name, label_extra),
        "provenance": "proteus_derived",
        "derivation": (
            "Written from what proteus.kernels.%s solves under this dispatch (the flags and numbers of "
            "transformations.dispatch): the kernel's own residual terms and tau formulas. %s"
            % (model.module.rpartition(".")[2], notes)),
        "solution_spaces": {"trial": trial, "test": test},
        "bilinear": bilinear,
        "linear": linear,
        "boundary_conditions": _BOUNDARY,
        "stabilization_method": stabilization["method"] if stabilization["method"] != "none" else "none",
        "stabilization": stabilization,
        "notes": "Recorded by proteus.DispatchWeak for the sub-problem %s (module %s, cell %s)."
                 % (model.subproblem, model.module, model.cell),
    }
    if inf_sup:
        entry["inf_sup_stability"] = inf_sup
    return entry


# --- the scalar transport models --------------------------------------------------------------------------------------


def _scalar_supg(model, advective, redistancing=False):
    coefficients = model.coefficients
    kind = _tau_kind(coefficients, model.subproblem)
    # VOF and NCLS: the kernel's tau takes the velocity of the current time level. RDLS: tau's dH lags (once per accepted
    # step) when the SubgridError is built with lag=True, which is what "subgridError.lag" says
    lagged = bool(model.numerics.get("subgridError.lag", False)) if redistancing else False
    sc = _shock_capturing(model, kind, classical=redistancing)
    constants = {}
    symbols = {
        "a": advective,
        "A0": "the time derivative of the mass coefficient, dm_t (ε/Δt in backward Euler)",
        "vGv": "aᵀ G a, G the element metric (G = J⁻ᵀ J⁻¹ of the reference map)",
        "nrm_a": "|a|, the Euclidean norm of a",
        "h": "the element diameter",
    }
    if redistancing:
        # the Dispatch's RDLS has no time term (the kernel's timeIntegrationScale is 0): dm_t = 0
        symbols.pop("A0")
        formulas = {"tau": ("1/(sqrt(vGv) + 1e-8)" if kind == "metric" else
                            "1/sqrt(4 nrm_a**2/h**2 + 1e-8)")}
    elif kind == "metric":
        constants["Ct"] = SCALAR_CT
        formulas = {"tau": "1/sqrt(Ct A0**2 + vGv + 1e-8)"}
    else:
        formulas = {"tau": "1/(2 nrm_a/h + abs(A0) + 1e-8)"}
    terms = {"supg": "+ Σ_K ∫K τ R (a·∇w) dx"}
    stabilization = {"method": "SUPG", "tau": kind, "lagged": lagged}
    if sc is not None:
        block, formula, sc_constants = sc
        stabilization["shock_capturing"] = block
        formulas["nu_sc"] = formula
        constants.update(sc_constants)
        terms["shock_capturing"] = "+ Σ_K ∫K ν_sc ∇u·∇w dx"
        symbols.update({k: v for k, v in _SC_SYMBOLS.items() if k in formula or k == "ν_sc"})
    else:
        stabilization["shock_capturing"] = "none"
    symbols["R"] = "the strong residual of the equation at the current iterate"
    stabilization.update(tau_formulas=formulas, constants=constants, symbols=symbols, terms=terms)
    return stabilization


def _vof_like(model, equation):
    porosity = "ε"
    stabilization = _scalar_supg(model, "ε v, the advective velocity of the equation (v the flow's velocity, "
                                              "ε the porosity)")
    bilinear = "u: ∫Ω ∂(ε u)/∂t w dx - ∫Ω ε u v·∇w dx + ∫∂Ω (ε u v·n)^upwind w ds + stabilization: " + \
        " ".join(stabilization["terms"].values())
    return _entry(model, "supg", bilinear, "u: boundary inflow data on the faces that carry a value",
                  stabilization,
                  "R = ε(∂u/∂t + v·∇u), the strong residual of %s." % equation)


def _vof(model):
    return _vof_like(model, "the volume-fraction transport equation")


def _ncls(model):
    return _vof_like(model, "the level-set transport equation")


def _rdls(model):
    stabilization = _scalar_supg(model, "dH, the derivative of the Hamiltonian H = S_ε(φ0) |∇φ| with respect "
                                              "to ∇φ at the current iterate (in tau: the previous accepted step's when lagged: true)",
                                 redistancing=True)
    bilinear = ("φ: ∫Ω S_ε(φ0) (|∇φ| - 1) w dx + ∫Ω ν_bg ∇φ·∇w dx + weak Dirichlet terms where φ is pinned near "
                "the interface + stabilization: " + " ".join(stabilization["terms"].values()))
    return _entry(model, "supg", bilinear, "φ: 0", stabilization,
                  "R = S_ε(φ0)(|∇φ| - 1), the strong residual of the redistancing equation, solved to steady "
                  "state (the dispatched RDLS has no time term); S_ε is the regularized sign of the level set the "
                  "transport left, ν_bg the background diffusion 2 epsFact_redist h_φ the kernel adds, h_φ the "
                  "element size by the metric.")


# --- the flow models ----------------------------------------------------------------------------------------------------


def _rans2p(model):
    coefficients = model.coefficients
    kind = _tau_kind(coefficients, model.subproblem)
    lagged = bool(model.numerics.get("subgridError.lag", True))
    c_dc = float(model.numerics.get("shockCapturing.shockCapturingFactor", 0.0))
    constants = {"hFactor": float(model.numerics.get("subgridError.hFactor", 1.0)), "epsilon": 1.0}
    if kind == "metric":
        constants.update(Ct=RANS2P_CT, Cd=RANS2P_CD)
        formulas = {"tau_v": "1/sqrt(Ct A0**2 + vGv + 1e-12 + Cd mu**2 GdG)",
                    "tau_p": "1/(epsilon trG tau_v)"}
    else:
        formulas = {"tau_v": "1/(4 mu/h**2 + 2 nrm_a/h + abs(A0))",
                    "tau_p": "(4 mu + 2 nrm_a h + abs(A0) h**2)/epsilon"}
    symbols = {
        "a": "ρ ε v_τ, the advective velocity of the momentum equation in τ and in the adjoint terms (q_velocity_sge), "
             "v_τ the velocity at the current time level (lagged: false) or at the previous one (lagged: true; the "
             "first step is unlagged: SubgridError nStepsToDelay 1). With lagged: true the adjoint terms take the "
             "previous velocity too, which is more than the decided meaning of lagged (τ's velocity alone); the "
             "other arguments of τ keep the current iterate",
        "A0": "the time derivative of the momentum mass coefficient plus the porous drag source, dm_t + dS/du "
              "(ρ ε/Δt in backward Euler, ρ the density)",
        "vGv": "aᵀ G a, G the element metric (G = J⁻ᵀ J⁻¹ of the reference map)",
        "GdG": "G:G, the squared Frobenius norm of G", "trG": "tr(G)",
        "nrm_a": "|a|", "h": "hFactor h_K, h_K the element diameter",
        "mu": "the dynamic viscosity μ (the (1, 1) entry of the momentum diffusion tensor, per unit porosity)",
        "epsilon": "the porosity ε (1 where there is none)",
        "R_m": "the strong momentum residual, the pressure gradient included",
        "R_c": "the strong continuity residual ∇·(ε v)",
    }
    # the adjoint of the pressure gradient in the momentum rows is -ε∇w and of the divergence in the continuity row -ε∇q
    # (RANS2P.h: dmom_u_ham_grad_p = ε, dmass_adv_u = ε): both stabilization terms carry the porosity
    terms = {"momentum": "+ Σ_K ∫K τ_v R_m·(ρ ε (a_τ·∇)w) dx + Σ_K ∫K ε τ_p R_c ∇·w dx",
             "pressure": "+ Σ_K ∫K ε τ_v R_m·∇q dx"}
    stabilization = {"method": "ASGS", "tau": kind, "lagged": lagged}
    if c_dc:
        stabilization["shock_capturing"] = {"factor": c_dc, "lagged": bool(model.numerics.get("shockCapturing.lag", True))}
        constants["C_dc"] = c_dc
        formulas["nu_sc"] = ("C_dc abs(Rv) / sqrt(GdG + 1e-12)" if kind == "metric" else
                             "C_dc abs(Rv) hFactor**2 h_K**2")
        symbols["Rv"] = "|R_m|, the Euclidean norm of the strong momentum residual"
        symbols["h_K"] = "the element diameter"
        symbols["ν_sc"] = "the shock-capturing viscosity, from the previous time level where lagged: true"
        terms["shock_capturing"] = "+ Σ_K ∫K ν_sc ∇v:∇w dx"
    else:
        stabilization["shock_capturing"] = "none"
    stabilization.update(tau_formulas=formulas, constants=constants, symbols=symbols, terms=terms)
    nonconservative = coefficients.get("NONCONSERVATIVE_FORM", 1.0) > 0
    inertia = ("ρ ε (∂v/∂t + v·∇v)" if nonconservative else "∂(ρ ε v)/∂t + ∇·(ρ ε v ⊗ v)")
    bilinear = ("v: ∫Ω %s·w dx + ∫Ω 2 μ ε D(v):∇w dx - ∫Ω p ε ∇·w dx + drag/porous terms\n"
                "p: ∫Ω ε ∇·v q dx\n"
                "stabilization: %s" % (inertia, " ".join(terms.values())))
    return _entry(model, "asgs", bilinear, "v: ∫Ω ρ ε g·w dx + boundary tractions\np: 0", stabilization,
                  "Equal-order (P1/P1) velocity and pressure under the ASGS terms, which stabilize the pair; the "
                  "momentum and pressure parts are weighted by MOMENTUM_SGE, VELOCITY_SGE and PRESSURE_SGE "
                  "(%s)." % ", ".join("%s %g" % (k, coefficients.get(k, 1.0))
                                       for k in ("MOMENTUM_SGE", "VELOCITY_SGE", "PRESSURE_SGE")),
                  inf_sup="circumvented by the ASGS pressure-stabilizing terms")


_RANS3PF_METHODS = {3: "graph_viscosity_smoothness", 4: "graph_viscosity_entropy_residual",
                    2: "entropy_viscosity", 1: "residual_shock_capturing", 0: "none"}

RANS3PF_CT, RANS3PF_CD = 4.0, 36.0


def _rans3pf(model):
    """The velocity step of the projection scheme. ``USE_SUPG`` 1 (the ``SUPG`` word): the momentum equation's
    SUPG term with ``tau_v`` (RANS3PF2D.h ``calculateSubgridError_tau``); ``ARTIFICIAL_VISCOSITY`` 1: the residual
    shock-capturing viscosity; 2, 3, 4: entropy and graph viscosity, algebraic (flags only).

    Facts of the kernel the record states: (1) the advective velocity of tau and of the adjoint is the model's
    ``velocityStar``, the extrapolation ``(1 + r) v^n - r v^{n-1}`` of the previous levels (``RANS3PF.Coefficients.preStep``;
    ``r = Δt/Δt_old``, 1 for first order), never the iterate; the SubgridError's own ``lag`` and ``v_last`` are not read by the
    kernel, so ``subgridError.lag`` changes nothing and the dispatch refuses ``lagged: false``; (2) ``tau_p`` and its
    term are computed but commented out of the residual (the pressure comes from the projection steps), so only
    ``tau_v`` is part of the weak form; (3) the pressure does not enter the strong momentum residual (the dispatch sets
    ``INT_BY_PARTS_PRESSURE`` 1: the pressure term is integrated by parts and the strong residual lacks ε∇p)."""
    coefficients = model.coefficients
    av, supg = int(coefficients.get("ARTIFICIAL_VISCOSITY", 3)), int(coefficients.get("USE_SUPG", 0))
    method = "SUPG" if supg else _RANS3PF_METHODS[av]
    tau_p_note = ""
    block = {"method": method, "constants": {"ARTIFICIAL_VISCOSITY": float(av), "USE_SUPG": float(supg)},
             "symbols": {"ARTIFICIAL_VISCOSITY": "the kernel's switch: 0 none, 1 residual shock capturing, "
                                                 "2 entropy viscosity, 3 graph viscosity with a smoothness "
                                                 "indicator, 4 graph viscosity with an entropy residual"}}
    if method == "SUPG" or (method == "residual_shock_capturing"):
        kind = _tau_kind(coefficients, model.subproblem)
        h_factor = float(model.numerics.get("subgridError.hFactor", 1.0))
        constants = block["constants"]
        constants.update(hFactor=h_factor)
        symbols = block["symbols"]
        symbols.update({
            "GdG": "G:G, the squared Frobenius norm of the element metric G = J⁻ᵀ J⁻¹ of the reference map",
            "R_m": "the strong momentum residual ρ ε (∂v/∂t + v·∇v) - ρ ε g + the drag sources (the pressure gradient "
                   "is not in it: the pressure term is integrated by parts)"})
        if method == "SUPG":
            constants.update(Ct=RANS3PF_CT, Cd=RANS3PF_CD)
            formulas = {"tau_v": ("1/sqrt(Ct A0**2 + vGv + Cd mu**2 GdG + 1e-12)" if kind == "metric" else
                                  "1/(4 mu/h**2 + 2 nrm_a/h + abs(A0))")}
            symbols.update({
                "a": "ρ ε v*, v* the extrapolated velocity (1 + r) v^n - r v^{n-1} of the previous time levels (the model's "
                     "velocityStar, set once per step; r = Δt/Δt_old, 1 for first order and on the first step v* = v^n): the "
                     "advective velocity of τ_v and of the adjoint term. Never the Newton iterate",
                "A0": "the time derivative of the momentum mass coefficient plus the drag source's derivative, "
                      "ρ ε α_BDF + dS/du (α_BDF the time integrator's leading coefficient)",
                "vGv": "aᵀ G a", "nrm_a": "|a|", "h": "hFactor h_K, h_K the element diameter",
                "mu": "the dynamic viscosity ρ ν of the point's mixture (the (1, 1) entry of the momentum diffusion "
                      "tensor, per unit porosity and solid-fraction factor)"})
            block["tau"] = kind
            block["lagged"] = True
            block["shock_capturing"] = "none"
            block["tau_formulas"] = formulas
            block["terms"] = {"supg": "+ Σ_K ∫K τ_v R_m·(ρ ε (a·∇)w) dx"}
            tau_p_note = (" tau_p = 1/(ε tr(G) τ_v) (times PSTAB) is computed by the kernel but its term is "
                          "commented out of the residual: it is not part of this weak form.")
        else:
            c_dc = float(model.numerics.get("shockCapturing.shockCapturingFactor", 0.0))
            constants["C_dc"] = c_dc
            block["tau"] = kind
            block["shock_capturing"] = {"factor": c_dc, "lagged": bool(model.numerics.get("shockCapturing.lag", True))}
            block["tau_formulas"] = {"nu_sc": ("C_dc abs(Rv) / sqrt(GdG + 1e-12)" if kind == "metric" else
                                               "C_dc abs(Rv) hFactor**2 h_K**2")}
            symbols["Rv"] = "|R_m|, the Euclidean norm of the strong momentum residual"
            symbols["h_K"] = "the element diameter"
            symbols["ν_sc"] = ("the shock-capturing viscosity, from the previous time level where lagged: true (the "
                               "class delays the lag by one step)")
            block["terms"] = {"shock_capturing": "+ Σ_K ∫K ν_sc ∇v:∇w dx"}
    return _entry(model, "velocity_step",
                  "v: ∫Ω ρ ε (∂v/∂t + v·∇v)·w dx + ∫Ω 2 μ ε D(v):∇w dx - ∫Ω p ε ∇·w dx + stabilization "
                  "(%s)" % method, "v: ∫Ω ρ ε g·w dx + boundary tractions", block,
                  "The velocity step of the projection scheme (the pressure comes from PresInc and Pres)." + tau_p_note)


def _none_entry(model, equation, bilinear):
    return _entry(model, "galerkin", bilinear, "0",
                  {"method": "none", "shock_capturing": "none"},
                  "No stabilization: %s" % equation)


def _mcorr(model):
    return _none_entry(model, "the mass correction is a Galerkin form",
                       "φc: ∫Ω (H_ε(φ + φc) - χh) w dx + ∫Ω εd ∇φc·∇w dx")


def _clsvof(model):
    return _none_entry(model, "CLSVOF solves transport and redistancing of one level set with its own regularization "
                              "(epsFactRedist, lambdaFact) and a conserved volume, with no SUPG or shock capturing",
                       "φ: ∫Ω ∂φ/∂t w dx + ∫Ω v·∇φ w dx + redistancing and volume-conservation terms")


def _pressure(model):
    return _none_entry(model, "a Poisson-type projection step", "p: ∫Ω ∇p·∇q dx")


# --- the shallow-water models -------------------------------------------------------------------------------------------


def _shallow_water(model, unknowns):
    cE = float(model.coefficients.get("cE", 1.0))
    lumped = int(model.coefficients.get("LUMPED_MASS_MATRIX", 0))
    stabilization = {
        "method": "entropy_viscosity",
        "constants": {"cE": cE, "LUMPED_MASS_MATRIX": float(lumped)},
        "symbols": {
            "d^L": "the low-order dissipative matrix: the graph viscosity d_ij of the largest wave speed on the edge ij",
            "d^H": "the high-order dissipative matrix: the entropy viscosity d^EV_ij = cE max of the entropy "
                   "residual over the edge's two nodes, bounded by d^L",
            "limiter": "the convex limiter blending the low- and high-order updates (FCT-style) within local bounds "
                       "of the solution",
        },
        "terms": {"graph_viscosity": "+ Σ_j d_ij (U_j - U_i) with d_ij = min(d^L_ij, d^EV_ij) and the limited "
                                     "blend of the low-order update, convex limiter"},
    }
    return _entry(model, "convex_limiting",
                  "%s: Σ_j m_ij dU_j/dt - Σ_j c_ij·F(U_j) + Σ_j d_ij (U_j - U_i) = 0 (an edge-based scheme: "
                  "the %s mass matrix)" % (unknowns, "lumped" if lumped else "consistent"),
                  "bathymetry, friction and boundary data as the scheme's source and boundary terms",
                  stabilization,
                  "An algebraic scheme (graph viscosity with entropy-viscosity and convex limiting, SSP RK3 in "
                  "time), not a residual-based weak form: the entry records its parameters, with c_ij the "
                  "discrete gradient and m_ij the mass matrix.")


def _sw2dcv(model):
    return _shallow_water(model, "(h, hu, hv)")


def _gn_sw2dcv(model):
    return _shallow_water(model, "(h, hu, hv, hη, hw, hβ)")


#: the weak form of each module, by the last word of its dotted name
FAMILIES = {"VOF": _vof, "NCLS": _ncls, "RDLS": _rdls, "RANS2P": _rans2p, "RANS3PF": _rans3pf, "MCorr": _mcorr,
            "CLSVOF": _clsvof, "PresInc": _pressure, "Pres": _pressure, "PresInit": _pressure, "SW2DCV": _sw2dcv,
            "GN_SW2DCV": _gn_sw2dcv}


def weak_form(model):
    """The weak form entry of one dispatched sub-problem (:class:`proteus.Dispatch.Dispatched`)."""
    try:
        build = FAMILIES[model.module.rpartition(".")[2]]
    except KeyError:
        raise ValueError("no weak form recorded for the module %s: add it to proteus.DispatchWeak"
                         % (model.module,)) from None
    return build(model)


def weak_forms(found):
    """``{sub-problem: weak form entry}`` for a dispatched discretization, in solve order."""
    return {model.subproblem: weak_form(model) for model in found}


_NAMES = (("²", "**2"),)


def evaluate(text, **values):
    """A recorded formula (``tau_formulas`` entry), evaluated: products written side by side, ``**`` powers, the
    functions ``sqrt`` and ``abs``; every symbol of the formula must be in ``values``."""
    from sympy.parsing.sympy_parser import implicit_multiplication, parse_expr, standard_transformations
    for old, new in _NAMES:
        text = text.replace(old, new)
    expr = parse_expr(text, transformations=standard_transformations + (implicit_multiplication,),
                      local_dict={})
    missing = sorted(str(s) for s in expr.free_symbols if str(s) not in values)
    if missing:
        raise ValueError("%r needs values for %s" % (text, ", ".join(missing)))
    return float(expr.subs({k: float(v) for k, v in values.items()}))
