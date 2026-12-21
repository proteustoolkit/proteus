#!/usr/bin/env python3
"""Write the generator's JSON inputs from ymf (needs ymf[symbolic] and sympy):

    PYTHONPATH=<ymf>/src:. python make_inputs.py <ymf checkout>/tests/fixtures/two_phase

Two specs are read, ymf's two-phase dam break as DispatchTable states it (dambreak_formulation.ymf: no porosity, so the kernels
compare with proteus's own fixtures) and the same with a porous block (dambreak_porous.ymf, 2D and 3D). Every sub-problem of
the discretization becomes ``inputs/<prefix><name>_<dim>d.json`` (spec.kernel_input): there is no list of which kernels to
build, no per-model field declaration, no stabilization written here. The porous spec is re-dimensioned to 3D by adding the
box's third axis and the gravity's third component (the equations are written over coordinates, so nothing else changes).
Which of the inputs the engine can take is the generator's refusal (regenerate.sh).
"""
import copy
import json
import os
import sys

from ymf.schema import load_ymf
from ymf.symbolic.split import split_problem

from spec import kernel_input

HERE = os.path.dirname(os.path.abspath(__file__))
DISCRETIZATION = "level_set_five"


def write(name, spec):
    os.makedirs(os.path.join(HERE, "inputs"), exist_ok=True)
    with open(os.path.join(HERE, "inputs", name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def redimension(doc, dim, depth=0.6, vertical_z=False):
    """The same spec in ``dim`` = 3: one more axis of the box (depth), a 0 for it in the vector coefficient with the gravity role.
    ``vertical_z``: the new axis is the lateral one and the old second axis stays (the 2D vertical is the third: a 3D deck's gravity is
    (0, 0, -g), damBreakLevelSet3D's), so the 0 goes second."""
    doc = copy.deepcopy(doc)
    form = doc["model"]["strong_form"]
    if dim == 3:
        domain = form["domain"]
        cut = domain.rindex("],") + 1            # the box ends at the last "]," (the time interval follows)
        form["domain"] = "%s × [0, %g]%s" % (domain[:cut], depth, domain[cut:])
        for entry in form["coefficients"].values():
            if isinstance(entry, dict) and entry.get("role") == "gravity":
                if vertical_z:
                    first, rest = entry["formula"].strip("() ").split(",", 1)
                    entry["formula"] = "(%s, 0,%s)" % (first, rest)
                else:
                    entry["formula"] = entry["formula"].rstrip(") ") + ", 0)"
    return doc


SPECS = (("dambreak_formulation.ymf", "", (2, 3)), ("dambreak_porous.ymf", "Porous", (2, 3)))


def constructed(doc, equation, lagged=None):
    """No fixture states a lagged coefficient, so the engine reads it from this constructed spec: the dam break's level-set
    sub-problem solving ``equation`` with the state coefficient kappa = 1 + phi^2 (ymf's own split_problem classifies the equation
    and writes the named form), no shock capturing, and optionally kappa lagged (ymf round 5's `lagged_coefficients`)."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == "ncls")
    doc["model"]["strong_form"]["coefficients"]["κ"] = {"formula": "1 + φ*φ", "units": "1"}
    sub.pop("solves")
    sub["for"] = "φ"
    sub["equation"] = equation
    sub["stabilization"] = {"method": "SUPG", "tau": "metric", "lagged": False, "shock_capturing": "none"}
    if lagged:
        sub["lagged_coefficients"] = {"κ": lagged}
    return doc


#: the constructed problems: name -> equation; each is written unlagged, lagged to the previous iterate and to the previous step
CONSTRUCTED = {"transport": "∂φ/∂t + ∇·(κ v φ) = 0"}
#: constructed problems with no lagging, for the slots of C19 slice 2: a reaction and a diffusion that depend on u (kappa(u)), linear
#: advection (so the Jacobian is exactly what the slots give)
SLOTS = {"reacdiff": "∂φ/∂t + ∇·(v φ) − ∇·(κ ∇φ) + κ φ = 0"}


def shock_unlagged(doc, subproblem):
    """The spec's sub-problem with the shock-capturing viscosity not lagged (`shock_capturing: {lagged: false}`): proteus evaluates it
    at the current iterate until each model's lag switches on (the first calls of a run), so a run's every call has a functor."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == subproblem)
    stab = dict(sub.get("stabilization") or entry.get("stabilization"))
    stab["shock_capturing"] = dict(stab["shock_capturing"], lagged=False)
    sub["stabilization"] = stab
    return doc


def subgrid_lagged(doc, subproblem):
    """The spec's sub-problem with `stabilization: {lagged: true}`: the scalar SUPG word, cekees's meaning (2026-12-06): the advective
    velocity in tau is the previous time level's, a per-point input of the driver (the kernel's `aLast`); the residual's own velocity
    is the current one. proteus's VOF and NCLS kernels have no such lag (the decks that lag it do so in a driver, engine_run.py); RDLS's
    kernel has it as `lag_subgridError` = 1."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == subproblem)
    stab = dict(sub.get("stabilization") or entry.get("stabilization"))
    stab["lagged"] = True
    sub["stabilization"] = stab
    return doc


#: proteus's RDLS adds a background diffusion factor * h_e to the viscosity where |phi| > 2 eps (RDLS.h: eps = epsFact h_phi,
#: backgroundDiffusionFactor 0.01 in the deck); the spec's redistancing says neither (an ask of C42: a word for it). The engine takes it
#: as a stated diffusion term of the sub-problem, the way the flow variants state what the spec does not: a coefficient
#: factor h_e [|phi_s| > 2 eps] with the element diameter h_e the second size of the sub-problem (the first, `h`, is h_phi, the node
#: diameters interpolated to the point: what the spec's sign width 0.75 h is written in).
RDLS_BACKGROUND_FACTOR = 0.01
#: where the diffusion acts: |phi_s| > 2 eps with eps = 0.75 h (the sign's width in the spec)
RDLS_BEYOND = "1.5*h"


def without_flow(doc):
    """The same spec with the flow sub-problem left out of the discretization: the split classifies every sub-problem (the flow's
    sympy takes a minute), and the scalar ones do not read it (it is only the `via` of their velocity)."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    entry["subproblems"] = [s for s in entry["subproblems"] if s["name"] != "flow"]
    return doc


def exact_cut_cells(doc):
    """RDLS's sign with proteus's `useExact` (RDLS.h: the Heaviside H of equivalent polynomials, exact on the cut elements, the sharp
    +-1 on the others), as ymf states it (the C19 row E word): `regularize: {sign: {by: exact_cut_cells}}` on the redistancing. The
    sign of the read level set `phi_s` becomes the per-point field `H_phi_s` (`sign = 2 H - 1`, a function of the element's nodal level
    set: the driver computes it, module `rdls_sign`); the width is kept (the background diffusion's band is written in it)."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == "rdls")
    rule = dict(sub["regularize"]["sign"], by="exact_cut_cells")
    sub["regularize"] = dict(sub["regularize"], sign=rule)
    return doc


def driver_porosity(doc, subproblems=("vof",)):
    """The porous spec with the porosity `theta` read `via: driver` (the C19 row E word): proteus's `q_porosity`, an array the flow model fills
    (and `ebqe_porosity_ext` on the faces), in place of the formula of x the porous spec writes. VOF: m = theta chi_h, f = theta v
    chi_h; MCorr: r = theta (H_eps(phi + u) - H_vof), the diffusion unscaled."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    for sub in entry["subproblems"]:
        if sub["name"] in subproblems:
            sub.setdefault("lags", {})["\u03b8"] = {"via": "driver", "at": "current_step"}
    return doc


def solid_indicator(doc):
    """MCorr with a solid in the domain (C19 close-out, item a): proteus's MCorr.h multiplies the reaction and the diffusion by the cut-cell
    Heaviside H_s of the solid level set (`gf_s.H(0, phi_solid)`, a function of the element's nodal phi_s: the moment fit, sharp 0/1 off the cut
    elements). The spec states it as a coefficient `Hs` (a driver read, as the porosity) that multiplies both: `Hs theta (H(phi + phic) - chi_h)
    - div(Hs eps_d grad phic) = 0`; the driver computes Hs per point (module `mcorr_solid_case`). Nothing but the equation's text and the read is
    added to the spec."""
    doc = copy.deepcopy(doc)
    doc["model"]["strong_form"]["coefficients"]["Hs"] = {"formula": "1", "units": "1"}
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == "mcorr")
    sub["equation"] = "Hs \u03b8 (heaviside(\u03c6 + \u03c6c) \u2212 \u03c7h) \u2212 \u2207\u00b7(Hs \u03b5d \u2207\u03c6c) = 0"
    sub.setdefault("lags", {})["Hs"] = {"via": "driver", "at": "current_step"}
    return doc


def exact_iterate(doc):
    """The mcorr sub-problem with proteus's `useExact` (MCorr.h: the Heaviside of the ITERATE phi + u is the cut-cell Heaviside H of
    equivalent polynomials of the element's nodal phi + u, exact on the cut elements, the sharp 0 / 1 on the others; the Jacobian's
    reaction coefficient is its analytic route, `dr = D / max(|grad(phi + u)|, 1e-12)` with D the surface Dirac of the same fit:
    proteus's `exactJacobian` 'auto' when the quadrature is exact to degree nP + 2 = 4, which the deck's useExact rule (order 6) is).

    ymf states it (C42 round 10, item a): `regularize: {heaviside: {by: exact_cut_cells}}` on the sub-problem, whose argument phi + phic
    adds the unknown to the fields; the split reads two per-point fields via the driver, `H_phi_phic` and the surface Dirac `D_phi_phic`
    (module `mcorr_exact`: proteus's equivalent_polynomials on phi + u), with r = theta (H - chi_h) and dr = theta D by the chain rule.
    Nothing is edited after the split (this function used to write r, dr, Hx, Dx and the reads by hand)."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == "mcorr")
    sub["regularize"] = {"heaviside": {"by": "exact_cut_cells"}}
    return doc


def rdls_proteus(doc, factor=RDLS_BACKGROUND_FACTOR):
    """The rdls sub-problem with proteus's background diffusion (C42 round 10, item b): `stabilization: {background_diffusion: {factor,
    of, beyond}}`, a viscosity factor h_e where |phi_s| > 2 eps (the sign's width is eps = epsFact h: `beyond` is twice it). The split
    writes the coefficient and the second mesh symbol h_e; nothing is edited after it."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == "rdls")
    stab = dict(sub.get("stabilization") or entry.get("stabilization"))
    stab["background_diffusion"] = {"factor": factor, "of": "\u03c6s", "beyond": RDLS_BEYOND}
    sub["stabilization"] = stab
    return doc


def without_shock_capturing(doc, subproblem):
    """The spec's sub-problem with `shock_capturing: none` (nu = 0), so that the Jacobian of a nonlinear Hamiltonian can be checked
    against finite differences of the residual: the viscosity is not differentiated by the template (it is lagged, or proteus's)."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
    sub = next(s for s in entry["subproblems"] if s["name"] == subproblem)
    stab = dict(sub.get("stabilization") or entry.get("stabilization") or {"method": "SUPG", "tau": "metric"})
    stab["shock_capturing"] = "none"
    sub["stabilization"] = stab
    return doc


#: the two inertia forms as weak forms of the model (ymf's tests/fixtures/proteus_dispatch_0_2/two_phase_level_set.ymf): a
#: discretization names one by `from_weak_form` and ymf's validation wants the label to exist
WEAK_FORMS = [
    {"label": "conservative_inertia", "provenance": "human_specified",
     "derivation": "momentum as written; viscous and pressure terms integrated by parts",
     "solution_spaces": {"trial": "H1(Ω)^d × L2(Ω) × H1(Ω)", "test": "H1(Ω)^d × L2(Ω) × H1(Ω)"},
     "bilinear": "free text until weak forms are parsed", "linear": "free text"},
    {"label": "nonconservative_inertia", "provenance": "human_specified",
     "derivation": "ρ(∂v/∂t + v·∇v) in place of ∂(ρv)/∂t + ∇·(ρ v⊗v), using ∇·v = 0 and the interface equation",
     "solution_spaces": {"trial": "H1(Ω)^d × L2(Ω) × H1(Ω)", "test": "H1(Ω)^d × L2(Ω) × H1(Ω)"},
     "bilinear": "free text until weak forms are parsed", "linear": "free text"}]


def flow_variant(doc, inertia=None, proteus_viscosity=False, subgrid_lagged=None, shock_lagged=None, weak_form=None, penalty=None):
    """The dam break's flow sub-problem as written (conservative inertia, mu = rho_w nu_w (1-chi) + rho_a nu_a chi), or with what
    proteus's RANS2P does and the spec as written does not state: the inertia form by `from_weak_form`, the viscosity mixing
    mu = rho nu with nu = nu_w (1-chi) + nu_a chi (proteus mixes the kinematic viscosity and multiplies by the mixed density), and
    the lags (proteus aliases the subgrid velocity and the shock-capturing viscosity to the current iterate until each switches to
    lagging, independently: the four combinations are four variants). `weak_form` and `penalty` restate the weak Dirichlet conditions'
    `form` (symmetric | nonsymmetric | incomplete) and `penalty`, which the generated faces read."""
    doc = copy.deepcopy(doc)
    if weak_form or penalty:
        for conditions in doc["model"]["strong_form"]["condition_sets"].values():
            for bc in conditions:
                if bc.get("imposed") == "weak":
                    if weak_form:
                        bc["form"] = weak_form
                    if penalty:
                        bc["penalty"] = penalty
    if inertia:
        doc["model"]["weak_forms"] = copy.deepcopy(WEAK_FORMS)
        next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)["from_weak_form"] = inertia
    if proteus_viscosity:
        doc["model"]["strong_form"]["coefficients"]["μ"]["formula"] = "ρ (νw (1 − χ) + νa χ)"
    if subgrid_lagged is not None:
        entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
        sub = next(s for s in entry["subproblems"] if s["name"] == "flow")
        sub["stabilization"] = dict(sub["stabilization"], lagged=subgrid_lagged)
    if shock_lagged is not None:
        entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISCRETIZATION)
        sub = next(s for s in entry["subproblems"] if s["name"] == "flow")
        stab = dict(sub["stabilization"])
        stab["shock_capturing"] = dict(stab["shock_capturing"], lagged=shock_lagged)
        sub["stabilization"] = stab
    return doc


#: name -> (kernel, flow_variant arguments)
FLOWS = {"flow_nc": ("FlowNC", dict(inertia="nonconservative_inertia")),
         "flow_proteus": ("FlowProteus", dict(inertia="nonconservative_inertia", proteus_viscosity=True)),
         "flow_unlagged": ("FlowUnlagged", dict(inertia="nonconservative_inertia", proteus_viscosity=True, subgrid_lagged=False)),
         "flow_alias": ("FlowAlias", dict(inertia="nonconservative_inertia", proteus_viscosity=True, subgrid_lagged=False, shock_lagged=False)),
         "flow_sc_alias": ("FlowScAlias", dict(inertia="nonconservative_inertia", proteus_viscosity=True, shock_lagged=False)),
         # the weak Dirichlet words the generated faces read: the adjoint sign (nonsymmetric -1, incomplete 0) and a stated penalty
         "flow_nonsym": ("FlowNonsym", dict(inertia="nonconservative_inertia", proteus_viscosity=True, weak_form="nonsymmetric")),
         "flow_incomplete": ("FlowIncomplete", dict(inertia="nonconservative_inertia", proteus_viscosity=True, weak_form="incomplete", penalty=10.0))}


def write_flows(base, dims=(2,)):
    for dim in dims:
        for name, (kernel, kw) in FLOWS.items():
            if dim == 3 and name in ("flow_nonsym", "flow_incomplete"):
                continue                       # the boundary words are dimension-free: checked in 2D
            doc = redimension(flow_variant(base, **kw), dim)
            split = split_problem(doc, DISCRETIZATION)
            sub = next(s for s in split["subproblems"] if s["name"] == "flow")
            write("%s_%dd" % (name, dim), kernel_input(split, sub, kernel, inertia=kw.get("inertia")))


#: the porous flow (C19 close-out, RANS2P porosity): the flow variants of FLOWS on the porous spec with the porosity read `via: driver` (proteus's
#: q_porosity, as the porous VOF and MCorr read it): the 2D lag variants the engine picks from (engine_kernel.lags) and the 3D one
POROUS_FLOWS = {"porous_flow_proteus": ("PorousFlowProteus", "flow_proteus", (2, 3)), "porous_flow_unlagged": ("PorousFlowUnlagged", "flow_unlagged", (2,)),
                "porous_flow_alias": ("PorousFlowAlias", "flow_alias", (2,)), "porous_flow_sc_alias": ("PorousFlowScAlias", "flow_sc_alias", (2,))}
#: (the `_gz_3d` writes of every variant: vertical_z, below; the 3D variants of the other lag states exist only in that form)


def write_porous_flows(porous, vertical_z=False):
    """vertical_z: the 3D deck's gravity (0, 0, -g): the kernels of every lag variant in 3D, named <kernel>Gz and written to <name>_gz_3d."""
    base = driver_porosity(porous, ("flow",))
    for name, (kernel, plain, dims) in POROUS_FLOWS.items():
        kw = FLOWS[plain][1]
        for dim in ((3,) if vertical_z else dims):
            split = split_problem(redimension(flow_variant(base, **kw), dim, vertical_z=vertical_z), DISCRETIZATION)
            sub = next(s for s in split["subproblems"] if s["name"] == "flow")
            write("%s_%s%dd" % (name, "gz_" if vertical_z else "", dim), kernel_input(split, sub, kernel + ("Gz" if vertical_z else ""),
                                                                                       inertia=kw.get("inertia")))


def main(fixtures, only=None):
    base = load_ymf(os.path.join(fixtures, SPECS[0][0]))
    for name, equation in CONSTRUCTED.items():
        for suffix, lagged in (("", None), ("_lagged", "previous_iterate"), ("_step", "previous_step")):
            split = split_problem(constructed(base, equation, lagged), DISCRETIZATION)
            sub = next(s for s in split["subproblems"] if s["name"] == "ncls")
            write("%s%s_2d" % (name, suffix), kernel_input(split, sub, (name + suffix).title().replace("_", "")))
    for name, equation in SLOTS.items():
        split = split_problem(constructed(base, equation), DISCRETIZATION)
        sub = next(s for s in split["subproblems"] if s["name"] == "ncls")
        write("%s_2d" % name, kernel_input(split, sub, name.title()))
    for name in ("vof", "ncls"):
        for dim in (2, 3):                     # row E: the 3D run's start-up calls (the shock-capturing viscosity not lagged yet)
            split = split_problem(shock_unlagged(redimension(base, dim), name), DISCRETIZATION)
            assert split["dim"] == dim
            write("%s_unlagged_%dd" % (name, dim), kernel_input(split, next(s for s in split["subproblems"] if s["name"] == name), name.title() + "Unlagged"))
    # the scalar SUPG lag: tau from the previous time level's advective velocity, with the shock-capturing lag as stated and not lagged
    for name in ("vof", "ncls"):
        for suffix, make in (("_sglag", lambda d, n: d), ("_unlagged_sglag", shock_unlagged)):
            split = split_problem(subgrid_lagged(make(base, name), name), DISCRETIZATION)
            write("%s%s_2d" % (name, suffix), kernel_input(split, next(s for s in split["subproblems"] if s["name"] == name),
                                                           name.title() + suffix.title().replace("_", "")))
    split = split_problem(rdls_proteus(subgrid_lagged(base, "rdls")), DISCRETIZATION)
    write("rdls_proteus_sglag_2d", kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "rdls"), "RdlsProteusSglag"))
    # RDLS with useExact: ymf's `exact_cut_cells` sign (a per-point input H_phi_s, exact on the cut elements)
    for suffix, make in (("", lambda d: d), ("_sglag", lambda d: subgrid_lagged(d, "rdls"))):
        split = split_problem(without_flow(rdls_proteus(make(exact_cut_cells(base)))), DISCRETIZATION)
        write("rdls_proteus_exact%s_2d" % suffix,
              kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "rdls"), "RdlsProteusExact" + suffix.title().replace("_", "")))
    # the porosity a per-point input of the driver (ymf's `via: driver`): MCorr's reaction, and VOF's mass and flux, with the lags as stated
    porous = driver_porosity(load_ymf(os.path.join(fixtures, SPECS[1][0])), ("vof", "mcorr"))
    split = split_problem(without_flow(porous), DISCRETIZATION)
    write("mcorr_theta_2d", kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "mcorr"), "MCorrTheta"))
    for suffix, make in (("", lambda d, n: d), ("_unlagged", shock_unlagged), ("_sglag", subgrid_lagged),
                         ("_unlagged_sglag", lambda d, n: subgrid_lagged(shock_unlagged(d, n), n))):
        split = split_problem(without_flow(make(porous, "vof")), DISCRETIZATION)
        write("vof_theta%s_2d" % suffix, kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "vof"),
                                                       "VofTheta" + suffix.title().replace("_", "")))
    # row E (wave 12-11): MCorr with useExact, without and with the porosity, 2D and 3D (the per-point inputs Hx, Dx: module `mcorr_exact`);
    # and the 3D porosity inputs: the porosity a per-point input of the driver in VOF (the lags as stated) and MCorr
    porous3 = driver_porosity(load_ymf(os.path.join(fixtures, SPECS[1][0])), ("vof", "mcorr"))
    for dim in (2, 3):
        for porous_flag, source, tag in ((False, base, ""), (True, porous3, "Theta")):
            split = split_problem(without_flow(exact_iterate(redimension(source, dim))), DISCRETIZATION)
            sub = next(s for s in split["subproblems"] if s["name"] == "mcorr")
            name = "mcorr_theta_exact" if porous_flag else "mcorr_exact"
            write("%s_%dd" % (name, dim), kernel_input(split, sub, "MCorr" + tag + "Exact"))
    for dim in (2, 3):                      # C19 close-out (a): MCorr with the solid's H_s a per-point input, with the porosity (theta = 1 is allowed)
        split = split_problem(without_flow(redimension(solid_indicator(porous3), dim)), DISCRETIZATION)
        write("mcorr_theta_solid_%dd" % dim, kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "mcorr"), "MCorrThetaSolid"))
    split = split_problem(without_flow(redimension(porous3, 3)), DISCRETIZATION)
    write("mcorr_theta_3d", kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "mcorr"), "MCorrTheta"))
    # the 3D deck's calls: shock capturing lagged / not yet, and with tau's subgrid lag (`_sglag`: C19 close-out, the 3D variants of the 2D four)
    for suffix, make in (("", lambda d, n: d), ("_unlagged", shock_unlagged), ("_sglag", subgrid_lagged),
                         ("_unlagged_sglag", lambda d, n: subgrid_lagged(shock_unlagged(d, n), n))):
        split = split_problem(without_flow(redimension(make(porous3, "vof"), 3)), DISCRETIZATION)
        write("vof_theta%s_3d" % suffix, kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "vof"),
                                                       "VofTheta" + suffix.title().replace("_", "")))
    # row E: the same four RDLS variants in 3D (rdls_sign has 3D; the spec's redistancing is dimension-free)
    for suffix, make in (("", lambda d: d), ("_sglag", lambda d: subgrid_lagged(d, "rdls")),
                         ("_exact", exact_cut_cells), ("_exact_sglag", lambda d: subgrid_lagged(exact_cut_cells(d), "rdls"))):
        split = split_problem(without_flow(rdls_proteus(redimension(make(base), 3))), DISCRETIZATION)
        assert split["dim"] == 3
        write("rdls_proteus%s_3d" % suffix,
              kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "rdls"), "RdlsProteus" + suffix.title().replace("_", "")))
    split = split_problem(without_shock_capturing(base, "rdls"), DISCRETIZATION)
    write("rdls_nosc_2d", kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "rdls"), "RdlsNosc"))
    split = split_problem(rdls_proteus(base), DISCRETIZATION)
    write("rdls_proteus_2d", kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "rdls"), "RdlsProteus"))
    if only == "variants":
        return
    write_flows(base, (2, 3))
    # the 3D deck's gravity is along z (damBreakLevelSet3D): the 3D RANS2P fixture's functor (rans2p3d_test.py)
    split = split_problem(redimension(flow_variant(base, **FLOWS["flow_proteus"][1]), 3, vertical_z=True), DISCRETIZATION)
    write("flow_proteus_gz_3d", kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "flow"), "FlowProteusGz",
                                              inertia="nonconservative_inertia"))
    # the 3D deck's lag variants (the first steps of a run), plain and porous, with the same gravity (engine_rans2p.py picks among them)
    for name, kw in ((n, FLOWS[n][1]) for n in ("flow_unlagged", "flow_alias", "flow_sc_alias")):
        split = split_problem(redimension(flow_variant(base, **kw), 3, vertical_z=True), DISCRETIZATION)
        write("%s_gz_3d" % name, kernel_input(split, next(s for s in split["subproblems"] if s["name"] == "flow"), FLOWS[name][0] + "Gz",
                                              inertia="nonconservative_inertia"))
    write_porous_flows(load_ymf(os.path.join(fixtures, SPECS[1][0])))
    write_porous_flows(load_ymf(os.path.join(fixtures, SPECS[1][0])), vertical_z=True)
    for name, prefix, dims in SPECS:
        doc = load_ymf(os.path.join(fixtures, name))
        for dim in dims:
            split = split_problem(redimension(doc, dim), DISCRETIZATION)
            assert split["dim"] == dim
            for sub in split["subproblems"]:
                if sub["name"] == "flow" and dim == 3 and not prefix:
                    continue                   # the 3D flow variants are write_flows'; the as-written flow is checked in 2D
                spec = kernel_input(split, sub, prefix + sub["name"].upper())
                if spec is not None and not (prefix and len(spec["adr"]["equations"]) > 1):   # the vector problem is kept once, unprefixed
                    write("%s%s_%dd" % (prefix.lower() + "_" if prefix else "", sub["name"], dim), spec)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
