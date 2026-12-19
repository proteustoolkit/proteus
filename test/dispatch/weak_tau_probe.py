#!/usr/bin/env python
"""The tau a dispatched kernel uses, next to the tau its recorded weak form gives (C51 round 2); run by
test_dispatch_weak.py in a process of its own.

The spec (dambreak_short.ymf, level_set_five: RANS2P, VOF, NCLS, RDLS, MCorr) is run for its three output intervals
through the deck machinery (proteus.DispatchRun), and the models are then probed in place. The mprans kernels compute
tau inside their residual loop and keep neither tau nor its inputs, so each family is read the way it can be:

* VOF, NCLS: the element residual of a test function is ``∫ m_t w + ... + τ R (a·∇w)``, and ``R`` contains ``m_t``,
  so two residual evaluations that differ only in the old time level (hence in ``m_t``, by ``Δm_t``) differ at a
  node that only one element touches by ``|K| Δm_t (1/3 + τ a·∇φ_i)``: tau is what is left after the Galerkin part
  (the advective velocity a is the one the probe sets; the shock-capturing viscosity enters from its stored last
  value and cancels in the difference).
* RANS2P: the kernel stores ``numerical_viscosity = ν_sc,last + τ_v |a*|²`` at every quadrature point, so tau_v is
  read from it where the density is one phase's (far from the interface), with the lagged or the current velocity
  (``--lag`` says which was requested) and the rest of the formula from the model's arrays.
* RDLS: the pseudo-time term is the model's own (a dm_t of 1/Δτ), probed like VOF with its dH.

Prints one JSON object: ``{family: {"kernel": [...], "recorded": [...], "discriminates": ...}}``.
"""
import json
import os
import sys
import tempfile

import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.join(HERE, "dambreak_short.ymf")


def _outdir(prefix):
    """The directory of a run: ``WEAK_PROBE_DIR`` when the caller sets it (every rank of an mpiexec run must share one), else a
    fresh temporary one."""
    return os.environ.get("WEAK_PROBE_DIR") or tempfile.mkdtemp(prefix=prefix)


def run_deck(outdir, spec=SPEC, discretization="level_set_five", edit=None):
    from proteus import DispatchRun, Profiling, runtime
    from proteus.Dispatch import dispatch
    from ymf.closure import load
    from ymf.symbolic.split import split_problem
    comm = runtime.start()
    Profiling.logLevel = 1
    Profiling.verbose = False
    doc, _, _ = load(spec)
    if edit is not None:
        edit(doc)
    found = dispatch(doc, discretization)
    split = split_problem(doc, discretization)
    os.chdir(outdir)
    with DispatchRun.petsc_options_restored():
        realized = DispatchRun.realize(doc, found, split, {"h": 0.2576}, "weak_tau", outdir, comm.size())
        ns = DispatchRun.run(realized, "weak_tau", runtime.RunOptions(dataDir=outdir))
    return doc, found, ns


def _level(ns, index):
    return ns.modelList[index].levelModelList[-1]


def _lone_elements(m, forbidden_y):
    """``[(element, local node)]`` of the mesh nodes that exactly one element touches and that sit on no Dirichlet
    face (``forbidden_y``: the y of the atmosphere)."""
    mesh = m.mesh
    count = numpy.bincount(mesh.elementNodesArray.ravel(), minlength=mesh.nNodes_global)
    out = []
    for e, nodes in enumerate(mesh.elementNodesArray):
        if any(abs(mesh.nodeArray[n, 1] - forbidden_y) < 1e-9 for n in nodes):
            continue
        for local, n in enumerate(nodes):
            if count[n] == 1:
                out.append((e, local))
    return out


def _grad_phi(xs):
    """Gradients of the three P1 basis functions on a triangle with vertices ``xs`` (3 x 2), and its area."""
    a = numpy.array([[1.0, xs[0][0], xs[0][1]], [1.0, xs[1][0], xs[1][1]], [1.0, xs[2][0], xs[2][1]]])
    coefficients = numpy.linalg.inv(a)           # column i: phi_i = c0 + c1 x + c2 y
    return coefficients[1:, :].T, 0.5 * abs(numpy.linalg.det(a))


def _metric(jac_inv):
    return jac_inv.T @ jac_inv


def _element_metric(m, e):
    """G = J⁻ᵀ J⁻¹ of element ``e``'s reference map, from its vertices (the kernels build it from the same
    mesh nodes, in the element's own vertex order)."""
    xs = m.mesh.nodeArray[m.mesh.elementNodesArray[e], :2]
    jacobian = numpy.array([xs[1] - xs[0], xs[2] - xs[0]]).T
    return _metric(numpy.linalg.inv(jacobian))


def element_taus(m, record, a_of, dm_t_of, forbidden_y, count=40):
    """Kernel tau of ``count`` elements no Dirichlet face touches, against the recorded formula's, ``[(kernel,
    recorded)]``. The state is a linear field (so every element has the same gradient and R = m_t + ...); the old
    time level is lowered by ``dt/2`` on one element's quadrature points at a time, which raises that element's m_t by
    1/2 and nothing else: its three test functions' residuals change by ``|K| (1/2)(1/3 + τ a·∇φ_i)``, from which
    tau follows by least squares over the three (a the advective velocity of the equation, read after the baseline
    residual call)."""
    from proteus import DispatchWeak
    m.shockCapturing.shockCapturingFactor = 0.0
    xy = m.mesh.nodeArray[:, :2]
    m.u[0].dof[:] = 0.7 * xy[:, 0] - 0.2 * xy[:, 1] + 0.3
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    r = numpy.zeros(m.dim)
    m.getResidual(free, r)
    mq = m.q[("m", 0)].copy()
    dt = m.timeIntegration.dt
    m.timeIntegration.m_last[0][:] = mq
    base = numpy.zeros(m.dim)
    m.getResidual(free, base)
    l2g = m.u[0].femSpace.dofMap.l2g
    out = []
    elements = [e for e, nodes in enumerate(m.mesh.elementNodesArray)
                if not any(abs(m.mesh.nodeArray[n, 1] - forbidden_y) < 1e-9 for n in nodes)]
    step = max(1, len(elements) // count)
    for e in elements[::step][:count]:
        m.timeIntegration.m_last[0][:] = mq
        m.timeIntegration.m_last[0][e, :] -= dt * 0.5
        r = numpy.zeros(m.dim)
        m.getResidual(free, r)
        grads, area = _grad_phi(xy[m.mesh.elementNodesArray[e]])
        a = numpy.array(a_of(m, e))
        slopes = grads @ a
        rows = [m.offset[0] + m.stride[0] * l2g[e, i] for i in range(3)]
        ratios = numpy.array([(r[row] - base[row]) / (0.5 * area) - 1.0 / 3.0 for row in rows])
        tau_kernel = float(ratios @ slopes / (slopes @ slopes))
        residual_of_fit = float(numpy.abs(ratios - tau_kernel * slopes).max())
        values = dict(record["constants"])
        g = _element_metric(m, e)
        values.update(A0=dm_t_of(m, e), vGv=float(a @ g @ a), nrm_a=float(numpy.linalg.norm(a)),
                      h=float(m.mesh.elementDiametersArray[e]))
        out.append((tau_kernel, DispatchWeak.evaluate(record["tau_formulas"]["tau"], **values), residual_of_fit))
    m.timeIntegration.m_last[0][:] = mq
    return out


def probe_shock_capturing(m, record, velocity, forbidden_y, mt0=0.5, dh=False):
    """The shock-capturing viscosity the kernel stored at the quadrature points of the elements no Dirichlet face
    touches, in the linear state of :func:`probe_scalar`, against the recorded formula: ``[(kernel, recorded)]``.
    R = m_t + a·∇u, with m_t = ``mt0`` and a the probe's velocity (``dh``: RDLS's dH, read from the model)."""
    from proteus import DispatchWeak
    block = record["shock_capturing"]
    m.shockCapturing.shockCapturingFactor = block["factor"]
    xy = m.mesh.nodeArray[:, :2]
    grad = numpy.array([0.7, -0.2])
    m.u[0].dof[:] = grad[0] * xy[:, 0] + grad[1] * xy[:, 1] + 0.3
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    r = numpy.zeros(m.dim)
    m.getResidual(free, r)
    dt = m.timeIntegration.dt
    m.timeIntegration.m_last[0][:] = m.q[("m", 0)] - dt * mt0
    m.getResidual(free, r)
    numdiff = m.shockCapturing.numDiff[0]
    out = []
    for e, nodes in enumerate(m.mesh.elementNodesArray):
        if any(abs(m.mesh.nodeArray[n, 1] - forbidden_y) < 1e-9 for n in nodes):
            continue
        a = m.q[("dH", 0, 0)][e, 0] if dh else numpy.array(velocity)
        residual = mt0 + float(a @ grad) if not dh else None
        if dh:
            continue                       # RDLS's R needs its Hamiltonian: not probed
        g = _element_metric(m, e)
        values = dict(record["constants"])
        values.update(R=residual, gGg=float(grad @ g @ grad), GdG=float((g * g).sum()), grad_u2=float(grad @ grad),
                      h=float(m.mesh.elementDiametersArray[e]))
        out.append((float(numdiff[e, 0]), DispatchWeak.evaluate(record["tau_formulas"]["nu_sc"], **values)))
    return out


def probe_vof_like(m, record, velocity):
    flow = m.coefficients.q_v          # the flow model's velocity at the quadrature points, shared
    saved = flow.copy()
    flow[...] = velocity
    try:
        return element_taus(m, record, lambda mm, e: velocity, lambda mm, e: float(mm.timeIntegration.alpha_bdf), 1.8)
    finally:
        flow[...] = saved


def probe_vof_like_shock_capturing(m, record, velocity):
    flow = m.coefficients.q_v
    saved = flow.copy()
    flow[...] = velocity
    try:
        return probe_shock_capturing(m, record, velocity, 1.8)
    finally:
        flow[...] = saved


def probe_rdls_shock_capturing(m, record):
    """RDLS's shock-capturing viscosity in a linear state, at the quadrature points where the regularized sign is ±1
    (the transported level set farther from zero than 1): the kernel's ``q_numDiff_u`` against the recorded formula.
    (RDLS has no time term here, so its tau cannot be probed through m_t as the transport models' is: the report says so.)"""
    from proteus import DispatchWeak
    block = record["shock_capturing"]
    m.shockCapturing.shockCapturingFactor = block["factor"]
    xy = m.mesh.nodeArray[:, :2]
    grad = numpy.array([0.7, -0.2])
    m.u[0].dof[:] = grad[0] * xy[:, 0] + grad[1] * xy[:, 1] + 0.3
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    r = numpy.zeros(m.dim)
    m.getResidual(free, r)
    numdiff = m.shockCapturing.numDiff[0]
    u0 = m.coefficients.q_u0
    out = []
    for e in range(m.mesh.nElements_global):
        g = _element_metric(m, e)
        norm = float(numpy.linalg.norm(grad))
        for k in range(numdiff.shape[1]):
            if abs(u0[e, k]) < 1.0:
                continue
            residual = numpy.sign(u0[e, k]) * (norm - 1.0)
            values = dict(record["constants"])
            values.update(R=residual, gGg=float(grad @ g @ grad))
            out.append((float(numdiff[e, k]), DispatchWeak.evaluate(record["tau_formulas"]["nu_sc"], **values)))
    return out


def probe_rans2p(m, record, rho, mu):
    """tau_v from ``numerical_viscosity`` at the quadrature points far enough from the interface to have one
    phase's density: ``(kernel, recorded, |v - v_last|)`` per point."""
    from proteus import DispatchWeak
    r = numpy.zeros(m.dim)
    m.getResidual(_free(m), r)
    nv = m.coefficients.numerical_viscosity
    last = m.shockCapturing.numDiff_last[1]          # RANS2P's: the velocity components share component 1's
    v_sge = m.stabilization.v_last
    v_now = m.q[("velocity", 0)]
    phi = m.coefficients.q_phi
    eps = m.coefficients.epsFact * m.mesh.h
    out = []
    dt_alpha = float(m.timeIntegration.alpha_bdf)
    for e in range(m.mesh.nElements_global):
        for k in range(nv.shape[1]):
            if abs(phi[e, k]) < 2.0 * eps:
                continue
            density = rho[1] if phi[e, k] > 0 else rho[0]
            viscosity = mu[1] if phi[e, k] > 0 else mu[0]
            a = density * v_sge[e, k]
            norm2 = float(a @ a)
            if norm2 < 1e-8:
                continue
            kernel = (nv[e, k] - last[e, k]) / norm2
            g = _element_metric(m, e)
            values = dict(record["constants"])
            values.update(rho=density, mu=viscosity, A0=density * dt_alpha, vGv=float(a @ g @ a),
                          GdG=float((g * g).sum()), trG=float(numpy.trace(g)),
                          nrm_a=float(numpy.sqrt(norm2)), h=float(record["constants"]["hFactor"]
                                                                  * m.mesh.elementDiametersArray[e]))
            out.append((float(kernel), DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values),
                        float(numpy.linalg.norm(v_now[e, k] - v_sge[e, k]))))
    return out


def probe_rans2p_tau_p(m, record, rho, mu, seed=7):
    """tau_p, from the kernel's pressure-stabilizing term alone: with ``PRESSURE_SGE`` 1 and 0 on the same state the
    residuals differ by ``Σ_K ∫K ε τ_p R_c (∂w/∂x_i)`` (the adjoint of the pressure term, ``-ε∇w``, times
    ``-τ_p R_c``), whose strong continuity residual ``R_c = ε ∇·v`` is known for a velocity linear in x and y. The
    lagged velocity of tau (``v_last``) is set to a different random value at every quadrature point, so tau_p varies
    inside an element; the rows compared are those of interior nodes whose elements lie far from the interface
    (``(kernel difference, recorded formula's sum)`` per velocity row, both components)."""
    from proteus import DispatchWeak
    rng = numpy.random.RandomState(seed)
    mesh = m.mesh
    xy = mesh.nodeArray[:, :2]
    c, d = 0.3, 0.2
    m.u[0].dof[:] = 0.0
    m.u[1].dof[:] = c * xy[:, 0] + 0.1
    m.u[2].dof[:] = d * xy[:, 1] - 0.2
    free = _free(m)
    m.stabilization.v_last = rng.uniform(0.2, 1.5, size=m.q[("velocity", 0)].shape)
    saved = m.coefficients.PRESSURE_SGE
    r1, r0 = numpy.zeros(m.dim), numpy.zeros(m.dim)
    try:
        m.coefficients.PRESSURE_SGE = 1.0
        m.getResidual(free, r1)
        m.coefficients.PRESSURE_SGE = 0.0
        m.getResidual(free, r0)
    finally:
        m.coefficients.PRESSURE_SGE = saved
    diff = r1 - r0
    phi = m.coefficients.q_phi
    eps_phi = m.coefficients.epsFact * m.mesh.h
    porosity = getattr(m.coefficients, "q_porosity", None)
    assert porosity is None or numpy.allclose(porosity, 1.0), "the probe's formula has ε = 1"
    dv = m.q["dV"]
    div_v = c + d
    dt_alpha = float(m.timeIntegration.alpha_bdf)
    l2g = m.u[1].femSpace.dofMap.l2g
    predicted = numpy.zeros(m.dim)
    far = numpy.ones(mesh.nNodes_global, dtype=bool)
    taus = []
    for e in range(mesh.nElements_global):
        g = _element_metric(m, e)
        grads, _ = _grad_phi(xy[mesh.elementNodesArray[e]])
        for k in range(dv.shape[1]):
            if abs(phi[e, k]) < 2.0 * eps_phi:
                far[mesh.elementNodesArray[e]] = False
                continue
            density = rho[1] if phi[e, k] > 0 else rho[0]
            viscosity = mu[1] if phi[e, k] > 0 else mu[0]
            a = density * m.stabilization.v_last[e, k]
            values = dict(record["constants"])
            values.update(rho=density, mu=viscosity, A0=density * dt_alpha, vGv=float(a @ g @ a),
                          GdG=float((g * g).sum()), trG=float(numpy.trace(g)),
                          nrm_a=float(numpy.linalg.norm(a)),
                          h=float(record["constants"]["hFactor"] * mesh.elementDiametersArray[e]))
            values["tau_v"] = DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values)
            tau_p = DispatchWeak.evaluate(record["tau_formulas"]["tau_p"], **values)
            taus.append(tau_p)
            for i in range(3):
                node = l2g[e, i]
                for comp in (1, 2):
                    predicted[m.offset[comp] + m.stride[comp] * node] += tau_p * div_v * grads[i, comp - 1] * dv[e, k]
    # rows of interior nodes only (a boundary row is replaced by its Dirichlet condition) all of whose elements are far
    interior = numpy.array([mesh.nodeMaterialTypes[n] == 0 for n in range(mesh.nNodes_global)])
    rows = [m.offset[c_] + m.stride[c_] * n for n in range(mesh.nNodes_global) if far[n] and interior[n]
            for c_ in (1, 2)]
    return [(float(diff[r]), float(predicted[r])) for r in rows], (min(taus), max(taus))


def probe_rans2p_shock_capturing(m, record, rho, g):
    """The shock-capturing viscosity the kernel computes (``q_numDiff_u``, the current residual's, before the lag) in
    a state with ``v = 0``, the time term zeroed and a linear pressure, where the strong momentum residual is
    ``ε ∇p - ρ ε g`` (ε = 1) in the one phase's density: ``(kernel, recorded)`` at the quadrature points far from the
    interface."""
    from proteus import DispatchWeak
    mesh = m.mesh
    xy = mesh.nodeArray[:, :2]
    grad_p = numpy.array([40.0, -25.0])
    m.u[0].dof[:] = grad_p[0] * xy[:, 0] + grad_p[1] * xy[:, 1]
    m.u[1].dof[:] = 0.0
    m.u[2].dof[:] = 0.0
    free = _free(m)
    m.shockCapturing.shockCapturingFactor = record["shock_capturing"]["factor"]
    r = numpy.zeros(m.dim)
    m.getResidual(free, r)
    for comp in (1, 2):
        m.timeIntegration.m_last[comp][:] = m.q[("m", comp)]
    m.getResidual(free, r)
    numdiff = m.q[("numDiff", 1, 1)]
    phi = m.coefficients.q_phi
    eps_phi = m.coefficients.epsFact * m.mesh.h
    out = []
    for e in range(mesh.nElements_global):
        gm = _element_metric(m, e)
        for k in range(numdiff.shape[1]):
            if abs(phi[e, k]) < 2.0 * eps_phi:
                continue
            density = rho[1] if phi[e, k] > 0 else rho[0]
            r_m = grad_p - density * numpy.array(g[:2])
            values = dict(record["constants"])
            values.update(Rv=float(numpy.linalg.norm(r_m)), GdG=float((gm * gm).sum()),
                          h_K=float(mesh.elementDiametersArray[e]))
            out.append((float(numdiff[e, k]), DispatchWeak.evaluate(record["tau_formulas"]["nu_sc"], **values)))
    return out


def _free(m):
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    return free


def _rans3pf_deck(outdir, method, **extra):
    """The projection deck with the flow sub-problem's stabilization set to ``method`` (``SUPG`` or
    ``residual_shock_capturing``), and ``extra`` stabilization words (``tau="element_size"``: ``useMetrics`` 0)."""
    def edit(doc):
        entry = [d for d in doc["solution_paths"]["discretizations"] if d["name"] == "clsvof_projection"][0]
        for sub in entry["subproblems"]:
            if sub["name"] == "flow":
                sub["stabilization"] = dict({"method": method}, **extra)
    return run_deck(outdir, spec=os.path.join(HERE, "dambreak_short_projection.ymf"),
                    discretization="clsvof_projection", edit=edit)


def _rans3pf_state(m, seed):
    """A state where the strong momentum residual is known: zero velocity (so ``v·∇v`` and the time term's
    ``α m`` vanish), the time term's history ``β`` random at every quadrature point, no pressure in the strong residual
    (the dispatch integrates it by parts), ``R_m = ρ ε β - ρ ε g``. Returns ``(R_u, R_v, ρ, ε)`` at the points."""
    rng = numpy.random.RandomState(seed)
    c = m.coefficients
    # the first residual call after a step rewrites the time integrator's beta_bdf (101 off here): evaluate once first
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    m.getResidual(free, numpy.zeros(m.dim))
    for comp in (0, 1):
        m.u[comp].dof[:] = 0.0
    shape = m.q["dV"].shape
    beta_u, beta_v = rng.uniform(-1.0, 1.0, shape), rng.uniform(-1.0, 1.0, shape)
    m.timeIntegration.beta_bdf[0][:] = beta_u
    m.timeIntegration.beta_bdf[1][:] = beta_v
    m.q["dV_last"][:] = m.q["dV"]
    rho, porosity = c.q_rho, c.q_porosity
    assert numpy.allclose(porosity, 1.0), "the probe's formulas have ε = 1"
    g = numpy.array(c.g)
    return rho * porosity * (beta_u - g[0]), rho * porosity * (beta_v - g[1]), rho, porosity


def probe_rans3pf_tau_v(m, record, seed=11):
    """tau_v of RANS3PF's SUPG term: the residual with ``USE_SUPG`` 1 minus the residual with 0 on the same state is
    ``Σ_K ∫K τ_v R_m·(a·∇w)`` with a = ρ ε v* (v* the model's ``velocityStar``, set to a random value at every point), the
    strong residual known (:func:`_rans3pf_state`); ``(kernel, recorded)`` per velocity row of an interior dof."""
    from proteus import DispatchWeak
    mesh = m.mesh
    c = m.coefficients
    r_u, r_v, rho, porosity = _rans3pf_state(m, seed)
    rng = numpy.random.RandomState(seed + 1)
    star = rng.uniform(0.2, 1.5, m.q[("velocityStar", 0)].shape)
    m.q[("velocityStar", 0)][:] = star
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    r1, r0 = numpy.zeros(m.dim), numpy.zeros(m.dim)
    saved = c.USE_SUPG
    try:
        c.USE_SUPG = 1
        m.getResidual(free, r1)
        c.USE_SUPG = 0
        m.getResidual(free, r0)
    finally:
        c.USE_SUPG = saved
    diff = r1 - r0
    space = m.u[0].femSpace
    l2g = space.dofMap.l2g
    ref = space.grad_psi                       # [point, dof, ref direction]
    dv, alpha = m.q["dV"], float(m.timeIntegration.alpha_bdf)
    # the kernel's mu is the blend rho_0 nu_0 (1 - H) + rho_1 nu_1 H of the two phases' dynamic viscosities, which is not
    # q_rho q_nu (the blends of rho and of nu) at a point where H is between 0 and 1; H is read back from q_rho
    h_mix = (rho - c.rho_0) / (c.rho_1 - c.rho_0)
    mu_q = c.rho_0 * c.nu_0 * (1.0 - h_mix) + c.rho_1 * c.nu_1 * h_mix
    predicted = numpy.zeros(m.dim)
    for e in range(mesh.nElements_global):
        xs = mesh.nodeArray[mesh.elementNodesArray[e], :2]
        jac_inv = numpy.linalg.inv(numpy.array([xs[1] - xs[0], xs[2] - xs[0]]).T)
        g = _element_metric(m, e)
        for k in range(dv.shape[1]):
            a = rho[e, k] * porosity[e, k] * star[e, k, :2]
            values = dict(record["constants"])
            values.update(A0=rho[e, k] * porosity[e, k] * alpha, vGv=float(a @ g @ a), GdG=float((g * g).sum()),
                          nrm_a=float(numpy.linalg.norm(a)), mu=float(mu_q[e, k]),
                          h=float(record["constants"]["hFactor"] * mesh.elementDiametersArray[e]))
            tau = DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values)
            for i in range(l2g.shape[1]):
                grad = jac_inv.T @ ref[k, i]
                for comp, resid in ((0, r_u), (1, r_v)):
                    predicted[m.offset[comp] + m.stride[comp] * l2g[e, i]] += tau * resid[e, k] * float(a @ grad) * dv[e, k]
    # the rows of Dirichlet dofs are replaced by the condition (the same in both residuals): leave them out
    fixed = set()
    for key, conditions in m.dirichletConditionsForceDOF.items():
        fixed |= {m.offset[key] + m.stride[key] * d for d in conditions.DOFBoundaryConditionsDict}
    rows = [r for r in range(m.dim) if r not in fixed]
    return [(float(diff[r]), float(predicted[r])) for r in rows], len(fixed)


def probe_rans3pf_terms(m, record, seed=19, nu=(1.0, 1.5)):
    """RANS3PF's SUPG term where the velocity is not zero (the first probe has ``v = 0``):
    the residual with ``USE_SUPG`` 1 minus with 0 is ``Σ_K ∫K τ_v R_m·(a·∇w) dx``, a = ρ ε v* (v* random at every point), in a
    state with a velocity and a pressure linear in x and y and a random time history, so that
    ``R_m = ρ ε (α v + β) + ρ ε (v*·∇)v - ρ ε g`` (the pressure gradient is not in it: the dispatch integrates the pressure
    term by parts; the pressure is not an unknown of this model). The viscosities are raised in the second variant (``nu``)
    so that tau's diffusive part is not negligible. Per variant, ``[(kernel, recorded, recorded with μ scaled by ε twice)]``
    over the velocity rows of owned dofs that are not Dirichlet."""
    from proteus import DispatchWeak
    rng = numpy.random.RandomState(seed)
    mesh, c = m.mesh, m.coefficients
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    m.getResidual(free, numpy.zeros(m.dim))              # the first call after a step rewrites the history
    a_u, a_v = numpy.array([0.3, 0.2, -0.1]), numpy.array([-0.2, 0.15, 0.25])
    grads_v = (a_u[1:], a_v[1:])
    g = numpy.array(c.g)[:2]
    shape = m.q["dV"].shape
    beta = (rng.uniform(-1.0, 1.0, shape), rng.uniform(-1.0, 1.0, shape))
    star = rng.uniform(0.2, 1.5, m.q[("velocityStar", 0)].shape)
    space = m.u[0].femSpace
    l2g, ref = space.dofMap.l2g, space.grad_psi
    # P2 velocity: the dofs are the values at the interpolation points (of every element a dof is in)
    points = numpy.zeros((space.dofMap.nDOF, 2))
    for e in range(mesh.nElements_global):
        points[l2g[e]] = space.interpolationPoints[e, :, :2]
    m.u[0].dof[:] = a_u[0] + a_u[1] * points[:, 0] + a_u[2] * points[:, 1]
    m.u[1].dof[:] = a_v[0] + a_v[1] * points[:, 0] + a_v[2] * points[:, 1]
    m.q[("velocityStar", 0)][:] = star
    m.timeIntegration.beta_bdf[0][:] = beta[0]
    m.timeIntegration.beta_bdf[1][:] = beta[1]
    m.q["dV_last"][:] = m.q["dV"]
    m.setFreeDOF(free)
    dv, alpha = m.q["dV"], float(m.timeIntegration.alpha_bdf)
    fixed = set()
    for key, conditions in m.dirichletConditionsForceDOF.items():
        fixed |= {m.offset[key] + m.stride[key] * d for d in conditions.DOFBoundaryConditionsDict}
    dof_map = space.dofMap
    owned = getattr(dof_map, "nDOF_subdomain", dof_map.nDOF)
    if hasattr(dof_map, "dof_offsets_subdomain_owned"):
        from proteus import Comm
        rank = Comm.get().rank()
        owned = dof_map.dof_offsets_subdomain_owned[rank + 1] - dof_map.dof_offsets_subdomain_owned[rank]
    rows = [m.offset[comp] + m.stride[comp] * n for n in range(dof_map.nDOF) if n < owned for comp in (0, 1)
            if m.offset[comp] + m.stride[comp] * n not in fixed]
    nu_saved = (c.nu_0, c.nu_1)
    out = {}
    # ε != 1 (``porosity``) is not probed here: the kernel's porosity is 1 - q_vos, and a solid fraction brings in the
    # sediment closure's drag (S = (1 - ε) β (v - v_s), β from SedClosure.h's betaCoeff, which enters R_m and A0), a term the
    # record states in words and that this probe cannot evaluate without that closure
    for variant, eps_values, viscosity in (("v_nonzero", (1.0,), None), ("v_nonzero_viscous", (1.0,), nu)):
        c.nu_0, c.nu_1 = viscosity or nu_saved
        eps_e = numpy.array([eps_values[e % len(eps_values)] for e in range(mesh.nElements_global)])
        c.q_vos[:] = (1.0 - eps_e)[:, None]                 # the kernel's porosity is 1 - the solid volume fraction
        r1, r0 = numpy.zeros(m.dim), numpy.zeros(m.dim)
        saved = c.USE_SUPG
        try:
            c.USE_SUPG = 1
            m.getResidual(free, r1)
            c.USE_SUPG = 0
            m.getResidual(free, r0)
        finally:
            c.USE_SUPG = saved
        diff = r1 - r0
        rho = c.q_rho
        h_mix = (rho - c.rho_0) / (c.rho_1 - c.rho_0)
        mu_q = c.rho_0 * c.nu_0 * (1.0 - h_mix) + c.rho_1 * c.nu_1 * h_mix
        predicted = [numpy.zeros(m.dim), numpy.zeros(m.dim)]
        for e in range(mesh.nElements_global):
            gm = _element_metric(m, e)
            xs = mesh.nodeArray[mesh.elementNodesArray[e], :2]
            jac_inv = numpy.linalg.inv(numpy.array([xs[1] - xs[0], xs[2] - xs[0]]).T)
            eps = eps_e[e]
            for k in range(dv.shape[1]):
                x, y = m.q["x"][e, k, :2]
                vel = (a_u[0] + a_u[1] * x + a_u[2] * y, a_v[0] + a_v[1] * x + a_v[2] * y)
                d = rho[e, k]
                r_m = [d * eps * (alpha * vel[i] + beta[i][e, k]) + d * eps * (star[e, k, :2] @ grads_v[i]) - d * eps * g[i]
                       for i in range(2)]
                a = d * eps * star[e, k, :2]
                for which, mu_used in enumerate((eps * mu_q[e, k], mu_q[e, k])):
                    values = dict(record["constants"])
                    values.update(A0=d * eps * alpha, vGv=float(a @ gm @ a), GdG=float((gm * gm).sum()),
                                  nrm_a=float(numpy.linalg.norm(a)), mu=float(mu_used),
                                  h=float(record["constants"]["hFactor"] * mesh.elementDiametersArray[e]))
                    tau = DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values)
                    for i in range(l2g.shape[1]):
                        grad = jac_inv.T @ ref[k, i]
                        for comp in (0, 1):
                            predicted[which][m.offset[comp] + m.stride[comp] * l2g[e, i]] += (
                                tau * r_m[comp] * float(a @ grad) * dv[e, k])
        out[variant] = [(float(diff[r]), float(predicted[0][r]), float(predicted[1][r])) for r in rows]
    c.nu_0, c.nu_1 = nu_saved
    return out


def main_rans3pf_terms(**extra):
    from proteus import DispatchWeak
    outdir = _outdir("weak_terms3_")
    doc, found, ns = _rans3pf_deck(outdir, "SUPG", **extra)
    index = {model.subproblem: i for i, model in enumerate(found)}
    form = DispatchWeak.weak_forms(found)["flow"]["stabilization"]
    terms = probe_rans3pf_terms(_level(ns, index["flow"]), form)
    result = {"rans3pf_terms": {v: {"kernel": [t[0] for t in rows], "recorded": [t[1] for t in rows],
                                    "recorded_mu_not_scaled": [t[2] for t in rows]} for v, rows in terms.items()}}
    result["rans3pf_terms"]["tau"] = form["tau"]
    print("WEAK_TAU " + json.dumps(result), flush=True)


def probe_rans3pf_shock_capturing(m, record, seed=13):
    """The residual shock-capturing viscosity the kernel computes (``q_numDiff_u``, ``ARTIFICIAL_VISCOSITY`` 1) in the
    state of :func:`_rans3pf_state`: ``(kernel, recorded)`` at every quadrature point."""
    from proteus import DispatchWeak
    mesh = m.mesh
    r_u, r_v, _, _ = _rans3pf_state(m, seed)
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    r = numpy.zeros(m.dim)
    m.getResidual(free, r)
    numdiff = m.q[("numDiff", 0, 0)]
    out = []
    for e in range(mesh.nElements_global):
        g = _element_metric(m, e)
        for k in range(numdiff.shape[1]):
            values = dict(record["constants"])
            values.update(Rv=float(numpy.hypot(r_u[e, k], r_v[e, k])), GdG=float((g * g).sum()),
                          h_K=float(mesh.elementDiametersArray[e]))
            out.append((float(numdiff[e, k]), DispatchWeak.evaluate(record["tau_formulas"]["nu_sc"], **values)))
    return out


def _rans2p_rows(m, far):
    """The velocity rows (and the pressure rows) the term probes compare: owned interior nodes all of whose elements are
    far from the interface (a boundary row is replaced by its Dirichlet condition; a row of a node another rank owns is a
    partial sum)."""
    mesh = m.mesh
    owned = getattr(mesh, "nNodes_owned", mesh.nNodes_global)
    return [n for n in range(mesh.nNodes_global) if n < owned and far[n] and mesh.nodeMaterialTypes[n] == 0]


def probe_rans2p_terms(m, record, rho, mu, seed=17, porosity=(1.0, 0.7)):
    """RANS2P's momentum and pressure stabilization terms at the quadrature points, by differences of the kernel's residual
    (the flags ``VELOCITY_SGE``, ``PRESSURE_SGE`` and ``PRESSURE_PROJECTION_STABILIZATION`` switch the terms one at a
    time) against the recorded terms, with the strong residual written out. The state: a velocity and a pressure linear
    in x and y (so every gradient is known and not zero), a random lagged velocity ``v_last`` and a random time
    history ``β`` at every quadrature point (nonconservative form: ``R_m = ρ ε (α v + β) + ρ ε (v_τ·∇)v + ε ∇p - ρ ε g``,
    ``R_c = ε ∇·v``), a porosity ε that differs from element to element (``porosity``: its values, taken in turn
    by element number). Per ε-set, ``{term: [(kernel, recorded)...]}`` over the rows of owned interior nodes far from the
    interface, for

    * ``momentum``: ``Σ_K ∫K τ_v R_m·(ρ ε (v_τ·∇)w) dx`` (``VELOCITY_SGE`` 1 minus 0),
    * ``continuity``: ``Σ_K ∫K ε τ_p R_c ∇·w dx`` (``PRESSURE_SGE`` 1 minus 0),
    * ``pressure``: ``Σ_K ∫K ε τ_v R_m·∇q dx`` (``PRESSURE_PROJECTION_STABILIZATION`` 0 minus 1, on a constant pressure,
      where the projection term that flag brings in is zero),

    with tau from the record's formulas, ``mu`` the (1, 1) entry of the momentum diffusion tensor, which is ``ε μ``;
    ``mu_not_scaled`` (the same sums with the plain ``μ``, when ε differs from 1) says by how much the other reading
    of the record's ``mu`` would be off."""
    from proteus import DispatchWeak
    rng = numpy.random.RandomState(seed)
    mesh, c = m.mesh, m.coefficients
    assert c.NONCONSERVATIVE_FORM > 0 and c.useRBLES == 0
    xy = mesh.nodeArray[:, :2]
    free = _free(m)
    m.getResidual(free, numpy.zeros(m.dim))              # the first call after a step rewrites the history: call once
    alpha = float(m.timeIntegration.alpha_bdf)
    a_u, a_v = numpy.array([0.3, 0.2, -0.1]), numpy.array([-0.2, 0.15, 0.25])
    grad_u, grad_v, grad_p = a_u[1:], a_v[1:], numpy.array([4.0, -3.0])
    g = numpy.array(c.g)[:2]
    shape = m.q["dV"].shape
    beta = (rng.uniform(-1.0, 1.0, shape), rng.uniform(-1.0, 1.0, shape))
    m.stabilization.v_last = rng.uniform(0.2, 1.5, size=m.q[("velocity", 0)].shape)
    # BackwardEuler: beta_bdf = -alpha m_last, recomputed at every residual call, so the history is set through m_last
    m.timeIntegration.m_last[1][:] = -beta[0] / alpha
    m.timeIntegration.m_last[2][:] = -beta[1] / alpha
    m.q["dV_last"][:] = m.q["dV"]
    phi, eps_phi = c.q_phi, c.epsFact * mesh.h
    far = numpy.ones(mesh.nNodes_global, dtype=bool)
    for e in range(mesh.nElements_global):
        if (numpy.abs(phi[e]) < 2.0 * eps_phi).any():
            far[mesh.elementNodesArray[e]] = False
    rows = _rans2p_rows(m, far)
    l2g = m.u[1].femSpace.dofMap.l2g
    dv, x_q = m.q["dV"], m.q["x"]
    out = {}
    nu_saved = (c.nu_0, c.nu_1)
    # "viscous": viscosities at which Cd mu^2 G:G is as large as Ct A0^2 in tau, so that tau tells mu from eps mu
    for variant, eps_values, nu in (("eps_1", (1.0,), None), ("eps_varying", porosity, None),
                                    ("eps_varying_viscous", porosity, (1.0, 1.5))):
        c.nu_0, c.nu_1 = nu or nu_saved
        mu = (c.rho_0 * c.nu_0, c.rho_1 * c.nu_1)
        eps_e = numpy.array([eps_values[e % len(eps_values)] for e in range(mesh.nElements_global)])
        c.q_porosity[:] = eps_e[:, None]
        results = {}
        for state in ("linear_p", "constant_p"):
            p_field = (grad_p[0] * xy[:, 0] + grad_p[1] * xy[:, 1] + 0.5) if state == "linear_p" else 0.7 + 0 * xy[:, 0]
            gp = grad_p if state == "linear_p" else numpy.zeros(2)
            m.u[0].dof[:] = p_field
            m.u[1].dof[:] = a_u[0] + a_u[1] * xy[:, 0] + a_u[2] * xy[:, 1]
            m.u[2].dof[:] = a_v[0] + a_v[1] * xy[:, 0] + a_v[2] * xy[:, 1]
            m.setFreeDOF(free)
            residuals = {}
            for key, setting in (("all", {}), ("no_velocity", {"VELOCITY_SGE": 0.0}), ("no_pressure", {"PRESSURE_SGE": 0.0}),
                                 ("projection", {"PRESSURE_PROJECTION_STABILIZATION": 1.0})):
                saved = {k: getattr(c, k) for k in setting}
                try:
                    for k, v in setting.items():
                        setattr(c, k, v)
                    residuals[key] = numpy.zeros(m.dim)
                    m.getResidual(free, residuals[key])
                finally:
                    for k, v in saved.items():
                        setattr(c, k, v)
            predicted = {name: [numpy.zeros(m.dim), numpy.zeros(m.dim)] for name in ("momentum", "continuity", "pressure")}
            for e in range(mesh.nElements_global):
                gm = _element_metric(m, e)
                grads, _ = _grad_phi(xy[mesh.elementNodesArray[e]])
                eps = eps_e[e]
                for k in range(dv.shape[1]):
                    density = rho[1] if phi[e, k] > 0 else rho[0]
                    viscosity = mu[1] if phi[e, k] > 0 else mu[0]
                    x, y = x_q[e, k, :2]
                    vs = m.stabilization.v_last[e, k, :2]
                    vel = (a_u[0] + a_u[1] * x + a_u[2] * y, a_v[0] + a_v[1] * x + a_v[2] * y)
                    r_m = [density * eps * (alpha * vel[i] + beta[i][e, k]) + density * eps * (vs @ (grad_u, grad_v)[i])
                           + eps * gp[i] - density * eps * g[i] for i in range(2)]
                    r_c = eps * (grad_u[0] + grad_v[1])
                    a = density * eps * vs
                    taus = {}
                    for label, mu_used in (("scaled", eps * viscosity), ("not_scaled", viscosity)):
                        values = dict(record["constants"], epsilon=eps)
                        values.update(rho=density, mu=mu_used, A0=density * eps * alpha, vGv=float(a @ gm @ a),
                                      GdG=float((gm * gm).sum()), trG=float(numpy.trace(gm)), nrm_a=float(numpy.linalg.norm(a)),
                                      h=float(record["constants"]["hFactor"] * mesh.elementDiametersArray[e]))
                        values["tau_v"] = DispatchWeak.evaluate(record["tau_formulas"]["tau_v"], **values)
                        taus[label] = (values["tau_v"], DispatchWeak.evaluate(record["tau_formulas"]["tau_p"], **values))
                    for which, label in enumerate(("scaled", "not_scaled")):
                        tau_v, tau_p = taus[label]
                        for i in range(3):
                            row_nodes = l2g[e, i]
                            adjoint = float(a @ grads[i])
                            for comp in (0, 1):
                                row = m.offset[comp + 1] + m.stride[comp + 1] * row_nodes
                                predicted["momentum"][which][row] += tau_v * r_m[comp] * adjoint * dv[e, k]
                                predicted["continuity"][which][row] += tau_p * r_c * eps * grads[i, comp] * dv[e, k]
                            prow = m.offset[0] + m.stride[0] * row_nodes
                            predicted["pressure"][which][prow] += tau_v * eps * (r_m[0] * grads[i, 0] + r_m[1] * grads[i, 1]) * dv[e, k]
            kernel = {"momentum": residuals["all"] - residuals["no_velocity"],
                      "continuity": residuals["all"] - residuals["no_pressure"],
                      "pressure": residuals["all"] - residuals["projection"]}
            for name, comps in (("momentum", (1, 2)), ("continuity", (1, 2)), ("pressure", (0,))):
                if (name == "pressure") != (state == "constant_p"):
                    continue
                idx = [m.offset[ci] + m.stride[ci] * n for n in rows for ci in comps]
                results[name] = [(float(kernel[name][r]), float(predicted[name][0][r]), float(predicted[name][1][r])) for r in idx]
        out[variant] = results
    c.nu_0, c.nu_1 = nu_saved
    return out


def main_rans2p_terms(**extra):
    from proteus import DispatchWeak
    outdir = _outdir("weak_terms_")
    doc, found, ns = run_deck(outdir, **extra)
    forms = DispatchWeak.weak_forms(found)
    index = {model.subproblem: i for i, model in enumerate(found)}
    m = _level(ns, index["flow"])
    c = m.coefficients
    rho = (c.rho_0, c.rho_1)
    mu = (c.rho_0 * c.nu_0, c.rho_1 * c.nu_1)
    terms = probe_rans2p_terms(m, forms["flow"]["stabilization"], rho, mu)
    result = {"rans2p_terms": {v: {name: {"kernel": [t[0] for t in rows], "recorded": [t[1] for t in rows],
                                          "recorded_mu_not_scaled": [t[2] for t in rows]}
                                   for name, rows in by_name.items()} for v, by_name in terms.items()}}
    result["rans2p_terms"]["tau"] = forms["flow"]["stabilization"]["tau"]
    print("WEAK_TAU " + json.dumps(result), flush=True)


def main_rans3pf(**extra):
    from proteus import DispatchWeak
    result = {}
    outdir = _outdir("weak_tau3_")
    doc, found, ns = _rans3pf_deck(outdir, "SUPG", **extra)
    index = {model.subproblem: i for i, model in enumerate(found)}
    form = DispatchWeak.weak_forms(found)["flow"]["stabilization"]
    pairs, boundary = probe_rans3pf_tau_v(_level(ns, index["flow"]), form)
    result["rans3pf_tau_v"] = {"kernel": [p[0] for p in pairs], "recorded": [p[1] for p in pairs],
                               "form": {k: form[k] for k in ("method", "tau", "lagged")}}
    print("WEAK_TAU " + json.dumps(result), flush=True)


def main_rans3pf_shock_capturing(**extra):
    from proteus import DispatchWeak
    outdir = _outdir("weak_sc3_")
    doc, found, ns = _rans3pf_deck(outdir, "residual_shock_capturing", **extra)
    index = {model.subproblem: i for i, model in enumerate(found)}
    form = DispatchWeak.weak_forms(found)["flow"]["stabilization"]
    pairs = probe_rans3pf_shock_capturing(_level(ns, index["flow"]), form)
    result = {"rans3pf_shock_capturing": {"kernel": [p[0] for p in pairs], "recorded": [p[1] for p in pairs],
                                          "form": {k: form[k] for k in ("method", "tau", "shock_capturing")}}}
    print("WEAK_TAU " + json.dumps(result), flush=True)


def _element_size_flow(doc):
    """The level_set_five deck with the flow sub-problem's tau set to ``element_size`` (RANS2P ``useMetrics`` 0)."""
    entry = [d for d in doc["solution_paths"]["discretizations"] if d["name"] == "level_set_five"][0]
    for sub in entry["subproblems"]:
        if sub["name"] == "flow":
            sub["stabilization"] = dict(sub["stabilization"], tau="element_size")


def main(edit=None):
    from proteus import DispatchWeak
    outdir = _outdir("weak_tau_")
    doc, found, ns = run_deck(outdir, edit=edit)
    forms = DispatchWeak.weak_forms(found)
    index = {model.subproblem: i for i, model in enumerate(found)}
    result = {}
    velocity = numpy.array([1.0, 0.3])
    for name in ("vof", "ncls"):
        pairs = probe_vof_like(_level(ns, index[name]), forms[name]["stabilization"], velocity)
        result[name] = {"kernel": [p[0] for p in pairs], "recorded": [p[1] for p in pairs],
                        "fit": [p[2] for p in pairs]}
    pairs = probe_rdls_shock_capturing(_level(ns, index["rdls"]), forms["rdls"]["stabilization"])
    result["rdls_shock_capturing"] = {"kernel": [p[0] for p in pairs], "recorded": [p[1] for p in pairs]}
    for name in ("vof", "ncls"):
        pairs = probe_vof_like_shock_capturing(_level(ns, index[name]), forms[name]["stabilization"], velocity)
        result[name + "_shock_capturing"] = {"kernel": [p[0] for p in pairs], "recorded": [p[1] for p in pairs]}
    coefficients = _level(ns, index["flow"]).coefficients
    rho = (coefficients.rho_0, coefficients.rho_1)
    mu = (coefficients.rho_0 * coefficients.nu_0, coefficients.rho_1 * coefficients.nu_1)
    triples = probe_rans2p(_level(ns, index["flow"]), forms["flow"]["stabilization"], rho, mu)
    pairs, tau_range = probe_rans2p_tau_p(_level(ns, index["flow"]), forms["flow"]["stabilization"], rho, mu)
    result["flow_tau_p"] = {"kernel": [p[0] for p in pairs], "recorded": [p[1] for p in pairs],
                            "tau_p_range": list(tau_range)}
    pairs = probe_rans2p_shock_capturing(_level(ns, index["flow"]), forms["flow"]["stabilization"], rho,
                                         list(coefficients.g))
    result["flow_shock_capturing"] = {"kernel": [p[0] for p in pairs], "recorded": [p[1] for p in pairs]}
    result["flow"] = {"kernel": [t[0] for t in triples], "recorded": [t[1] for t in triples],
                      "lag_difference": [t[2] for t in triples],
                      "lagged": forms["flow"]["stabilization"]["lagged"],
                      "tau": forms["flow"]["stabilization"]["tau"],
                      "tau_v_formula": forms["flow"]["stabilization"]["tau_formulas"]["tau_v"]}
    print("WEAK_TAU " + json.dumps(result), flush=True)


if __name__ == "__main__":
    {"": main,
     "--element-size": lambda: main(edit=_element_size_flow),
     "--rans2p-terms": main_rans2p_terms,
     "--rans2p-terms-element-size": lambda: main_rans2p_terms(edit=_element_size_flow),
     "--rans3pf": main_rans3pf,
     "--rans3pf-terms": main_rans3pf_terms,
     "--rans3pf-terms-element-size": lambda: main_rans3pf_terms(tau="element_size"),
     "--rans3pf-element-size": lambda: main_rans3pf(tau="element_size"),
     "--rans3pf-shock-capturing": main_rans3pf_shock_capturing,
     "--rans3pf-element-size-shock-capturing": lambda: main_rans3pf_shock_capturing(tau="element_size")}[
        sys.argv[1] if len(sys.argv) > 1 else ""]()
