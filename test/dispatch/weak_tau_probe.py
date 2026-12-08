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


def run_deck(outdir, spec=SPEC, discretization="level_set_five"):
    from proteus import DispatchRun, Profiling, runtime
    from proteus.Dispatch import dispatch
    from ymf.closure import load
    from ymf.symbolic.split import split_problem
    comm = runtime.start()
    Profiling.logLevel = 1
    Profiling.verbose = False
    doc, _, _ = load(spec)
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


def _free(m):
    free = numpy.zeros(m.dim)
    m.setFreeDOF(free)
    return free


def main():
    from proteus import DispatchWeak
    outdir = tempfile.mkdtemp(prefix="weak_tau_")
    doc, found, ns = run_deck(outdir)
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
    result["flow"] = {"kernel": [t[0] for t in triples], "recorded": [t[1] for t in triples],
                      "lag_difference": [t[2] for t in triples],
                      "lagged": forms["flow"]["stabilization"]["lagged"]}
    print("WEAK_TAU " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
