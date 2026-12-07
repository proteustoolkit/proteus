"""An independent numpy transcription of the scalar SUPG element residual with tau's advective velocity lagged (the spec's
`stabilization: {lagged: true}`, cekees's meaning of 2026-12-06), for P1 triangles: no code of vof.h, no generated functor, only the
formula of the header comment of vof.h.

    R_i = sum_q [ m_t w_i - f . grad w_i + H w_i + tau R(u) L*(w_i) + nu grad u . grad w_i ] dV
    m_t = alpha m + beta,   a = df + dH,   R(u) = m_t + a . grad u,   L*(w_i) = -a . grad w_i,
    tau = 1 / sqrt(Ct (alpha dm)^2 + a_tau . G a_tau + 1e-8)    with a_tau = aLast (lagged) or a,   G = J^-T J^-1
    (the strong residual, the adjoint and the weak form use the current a; tau alone uses the previous time level's)

`vof_element` (f = v u, m = u, porosity 1: VOF) and `ncls_element` (H = v . grad u, m = u: NCLS) take the viscosity nu as given
(the shock capturing lagged one step, as proteus's VOF and NCLS use it).
"""
import numpy as np


def _geometry(xn, qp, qw):
    """grad of the P1 basis functions (nE, 3, 2), barycentric values at the points (nQ, 3), dV (nE, nQ), G (nE, 2, 2)."""
    X = xn[..., :2]
    J = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]], axis=-1)           # d x / d xi, columns
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    Jinv = np.linalg.inv(J)
    ref = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    gw = np.einsum('bk,eki->ebi', ref, Jinv)
    w = np.concatenate([1.0 - qp.sum(axis=1, keepdims=True), qp], axis=1)
    dV = np.abs(det)[:, None] * np.asarray(qw)[None, :]
    G = np.einsum('eki,ekj->eij', Jinv, Jinv)
    return gw, w, dV, G


def _element(xn, ue, qp, qw, v, beta, nu, alpha, aLast, kind, Ct=4.0):
    gw, w, dV, G = _geometry(xn, qp, qw)
    u = ue @ w.T                                          # (nE, nQ)
    gu = np.einsum('eb,ebi->ei', ue, gw)[:, None, :]      # P1: constant on the element
    gu = np.broadcast_to(gu, v.shape)
    a = v                                                 # df (VOF, porosity 1) or dH (NCLS) = the velocity
    aTau = a if aLast is None else aLast
    m_t = alpha * u + beta
    vGv = np.einsum('eqi,eij,eqj->eq', aTau, G, aTau)
    tau = 1.0 / np.sqrt(Ct * alpha * alpha + vGv + 1.0e-8)
    pde = m_t + (a * gu).sum(-1)
    agw = np.einsum('eqi,ebi->eqb', a, gw)                # a . grad w_b
    gugw = np.einsum('eqi,ebi->eqb', gu, gw)
    R = m_t[..., None] * w[None] + (tau * pde)[..., None] * agw + nu[..., None] * gugw
    # the weak form's flux or Hamiltonian
    if kind == 'vof':
        R = R - (u[..., None] * agw)                      # - f . grad w, f = v u
    else:
        R = R + ((a * gu).sum(-1))[..., None] * w[None]   # + H w, H = v . grad u
    return (R * dV[..., None]).sum(axis=1)


def vof_element(xn, ue, qp, qw, v, beta, nu, alpha, aLast=None):
    """R (nE, 3) of VOF's element integral (the exterior faces are another kernel)."""
    return _element(xn, ue, qp, qw, v, beta, nu, alpha, aLast, 'vof')


def ncls_element(xn, ue, qp, qw, v, beta, nu, alpha, aLast=None):
    return _element(xn, ue, qp, qw, v, beta, nu, alpha, aLast, 'ncls')
