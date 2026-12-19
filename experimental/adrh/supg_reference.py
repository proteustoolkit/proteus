"""An independent numpy transcription of the scalar SUPG element residual with tau's advective velocity lagged (the spec's
`stabilization: {lagged: true}`, cekees's meaning of 2026-12-06), for P1 triangles and tetrahedra (2D and 3D): no code of vof.h, no
generated functor, only the formula of the header comment of vof.h.

    R_i = sum_q [ m_t w_i - f . grad w_i + H w_i + tau R(u) L*(w_i) + nu grad u . grad w_i ] dV
    m_t = alpha m + beta,   a = df + dH,   (VOF with the porosity theta: m = theta u, f = theta v u, so a = dm/du-weighted: a = theta v)   R(u) = m_t + a . grad u,   L*(w_i) = -a . grad w_i,
    tau = 1 / sqrt(Ct (alpha dm)^2 + a_tau . G a_tau + 1e-8)    with a_tau = aLast (lagged) or a,   G = J^-T J^-1
    (the strong residual, the adjoint and the weak form use the current a; tau alone uses the previous time level's)

`vof_element` (f = v u, m = u, porosity 1: VOF) and `ncls_element` (H = v . grad u, m = u: NCLS) take the viscosity nu as given
(the shock capturing lagged one step, as proteus's VOF and NCLS use it).
"""
import numpy as np


def _geometry(xn, qp, qw):
    """grad of the P1 basis functions (nE, nS+1, nS), barycentric values at the points (nQ, nS+1), dV (nE, nQ), G (nE, nS, nS)."""
    nS = qp.shape[1]
    X = xn[..., :nS]
    J = np.stack([X[:, j + 1] - X[:, 0] for j in range(nS)], axis=-1)       # d x / d xi, columns
    det = np.linalg.det(J)
    Jinv = np.linalg.inv(J)
    ref = np.vstack([-np.ones((1, nS)), np.eye(nS)])
    gw = np.einsum('bk,eki->ebi', ref, Jinv)
    w = np.concatenate([1.0 - qp.sum(axis=1, keepdims=True), qp], axis=1)
    dV = np.abs(det)[:, None] * np.asarray(qw)[None, :]
    G = np.einsum('eki,ekj->eij', Jinv, Jinv)
    return gw, w, dV, G


def _element(xn, ue, qp, qw, v, beta, nu, alpha, aLast, kind, theta=None, Ct=4.0):
    gw, w, dV, G = _geometry(xn, qp, qw)
    u = ue @ w.T                                          # (nE, nQ)
    gu = np.einsum('eb,ebi->ei', ue, gw)[:, None, :]      # P1: constant on the element
    gu = np.broadcast_to(gu, v.shape)
    th = np.ones(v.shape[:2]) if theta is None else theta
    a = v * th[..., None]                                 # df (VOF: theta v) or dH (NCLS) = the velocity
    aTau = a if aLast is None else aLast
    m_t = alpha * th * u + beta                           # beta: the history term, already in m's units
    vGv = np.einsum('eqi,eij,eqj->eq', aTau, G, aTau)
    tau = 1.0 / np.sqrt(Ct * (alpha * th) ** 2 + vGv + 1.0e-8)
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


def vof_element(xn, ue, qp, qw, v, beta, nu, alpha, aLast=None, theta=None):
    """R (nE, nS+1) of VOF's element integral (the exterior faces are another kernel); theta (nE, nQ): the porosity (m = theta u, f = theta v u)."""
    return _element(xn, ue, qp, qw, v, beta, nu, alpha, aLast, 'vof', theta)


def ncls_element(xn, ue, qp, qw, v, beta, nu, alpha, aLast=None):
    return _element(xn, ue, qp, qw, v, beta, nu, alpha, aLast, 'ncls')
