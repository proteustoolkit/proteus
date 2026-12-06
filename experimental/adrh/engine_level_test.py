"""engine_level.py (RDLS's and MCorr's residual and Jacobian answered by the generated functors) against what proteus's kernels did on
the damBreak fixtures, called the way engine_run.py calls it (the recorded arguments in, the kernel's output arrays written).

The fixtures (rdls_damBreak_he0.05.npz, mcorr_damBreak_he0.05.npz: vof_capture.py) hold one Newton iteration of each model with every
array its kernel was handed. Needs ``sh build.sh gen`` (module adrh_gen). Checks:

1. RDLS (generated `rdls_proteus`: the spec's redistancing + proteus's background diffusion stated as a diffusion term; the pin in
   numpy): the global residual and Jacobian, the shock-capturing viscosity, CFL, the boundary trace and normalized gradient against
   proteus's, one Newton step to proteus's next iterate, and the residual there. Not to rounding but to 1e-9: proteus's dH has a
   1e-12 in the denominator (S grad u / (|grad u| + 1e-12)) that ymf's derivative does not, a relative 1e-12 per point that the
   residual's cancellation (H and r nearly cancel where |grad u| = 1) amplifies to 4e-11 of its largest entry.
2. MCorr (generated `mcorr`): the same, plus q_u, q_r, q_n and the active marks, at the iterate and at the next one, to 1e-12.
3. What the engine refuses (`supported`): elliptic redistancing, the strong-residual lag (2), a time term, a solid, MCorr's useExact; what
   it now answers (RDLS useExact, tau's lag, MCorr porosity); and what it asserts: a
   deck that sets a width the spec does not state (epsFact_redist, backgroundDiffusionFactor, epsFactDiffusion).
4. generated_galerkin_points on random states against numpy.

Usage: engine_level_test.py
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

os.environ.setdefault('ADRH_MODULE', 'adrh_gen')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib      # noqa: E402

adrh = importlib.import_module(os.environ['ADRH_MODULE'])
import engine_level   # noqa: E402

ok_all = True


def check(name, err, tol):
    global ok_all
    good = bool(err <= tol)
    ok_all &= good
    print('  %-66s %.2e  %s' % (name, err, 'ok' if good else 'FAIL'))


def rel(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def element_csr(d):
    """Element-local CSR offsets from the matrix's own structure (the kernels get them from the transport: the fixtures keep the matrix's)."""
    l2g = d['mesh_l2g']
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    nE, nD = l2g.shape
    cols = np.zeros((nE, nD, nD), dtype=int)
    for e in range(nE):
        for i in range(nD):
            cs = colind[rowptr[l2g[e, i]]:rowptr[l2g[e, i] + 1]]
            for j in range(nD):
                cols[e, i, j] = np.where(cs == l2g[e, j])[0][0]
    return rowptr[l2g].ravel(), cols.ravel()


def arguments(d, u_dof, outputs):
    """The recorded arguments with fresh output arrays (zeros of the shapes the kernel's were) and the iterate u_dof."""
    a = dict(d)
    a['u_dof'] = u_dof.copy()
    a['globalResidual'] = np.zeros(d['mesh_dof'].shape[0])
    nExt = int(len(d['exteriorElementBoundariesArray'])) if 'exteriorElementBoundariesArray' in d else 0
    a['nExteriorElementBoundaries_global'] = nExt
    for k in outputs:
        if 'out_' + k in d:
            a[k] = np.zeros_like(d['out_' + k])
    a['csrRowIndeces_u_u'], a['csrColumnOffsets_u_u'] = element_csr(d)
    a['globalJacobian'] = np.zeros_like(d['out_globalJacobian'])
    return a


def newton_step(a, res, jac, u_dof, nN, rowptr, colind):
    a = dict(a)
    a['u_dof'] = u_dof.copy()
    a['globalResidual'] = np.zeros(nN)
    a['globalJacobian'] = np.zeros_like(a['globalJacobian'])
    res(a, 0)
    jac(a, 0)
    return a['globalResidual'], sp.csr_matrix((a['globalJacobian'], colind, rowptr), shape=(nN, nN))


def rdls():
    print('RDLS: generated rdls_proteus + pin vs proteus, damBreak he=0.05 fixture')
    d = dict(np.load(os.path.join(HERE, 'rdls_damBreak_he0.05.npz')))
    res, jac = engine_level.make(adrh, 'rdls')
    d['useTimeIntegration'] = 0
    nN = d['mesh_dof'].shape[0]
    outs = ('q_u', 'q_m', 'q_numDiff_u', 'q_cfl', 'q_dH', 'ebqe_u', 'ebqe_n')
    a = arguments(d, d['u_dof'], outs)
    good, why = res.supported(a, 0)
    check('supported (steady, not lagged, useExact 0)', 0.0 if good else 1.0, 0.0)
    res(a, 0)
    jac(a, 0)
    nS = d['mesh_l2g'].shape[1] - 1
    check('residual', rel(a['globalResidual'], d['out_globalResidual']), 1e-9)
    check('jacobian (proteus: a, tau frozen in the subgrid term)', rel(a['globalJacobian'], d['out_globalJacobian']), 1e-11)
    check('shock-capturing viscosity (current u)', rel(a['q_numDiff_u'], d['out_q_numDiff_u']), 1e-9)
    check('cfl', rel(a['q_cfl'], d['out_q_cfl']), 1e-9)
    check('q_dH (dH at the points, written for the next step\'s lag)', rel(a['q_dH'][..., :nS], d['out_q_dH'][..., :nS]), 1e-9)
    check('q_u, q_m (u at the points)', max(rel(a['q_u'], d['out_q_u']), rel(a['q_m'], d['out_q_m'])), 1e-14)
    # Not bitwise: the fixture's trace is sum_b u_b w_b as proteus's kernel computed it on the machine that wrote the fixture, with
    # that compiler's FMA contraction (22 of 237 values are one ulp off a plain sum in order and equal to an fma chain, checked);
    # the module is built with -ffp-contract=off (ADRH_BITWISE) and sums without it. One ulp of a trace of size 1 is 2.2e-16.
    check('boundary trace (<= 1 ulp: FMA contraction of the fixture)', rel(a['ebqe_u'], d['out_ebqe_u']), 1e-15)
    check('boundary normalized gradient', rel(a['ebqe_n'][..., :nS], d['out_ebqe_n'][..., :nS]), 1e-13)
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    r, J = newton_step(a, res, jac, d['u_dof'], nN, rowptr, colind)
    u_new = d['u_dof'] - spla.spsolve(J.tocsc(), r)
    check('one Newton step: proteus\'s next iterate', rel(u_new, d['u_next']), 1e-9)
    r2, _ = newton_step(a, res, jac, d['u_next'], nN, rowptr, colind)
    check('residual at the next iterate (pin rows nonzero there)', rel(r2, d['out_residual_next']), 1e-9)
    pinned = (np.abs(d['u_weak_internal_bc_dofs'][d['mesh_l2g']]) < 0.75 * (
        engine_level._node_diameters(d)[:, -1])[:, None]).sum()
    print('  (%d pinned element rows at this iterate)' % pinned)

    print('RDLS: what is refused or asserted')
    for key, val, label in (('useTimeIntegration', 1, 'a time term'), ('lag_shockCapturing', 1, 'a shock-capturing lag'),
                            ('freezeLevelSet', 0, 'freezeLevelSet 0'), ('ELLIPTIC_REDISTANCING', 1, 'elliptic redistancing')):
        b = dict(a)
        b[key] = val
        check('refused: %s' % label, 0.0 if not res.supported(b, 0)[0] else 1.0, 0.0)
    check('answered: useExact (the sign is the cut-cell Heaviside)', 0.0 if res.supported(a, 1)[0] else 1.0, 0.0)
    ex = arguments(d, d['u_dof'], outs)
    if 'x_ref' not in ex:                       # the fixture predates the argument: the reference points of the barycentric basis
        ex['x_ref'] = np.concatenate([ex['u_trial_ref'][:, 1:], np.zeros((ex['u_trial_ref'].shape[0], 1))], axis=1)
    res(ex, 1)
    check('useExact: the residual is finite and differs from the regularized sign\'s', 0.0 if np.isfinite(ex['globalResidual']).all() and rel(ex['globalResidual'], a['globalResidual']) > 1e-6 else 1.0, 0.0)
    for key, val in (('epsFact_redist', 0.5), ('backgroundDiffusionFactor', 0.02), ('shockCapturingDiffusion', 0.5)):
        b = arguments(d, d['u_dof'], outs)
        b[key] = val
        fresh, _ = engine_level.make(adrh, 'rdls')
        try:
            fresh(b, 0)
            failed = False
        except AssertionError:
            failed = True
        check('asserted: the deck sets %s = %s, the spec states another' % (key, val), 0.0 if failed else 1.0, 0.0)
    b = dict(a)
    b['lag_subgridError'] = 1
    check('answered: lag_subgridError 1 (tau\'s lag: the spec\'s `lagged`)', 0.0 if res.supported(b, 0)[0] else 1.0, 0.0)
    b['lag_subgridError'] = 2
    check('refused: lag_subgridError 2 (the strong residual lagged too is not the spec\'s word)', 0.0 if not res.supported(b, 0)[0] else 1.0, 0.0)


def mcorr():
    print('MCorr: generated mcorr vs proteus, damBreak he=0.05 fixture')
    d = dict(np.load(os.path.join(HERE, 'mcorr_damBreak_he0.05.npz')))
    r_fix = dict(np.load(os.path.join(HERE, 'rdls_damBreak_he0.05.npz')))
    # the fixture keeps no face data for MCorr: the mesh is the same case's, take the exterior faces from the RDLS fixture
    for k in ('u_trial_trace_ref', 'exteriorElementBoundariesArray', 'elementBoundaryElementsArray',
              'elementBoundaryLocalElementBoundariesArray', 'dS_ref'):
        assert (r_fix['mesh_l2g'] == d['mesh_l2g']).all()
        d[k] = r_fix[k]
    res, jac = engine_level.make(adrh, 'mcorr')
    nN, nS = d['mesh_dof'].shape[0], d['mesh_l2g'].shape[1] - 1
    nExt = len(d['exteriorElementBoundariesArray'])
    outs = ('q_u', 'q_r', 'q_n', 'isActiveR', 'isActiveDOF', 'isActiveElement')
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    for label, u, ref_r, pre in (('the iterate proteus ran', d['u_dof'], d['out_globalResidual'], 'out_'),
                                 ('proteus\'s next iterate', d['u_next'], d['out_residual_next'], 'out_next_')):
        a = arguments(d, u, outs)
        if 'out_q_u' in d and pre == 'out_next_':
            for k in ('q_u', 'q_r', 'q_n'):
                a[k] = np.zeros_like(d[pre + k])
        a['ebqe_u'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1]))
        a['ebqe_n'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))
        good, why = res.supported(a, 0)
        check('supported (%s)' % label, 0.0 if good else 1.0, 0.0)
        res(a, 0)
        check('residual at %s (of |R_0|)' % label, np.abs(a['globalResidual'] - ref_r).max() / np.abs(d['out_globalResidual']).max(), 1e-12)
        for k in ('q_u', 'q_r'):
            if np.abs(d[pre + k]).max() > 0:
                check('%s at %s' % (k, label), rel(a[k], d[pre + k]), 1e-12)
        if np.abs(d[pre + 'q_n']).max() > 0:
            check('q_n at %s' % label, rel(a['q_n'][..., :nS], d[pre + 'q_n'][..., :nS]), 1e-12)
        check('every DOF and element active (the marks)', 0.0 if (a['isActiveR'] == 1).all() and (a['isActiveElement'] == 1).all() else 1.0, 0.0)
        # the trace on the exterior faces: u at the face points, from the barycentric coordinates on the face
        ebN = d['exteriorElementBoundariesArray']
        eN = d['elementBoundaryElementsArray'][ebN, 0]
        k = d['elementBoundaryLocalElementBoundariesArray'][ebN, 0]
        ue = u[d['mesh_l2g'][eN]]
        trace = np.einsum('fqd,fd->fq', d['u_trial_trace_ref'][k], ue)
        check('boundary trace at %s' % label, rel(a['ebqe_u'][:nExt], trace) if np.abs(trace).max() > 0 else np.abs(a['ebqe_u']).max(), 1e-14)
        if pre == 'out_':
            jac(a, 0)
            check('jacobian', rel(a['globalJacobian'], d['out_globalJacobian']), 1e-12)
    a = arguments(d, d['u_dof'], outs)
    a['ebqe_u'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1]))
    a['ebqe_n'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))
    r, J = newton_step(a, res, jac, d['u_dof'], nN, rowptr, colind)
    check('one Newton step: proteus\'s next iterate', rel(d['u_dof'] - spla.spsolve(J.tocsc(), r), d['u_next']), 1e-12)

    print('MCorr: what is refused or asserted')
    for key, val, label in (('useExact_s', 1, 'a solid (useExact_s)'),):
        b = dict(a)
        b[key] = val
        check('refused: %s' % label, 0.0 if not res.supported(b, 0)[0] else 1.0, 0.0)
    b = dict(a)
    b['q_porosity'] = 0.9 * np.ones_like(d['q_porosity'])
    check('answered: porosity (mcorr_theta)', 0.0 if res.supported(b, 0)[0] else 1.0, 0.0)
    # R is linear in a constant theta (the reaction scaled, the diffusion not): R(1/2) = (R(0) + R(1))/2, with the fixture's iterate
    Rs = []
    for th in (0.0, 0.5, 1.0):
        c = arguments(d, d['u_dof'], outs)
        c['ebqe_u'], c['ebqe_n'] = np.zeros_like(a['ebqe_u']), np.zeros_like(a['ebqe_n'])
        c['q_porosity'] = th * np.ones_like(d['q_porosity'])
        res(c, 0)
        Rs.append(c['globalResidual'].copy())
    check('porosity: R linear in theta; theta = 1 is the proteus residual', max(rel(Rs[1], 0.5 * (Rs[0] + Rs[2])), np.abs(Rs[2] - d['out_globalResidual']).max() / np.abs(d['out_globalResidual']).max()), 1e-12)
    check('refused: useExact', 0.0 if not res.supported(a, 1)[0] else 1.0, 0.0)
    for key, val in (('epsFactHeaviside', 1.0), ('epsFactDirac', 2.0), ('epsFactDiffusion', 2.0)):
        b = arguments(d, d['u_dof'], outs)
        b[key] = val
        b['ebqe_u'], b['ebqe_n'] = a['ebqe_u'], a['ebqe_n']
        fresh, _ = engine_level.make(adrh, 'mcorr')
        try:
            fresh(b, 0)
            failed = False
        except AssertionError:
            failed = True
        check('asserted: the deck sets %s = %s, the spec states another' % (key, val), 0.0 if failed else 1.0, 0.0)


def points():
    print('generated_galerkin_points (u, the functor\'s r, grad u at the points) on random states')
    rng = np.random.default_rng(5)
    nE, nQ = 40, 3
    X = rng.normal(size=(nE, 3, 2))
    xn = np.zeros((nE, 3, 3))
    xn[:, :, :2] = X + np.array([[0, 0], [1, 0], [0, 1]])[None]
    u = rng.normal(size=(nE, 3))
    qp = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
    h = 0.05 * (1 + rng.random((nE, nQ)))
    phi = rng.normal(size=(nE, nQ)) * h
    Hv = rng.random((nE, nQ))
    fld = np.ascontiguousarray(np.stack([phi, Hv, h], axis=-1))
    qu, qr, qg = adrh.generated_galerkin_points('mcorr', 2, xn, u, qp, fld)
    psi = np.stack([1 - qp.sum(axis=1), qp[:, 0], qp[:, 1]], axis=1)         # (nQ, 3)
    uq = u @ psi.T
    Jm = (xn[:, 1:, :2] - xn[:, :1, :2]).transpose(0, 2, 1)                  # (nE, 2, 2)
    du = (u[:, 1:] - u[:, :1])[..., None]
    gu = np.linalg.solve(Jm.transpose(0, 2, 1), du)[..., 0]
    check('u at the points', rel(qu, uq), 1e-14)
    check('grad u (constant per P1 element)', rel(np.asarray(qg), np.broadcast_to(gu[:, None, :], (nE, nQ, 2))), 1e-12)
    eps = 1.5 * h
    s = phi + uq
    Hs = np.where(s > eps, 1.0, np.where(s < -eps, 0.0, 0.5 * (1 + s / eps + np.sin(np.pi * s / eps) / np.pi)))
    check('r = H_eps(phi + u) - H_vof', rel(qr, Hs - Hv), 1e-13)


if __name__ == '__main__':
    rdls()
    mcorr()
    points()
    print('PASS' if ok_all else 'FAIL')
    sys.exit(0 if ok_all else 1)
