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
3. What the engine refuses (`supported`): elliptic redistancing, the strong-residual lag (2), a time term, a solid without useExact_s or with MCorr's own useExact (a solid under useExact_s is now answered: item 6; its nodal finite-difference Jacobian under useExact, `jacobian.refused`); what it now answers (RDLS
   useExact, tau's lag, MCorr porosity, MCorr useExact); and what it asserts: a deck that sets a width the spec does not state
   (epsFact_redist, backgroundDiffusionFactor, epsFactDiffusion).
4. generated_galerkin_points on random states against numpy.
5. MCorr with useExact (generated `mcorr_exact` / `mcorr_theta_exact`; mcorr_exact_damBreak_he0.05.npz, vof_capture.py model=mcorr exact=1; and in 3D with
   a porosity, mcorr_exact_porous_damBreak3D_he0.5.npz, `case=3d he=0.5 porosity=0.7,1.0`: 24 points, 59 cut tetrahedra): the
   deck's useExact rule, order 6, 12 points, 31 cut elements, exactJacobian 'auto' = analytic): residual, q_u, q_r, q_n, Jacobian at the
   iterate and the next one against proteus's kernel, one Newton step, and the module's `mcorr_exact` against equivalent_polynomials on the
   cut elements (a transcription of the cut: the integral of H over the element is its sub-area).

6. MCorr with a solid (generated `mcorr_theta_solid`: H_s a per-point input of module `mcorr_solid_case`, the ghost penalty on the cut faces
   `mcorr_ghost`, the active marks; mcorr_cut_damBreak_he0.05.npz, vof_capture.py model=mcorr solid=1.0,0.45,0.4) against proteus's residual, CSR
   Jacobian, marks and point outputs, to 1e-10 (the moment fit amplifies rounding).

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
import engine_driver  # noqa: E402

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
    res, jac = engine_driver.make(adrh, 'rdls')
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
        fresh, _ = engine_driver.make(adrh, 'rdls')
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
    res, jac = engine_driver.make(adrh, 'mcorr')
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
    b = dict(a)
    b['useExact_s'] = 1
    b['phi_solid_nodes'] = np.ones_like(a['phi_solid_nodes'])
    check('answered: useExact_s with no solid in the domain (the deck\'s useExact switches it on)', 0.0 if res.supported(b, 0)[0] else 1.0, 0.0)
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
    check('answered: useExact (mcorr_exact; its own fixture below)', 0.0 if res.supported(a, 1)[0] else 1.0, 0.0)
    b = dict(a)
    b['phi_solid'] = -np.ones_like(d['phi_solid'])
    check('refused: a solid in the domain without useExact_s (phi_solid <= 0)', 0.0 if not res.supported(b, 0)[0] else 1.0, 0.0)
    for key, val in (('epsFactHeaviside', 1.0), ('epsFactDirac', 2.0), ('epsFactDiffusion', 2.0)):
        b = arguments(d, d['u_dof'], outs)
        b[key] = val
        b['ebqe_u'], b['ebqe_n'] = a['ebqe_u'], a['ebqe_n']
        fresh, _ = engine_driver.make(adrh, 'mcorr')
        try:
            fresh(b, 0)
            failed = False
        except AssertionError:
            failed = True
        check('asserted: the deck sets %s = %s, the spec states another' % (key, val), 0.0 if failed else 1.0, 0.0)


def mcorr_exact():
    print('MCorr useExact: generated mcorr_exact vs proteus, damBreak he=0.05 fixture (order 6, 12 points, exactJacobian auto = analytic)')
    d = dict(np.load(os.path.join(HERE, 'mcorr_exact_damBreak_he0.05.npz')))
    assert int(d['useExact']) == 1 and int(d['exact_jacobian_fd']) == 0 and d['x_ref'].shape[0] == 12
    res, jac = engine_driver.make(adrh, 'mcorr')
    nN, nS = d['mesh_dof'].shape[0], d['mesh_l2g'].shape[1] - 1
    nExt = len(d['exteriorElementBoundariesArray'])
    outs = ('q_u', 'q_r', 'q_n', 'isActiveR', 'isActiveDOF', 'isActiveElement')
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    l2g = d['mesh_l2g']
    ph = d['phi_dof'][l2g] + d['u_dof'][l2g]
    check('the fixture has cut elements', 0.0 if ((ph.min(axis=1) < 0) & (ph.max(axis=1) > 0)).sum() > 10 else 1.0, 0.0)
    for label, u, ref_r, pre in (('the iterate proteus ran', d['u_dof'], d['out_globalResidual'], 'out_'),
                                 ('proteus\'s next iterate', d['u_next'], d['out_residual_next'], 'out_next_')):
        a = arguments(d, u, outs)
        a['ebqe_u'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1]))
        a['ebqe_n'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))
        good, why = res.supported(a, 1)
        check('supported with useExact (%s)' % label, 0.0 if good else 1.0, 0.0)
        check('Jacobian not refused (exact_jacobian_fd = 0)', 0.0 if not jac.refused(a, 1) else 1.0, 0.0)
        res(a, 1)
        check('residual at %s (of |R_0|)' % label, np.abs(a['globalResidual'] - ref_r).max() / np.abs(d['out_globalResidual']).max(), 1e-12)
        for k in ('q_u', 'q_r'):
            if np.abs(d[pre + k]).max() > 0:
                check('%s at %s' % (k, label), rel(a[k], d[pre + k]), 1e-12)
        if np.abs(d[pre + 'q_n']).max() > 0:
            check('q_n at %s' % label, rel(a['q_n'][..., :nS], d[pre + 'q_n'][..., :nS]), 1e-12)
        if pre == 'out_':
            jac(a, 1)
            check('jacobian (proteus\'s analytic route: D / |grad(phi + u)| with the cut-cell D)', rel(a['globalJacobian'], d['out_globalJacobian']), 1e-12)
    a = arguments(d, d['u_dof'], outs)
    a['ebqe_u'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1]))
    a['ebqe_n'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))

    def step(u):
        c = dict(a)
        c['u_dof'] = u.copy()
        c['globalResidual'] = np.zeros(nN)
        c['globalJacobian'] = np.zeros_like(a['globalJacobian'])
        res(c, 1)
        jac(c, 1)
        return c['globalResidual'], sp.csr_matrix((c['globalJacobian'], colind, rowptr), shape=(nN, nN))
    r, J = step(d['u_dof'])
    check('one Newton step: proteus\'s next iterate', rel(d['u_dof'] - spla.spsolve(J.tocsc(), r), d['u_next']), 1e-12)
    # the exact residual is not the regularized one: the Heaviside of the cut elements is the sharp one, integrated exactly
    c = arguments(d, d['u_dof'], outs)
    c['ebqe_u'], c['ebqe_n'] = np.zeros_like(a['ebqe_u']), np.zeros_like(a['ebqe_n'])
    res(c, 0)
    check('useExact moves the residual (vs the regularized Heaviside, the same call)', 0.0 if rel(c['globalResidual'], a['globalResidual']) > 1e-3 else 1.0, 0.0)
    # the porosity variant: R linear in a constant theta as above, theta = 1 is the same residual
    Rs = []
    for th in (0.0, 0.5, 1.0):
        c = arguments(d, d['u_dof'], outs)
        c['ebqe_u'], c['ebqe_n'] = np.zeros_like(a['ebqe_u']), np.zeros_like(a['ebqe_n'])
        c['q_porosity'] = th * np.ones_like(d['q_porosity'])
        res(c, 1)
        Rs.append(c['globalResidual'].copy())
    check('useExact + porosity: R linear in theta; theta = 1 is the fixture\'s residual',
          max(rel(Rs[1], 0.5 * (Rs[0] + Rs[2])), np.abs(Rs[2] - d['out_globalResidual']).max() / np.abs(d['out_globalResidual']).max()), 1e-12)
    # the Jacobian of the porosity variant: the reaction part scales with theta (diffusion does not)
    c = arguments(d, d['u_dof'], outs)
    c['ebqe_u'], c['ebqe_n'] = np.zeros_like(a['ebqe_u']), np.zeros_like(a['ebqe_n'])
    c['q_porosity'] = 0.8 * np.ones_like(d['q_porosity'])
    jac(c, 1)
    c0 = arguments(d, d['u_dof'], outs)
    c0['q_porosity'] = np.zeros_like(d['q_porosity'])
    jac(c0, 1)
    c1 = arguments(d, d['u_dof'], outs)
    jac(c1, 1)
    check('useExact + porosity: the Jacobian is diffusion + theta (reaction)',
          rel(c['globalJacobian'], c0['globalJacobian'] + 0.8 * (c1['globalJacobian'] - c0['globalJacobian'])), 1e-12)
    # the nodal finite-difference route is refused by name, and the quadrature the module can take is checked
    f = dict(a)
    f['exact_jacobian_fd'] = 1
    check('refused: the Jacobian\'s exact_jacobian_fd = 1 route', 0.0 if jac.refused(f, 1) else 1.0, 0.0)
    check('not refused without useExact', 0.0 if not jac.refused(f, 0) else 1.0, 0.0)
    # module mcorr_exact against an independent transcription: on a cut element the exact integral of H over the element is the
    # area of the part where phi + u > 0 (the moment fit reproduces it: sum_q w_q H_q |J| = area), D integrates to the cut's length
    xn = d['mesh_dof'][l2g]
    phi_e = np.ascontiguousarray(d['phi_dof'][l2g] + d['u_dof'][l2g])
    xref = np.ascontiguousarray(d['x_ref'], dtype=np.float64)
    Hx, dr, icase = adrh.mcorr_exact(nS, xn, phi_e, xref, np.ascontiguousarray(xref[:, :nS]))
    Hx, dr, icase = np.asarray(Hx), np.asarray(dr), np.asarray(icase)
    Jm = (xn[:, 1:, :2] - xn[:, :1, :2]).transpose(0, 2, 1)
    area = np.abs(np.linalg.det(Jm)) / 2.0
    dV = np.abs(np.linalg.det(Jm))[:, None] * d['dV_ref'][None, :]
    ex_area = (Hx * dV).sum(axis=1)
    # the area of {phi_e > 0} of a P1 level set (a polygon cut by the line): by clipping the triangle
    ref = np.zeros(len(l2g))
    for e in range(len(l2g)):
        poly = [(xn[e, i, :2], phi_e[e, i]) for i in range(3)]
        out = []
        for i in range(3):
            (p, f), (q, g) = poly[i], poly[(i + 1) % 3]
            if f > 0:
                out.append(p)
            if f * g < 0:
                out.append(p + (q - p) * f / (f - g))
        if len(out) >= 3:
            out = np.array(out)
            ref[e] = 0.5 * abs(sum(out[i, 0] * out[(i + 1) % len(out), 1] - out[(i + 1) % len(out), 0] * out[i, 1] for i in range(len(out))))
    cut = icase == 0
    check('module mcorr_exact: the integral of H over a cut element is the area where phi + u > 0 (clipped triangle)',
          np.abs(ex_area - ref)[cut].max() / area[cut].mean(), 1e-12)
    check('module mcorr_exact: uncut elements are sharp 0 / 1, dr = 0', max(np.abs(Hx[icase == 1] - 1.0).max(), np.abs(Hx[icase == -1]).max(),
                                                                             np.abs(dr[~cut]).max()), 0.0)
    g = np.linalg.solve(Jm.transpose(0, 2, 1), (phi_e[:, 1:] - phi_e[:, :1])[..., None])[..., 0]
    length = (dr * np.maximum(np.sqrt((g * g).sum(axis=1)), 1e-12)[:, None] * dV).sum(axis=1)       # integral of D over the element = the cut's length
    seg = np.zeros(len(l2g))
    for e in np.nonzero(cut)[0]:
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            f, gg = phi_e[e, i], phi_e[e, j]
            if f * gg < 0:
                pts.append(xn[e, i, :2] + (xn[e, j, :2] - xn[e, i, :2]) * f / (f - gg))
            elif f == 0:
                pts.append(xn[e, i, :2])
        if len(pts) >= 2:
            seg[e] = np.linalg.norm(pts[0] - pts[1])
    check('module mcorr_exact: the integral of the surface Dirac over a cut element is the cut\'s length',
          np.abs(length - seg)[cut].max() / seg[cut].mean(), 1e-9)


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


def mcorr_exact_porous_3d():
    print('MCorr useExact + porosity in 3D: generated mcorr_theta_exact vs proteus, damBreakLevelSet3D he=0.5 fixture (porosity 0.7..1.0 in x, order 6, 24 points)')
    d = dict(np.load(os.path.join(HERE, 'mcorr_exact_porous_damBreak3D_he0.5.npz')))
    assert int(d['useExact']) == 1 and int(d['exact_jacobian_fd']) == 0 and d['x_ref'].shape[0] == 24
    res, jac = engine_driver.make(adrh, 'mcorr')
    nN, nS = d['mesh_dof'].shape[0], d['mesh_l2g'].shape[1] - 1
    assert nS == 3 and d['q_porosity'].min() < 0.8
    nExt = len(d['exteriorElementBoundariesArray'])
    outs = ('q_u', 'q_r', 'q_n', 'isActiveR', 'isActiveDOF', 'isActiveElement')
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    l2g = d['mesh_l2g']
    ph = d['phi_dof'][l2g] + d['u_dof'][l2g]
    check('the fixture has cut elements', 0.0 if ((ph.min(axis=1) < 0) & (ph.max(axis=1) > 0)).sum() > 10 else 1.0, 0.0)
    for label, u, ref_r, pre in (('the iterate proteus ran', d['u_dof'], d['out_globalResidual'], 'out_'),
                                 ('proteus\'s next iterate', d['u_next'], d['out_residual_next'], 'out_next_')):
        a = arguments(d, u, outs)
        a['ebqe_u'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1]))
        a['ebqe_n'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))
        good, why = res.supported(a, 1)
        check('supported with useExact (%s)' % label, 0.0 if good else 1.0, 0.0)
        res(a, 1)
        check('residual at %s (of |R_0|)' % label, np.abs(a['globalResidual'] - ref_r).max() / np.abs(d['out_globalResidual']).max(), 1e-12)
        if np.abs(d[pre + 'q_r']).max() > 0:
            # 1e-10, not the 1e-12 of the other fixtures: the fixture was captured on arm64 and two of its cut elements are slivers
            # (one node with |phi + u| 1e-3 of the element's largest), where the cut-cell Heaviside is ~0 and the equivalent-polynomial
            # arithmetic amplifies the platform's rounding (x86-64 gcc vs arm64 clang: 22 of 12480 points differ, <= 2.9e-12 of
            # max|q_r| 0.79; the residual (3e-14 of |R_0|) and the Jacobian (5e-14), which sum over the points, stay inside 1e-12)
            check('q_r at %s' % label, rel(a['q_r'], d[pre + 'q_r']), 1e-10)
        if np.abs(d[pre + 'q_n']).max() > 0:
            check('q_n at %s' % label, rel(a['q_n'][..., :nS], d[pre + 'q_n'][..., :nS]), 1e-11)
        if pre == 'out_':
            jac(a, 1)
            check('jacobian', rel(a['globalJacobian'], d['out_globalJacobian']), 1e-12)
    check('the functor that answered is mcorr_theta_exact', 0.0 if res.used == {'mcorr_theta_exact': 2} else 1.0, 0.0)
    a = arguments(d, d['u_dof'], outs)
    a['ebqe_u'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1]))
    a['ebqe_n'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))
    c = dict(a)
    c['u_dof'] = d['u_dof'].copy()
    c['globalResidual'] = np.zeros(nN)
    c['globalJacobian'] = np.zeros_like(a['globalJacobian'])
    res(c, 1)
    jac(c, 1)
    J = sp.csr_matrix((c['globalJacobian'], colind, rowptr), shape=(nN, nN))
    # the 3D deck's linear solves are iterative: proteus's step satisfies J du = -R only to the solver's tolerance (9e-4 here), so the
    # step is checked as a solution of the generated system to that tolerance, and our direct solve as one to rounding
    du = d['u_next'] - d['u_dof']
    R = c['globalResidual']
    check('proteus\'s Newton step solves the generated system to the deck\'s iterative tolerance (|J du + R| / |R|)', np.linalg.norm(J @ du + R) / np.linalg.norm(R), 2e-3)
    check('direct solve of the generated system (|J du + R| / |R|)', np.linalg.norm(J @ spla.spsolve(J.tocsc(), -R) + R) / np.linalg.norm(R), 1e-12)


def exact_functor_is_the_regularized_one():
    print('mcorr_exact / mcorr_theta_exact with H_phi_phic, D_phi_phic the regularized values = the mcorr / mcorr_theta functors (2D and 3D)')
    rng = np.random.default_rng(11)
    for nS in (2, 3):
        nE, nD = 30, nS + 1
        nQ = 4
        xn = np.zeros((nE, nD, 3))
        xn[:, :, :nS] = 0.3 * rng.normal(size=(nE, nD, nS)) + np.vstack([np.zeros(nS), np.eye(nS)])[None]
        ue = 0.02 * rng.normal(size=(nE, nD))
        qp = rng.random((nQ, nS)) / nS
        qw = np.ones(nQ) / (nQ * (2 if nS == 2 else 6))
        h = 0.05 * (1 + rng.random((nE, nQ)))
        phi = rng.normal(size=(nE, nQ)) * h
        Hv = rng.random((nE, nQ))
        th = 0.7 + 0.3 * rng.random((nE, nQ))
        bary = np.concatenate([1 - qp.sum(axis=1, keepdims=True), qp], axis=1)
        s = phi + ue @ bary.T
        eps = 1.5 * h
        inside = np.abs(s) <= eps
        Hr = np.where(s > eps, 1.0, np.where(s < -eps, 0.0, 0.5 * (1 + s / eps + np.sin(np.pi * s / eps) / np.pi)))
        Dr = np.where(inside, 0.5 * (1 + np.cos(np.pi * s / eps)) / eps, 0.0)
        for plain, exact, with_theta in (('mcorr', 'mcorr_exact', False), ('mcorr_theta', 'mcorr_theta_exact', True)):
            fa = np.stack([phi, Hv] + ([th] if with_theta else []) + [h], axis=-1)
            fb = np.stack([phi, Hv] + ([th] if with_theta else []) + [Hr, Dr, h], axis=-1)       # the spec's reads in order: phi is read, H_phi_phic, D_phi_phic
            Ra, Ja = adrh.generated_galerkin(plain, nS, xn, ue, qp, qw, np.ascontiguousarray(fa))
            Rb, Jb = adrh.generated_galerkin(exact, nS, xn, ue, qp, qw, np.ascontiguousarray(fb))
            check('%dD %s: residual' % (nS, exact), rel(np.asarray(Rb), np.asarray(Ra)), 1e-13)
            check('%dD %s: Jacobian' % (nS, exact), rel(np.asarray(Jb), np.asarray(Ja)), 1e-13)


def vof_solid():
    print('VOF with a solid (H_s a per-point weight of the element and face integrands + the ghost penalty + the marks) vs proteus, cut-cell fixture')
    import engine_scalar
    d = dict(np.load(os.path.join(HERE, 'vof_cut_damBreak_he0.05.npz')))
    res, jac = engine_scalar.make(adrh, 'vof')
    a = dict(d)
    outs = ('q_u', 'q_m', 'q_numDiff_u', 'cfl', 'ebqe_u', 'ebqe_flux', 'isActiveR', 'isActiveDOF', 'isActiveElement')
    for k in outs:
        a[k] = np.zeros_like(d['out_' + k])
    a['globalResidual'] = np.zeros(d['mesh_dof'].shape[0])
    a['csrRowIndeces_u_u'], a['csrColumnOffsets_u_u'] = element_csr(d)
    a['csrColumnOffsets_eb_u_u'] = eb_csr(d)
    a['globalJacobian'] = np.zeros_like(d['out_globalJacobian'])
    good, why = res.supported(a)
    check('supported (a cut solid under useExact_s): %s' % why, 0.0 if good else 1.0, 0.0)
    res(a)
    tol = 1e-10        # through the moment fit (see mcorr_solid_test.py)
    scale = np.abs(d['out_globalResidual']).max()
    check('residual with the solid (of |R|)', np.abs(a['globalResidual'] - d['out_globalResidual']).max() / scale, tol)
    for k in ('isActiveR', 'isActiveDOF', 'isActiveElement'):
        check('%s: proteus\'s marks' % k, np.abs(np.asarray(a[k], float) - d['out_' + k]).max(), 0.0)
    check('some elements are inactive, some active', 0.0 if 0 < a['isActiveElement'].sum() < len(a['isActiveElement']) else 1.0, 0.0)
    for k in ('q_u', 'q_m', 'cfl', 'ebqe_flux', 'ebqe_u'):
        check(k, rel(a[k][:len(d['out_' + k])], d['out_' + k]) if np.abs(d['out_' + k]).max() > 0 else np.abs(a[k]).max(), 1e-12)
    check('q_numDiff_u (next lagged viscosity; amplified where u is flat, vof_test.py)', rel(a['q_numDiff_u'], d['out_q_numDiff_u']), 1e-10)
    jac(a)
    check('jacobian with the solid (ghost penalty included)', rel(a['globalJacobian'], d['out_globalJacobian']), tol)
    b = dict(a)
    b['useExact'] = 0
    check('refused: a cut solid without useExact_s', 0.0 if not res.supported(b)[0] else 1.0, 0.0)
    b = dict(a)
    b['phi_solid'] = np.ones_like(d['phi_solid'])
    b['phi_solid_nodes'] = np.ones_like(d['phi_solid_nodes'])
    b['ebqe_phi_s'] = np.ones_like(d['ebqe_phi_s'])
    b['useExact'] = 0
    check('answered: no solid, useExact_s off (the plain path)', 0.0 if res.supported(b)[0] else 1.0, 0.0)


def scalar_solid_refusal():
    print('VOF/NCLS: a solid (or useExact) is refused by `supported`, not asserted (the call stays proteus\'s)')
    import engine_scalar
    d = dict(np.load(os.path.join(HERE, 'vof_damBreak_he0.05.npz')))
    vof = engine_scalar.make(adrh, 'vof')[0]
    ncls = engine_scalar.make(adrh, 'ncls')[0]
    check('VOF answered: no solid', 0.0 if vof.supported(d)[0] else 1.0, 0.0)
    b = dict(d)
    b['phi_solid'] = np.where(np.arange(d['phi_solid'].size).reshape(d['phi_solid'].shape) % 5 == 0, -1.0, 1.0)
    good, why = vof.supported(b)
    check('VOF refused: phi_solid <= 0 at some points (%s)' % why[:40], 0.0 if not good else 1.0, 0.0)
    b = dict(d)
    b['ebqe_phi_s'] = -np.ones_like(d['ebqe_phi_s'])
    check('VOF refused: ebqe_phi_s <= 0', 0.0 if not vof.supported(b)[0] else 1.0, 0.0)
    b = dict(d)
    b['useExact'] = 1
    good, why = vof.supported(b)
    check('VOF refused: useExact with a fixture lacking the ghost penalty\'s data (%s)' % why[:48], 0.0 if not good else 1.0, 0.0)
    b = dict(d)
    b['phi_solid'] = -np.ones_like(d['phi_solid'])
    check('NCLS: phi_solid is not read (answered)', 0.0 if ncls.supported(b)[0] else 1.0, 0.0)


def eb_csr(d):
    """csrColumnOffsets_eb_u_u (nEB, 2, 2, nD, nD): the position of the column dof of (side t, dof j) in the row of (side s, dof i), from the matrix's own
    structure (MCorr.h / VOF.h u_u_nz; an exterior face has its (0, 0) block)."""
    l2g = d['mesh_l2g']
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    ebE = d['elementBoundaryElementsArray']
    nD = l2g.shape[1]
    out = np.zeros((len(ebE), 2, 2, nD, nD), dtype=int)
    for f in range(len(ebE)):
        for s in range(2):
            for t in range(2):
                if ebE[f, s] == -1 or ebE[f, t] == -1:
                    continue                    # an exterior face has the (0, 0) block only
                for i in range(nD):
                    cs = colind[rowptr[l2g[ebE[f, s], i]]:rowptr[l2g[ebE[f, s], i] + 1]]
                    for j in range(nD):
                        out[f, s, t, i, j] = np.where(cs == l2g[ebE[f, t], j])[0][0]
    return out.ravel()


def mcorr_solid():
    print('MCorr with a solid (mcorr_theta_solid + H_s per point + the ghost penalty + the active marks) vs proteus, cut-cell fixture')
    d = dict(np.load(os.path.join(HERE, 'mcorr_cut_damBreak_he0.05.npz')))
    r_fix = dict(np.load(os.path.join(HERE, 'rdls_damBreak_he0.05.npz')))
    for k in ('u_trial_trace_ref', 'exteriorElementBoundariesArray', 'dS_ref'):
        d[k] = r_fix[k]
    res, jac = engine_driver.make(adrh, 'mcorr')
    nN, nS = d['mesh_dof'].shape[0], d['mesh_l2g'].shape[1] - 1
    nExt = len(d['exteriorElementBoundariesArray'])
    outs = ('q_u', 'q_r', 'q_n', 'isActiveR', 'isActiveDOF', 'isActiveElement')
    a = arguments(d, d['u_dof'], outs)
    a['csrColumnOffsets_eb_u_u'] = eb_csr(d)
    a['ebqe_u'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1]))
    a['ebqe_n'] = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))
    good, why = res.supported(a, 0)
    check('supported (a cut solid under useExact_s): %s' % why, 0.0 if good else 1.0, 0.0)
    res(a, 0)
    scale = np.abs(d['out_globalResidual']).max()
    tol = 1e-10        # through the moment fit of degree 4 (see mcorr_solid_test.py)
    check('residual with the solid (of |R|)', np.abs(a['globalResidual'] - d['out_globalResidual']).max() / scale, tol)
    for k in ('isActiveR', 'isActiveDOF', 'isActiveElement'):
        check('%s: proteus\'s marks' % k, np.abs(np.asarray(a[k], float) - d['out_' + k]).max(), 0.0)
    check('some elements are inactive, some active', 0.0 if 0 < a['isActiveElement'].sum() < len(a['isActiveElement']) else 1.0, 0.0)
    for k in ('q_u', 'q_r'):
        check('%s' % k, rel(a[k], d['out_' + k]), 1e-10)
    check('q_n', rel(a['q_n'][..., :nS], d['out_q_n'][..., :nS]), 1e-10)
    jac(a, 0)
    check('jacobian with the solid (ghost penalty included)', rel(a['globalJacobian'], d['out_globalJacobian']), 1e-10)
    b = dict(a)
    b['useExact_s'] = 0
    check('refused: a cut solid without useExact_s', 0.0 if not res.supported(b, 0)[0] else 1.0, 0.0)
    check('refused: MCorr useExact together with a solid', 0.0 if not res.supported(a, 1)[0] else 1.0, 0.0)


if __name__ == '__main__':
    rdls()
    mcorr()
    mcorr_solid()
    vof_solid()
    scalar_solid_refusal()
    mcorr_exact()
    mcorr_exact_porous_3d()
    exact_functor_is_the_regularized_one()
    points()
    print('PASS' if ok_all else 'FAIL')
    sys.exit(0 if ok_all else 1)
