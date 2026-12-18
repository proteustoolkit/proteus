"""The generated flow functor in the ASGS template (vms.h) against proteus's RANS2P2D kernel and against itself.

The functor is generated from ymf's two-phase dam break spec (the flow sub-problem: three equations, ASGS) by generator/generate.py;
rans2p.h is the hand-written reference that already matches proteus to 3e-16 on the damBreakLevelSet fixture. Needs
``sh build.sh gen`` (module adrh_gen). Checks:

1. Element by element, then assembled, on the fixture (rans2p_damBreak_he0.05.npz: proteus's first RANS2P Newton iteration at
   t = 0.063, 733 triangles): the generated functor with the spec's inertia form and proteus's viscosity mixing law
   (`flow_proteus`) against proteus's residual and Jacobian, block by block (rows and columns p, u, v); the point outputs;
   elements + the engine's exterior faces (not generated) against proteus's full residual and Jacobian; one Newton step.
2. What the spec as written gives: its viscosity mixing law (mu = rho_w nu_w (1 - chi) + rho_a nu_a chi) is not proteus's
   (mu = rho nu, both mixed), so the blocks differ on the elements the interface crosses and on no other; the conservative inertia
   form as written is a different discretization and is checked for consistency (Jacobian against differences of the residual).
3. Subgrid lagging as the theory says: with v_sge equal to the iterate, lagged and unlagged residuals coincide; the lagged Jacobian
   is the Picard one (the derivative of the residual with v_sge held), the unlagged exact Jacobian is the derivative of the residual
   with the subgrid velocity differentiated, and they differ by the term the lag drops; the unlagged Newton iteration converges
   quadratically, the Picard one linearly.

Usage: vms_test.py [fixture.npz]
"""
import os
import sys

import numpy as np
import scipy.sparse.linalg as spla

os.environ.setdefault('ADRH_MODULE', 'adrh_gen')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rans2p_test as rt          # noqa: E402  (the hand-written reference's helpers)

adrh = rt.adrh
TOL = 1e-12
COMPS = ('v_0', 'v_1', 'p')            # the generated functor's order (the spec's components)
PERM = [2, 0, 1]                      # proteus's (p, u, v) as indices into COMPS
ok_all = True


def say(*a):
    print(*a)


def check(name, err, tol=TOL):
    global ok_all
    good = bool(err <= tol)
    ok_all &= good
    say('  %-62s %.2e  %s' % (name, err, 'ok' if good else 'FAIL'))


def fields(d, clamp=False, sge=None, nd_last=None, porous=False):
    """The generated functor's per-point inputs for the fixture: chi_h, [theta (a porous functor: proteus's q_porosity)], dV_last, beta_c,
    nu_sc,c (last step), v_sge."""
    nS = d['mesh_l2g'].shape[1] - 1
    vf = np.clip(d['vf'], 0.0, 1.0) if clamp else d['vf']
    cols = [vf[..., None]] + ([np.asarray(d['q_porosity'])[..., None]] if porous else []) + [d['q_dV_last'][..., None], d['q_mom_u_acc_beta_bdf'][..., None], d['q_mom_v_acc_beta_bdf'][..., None],
            (d['q_numDiff_u_last'] if nd_last is None else nd_last[0])[..., None],
            (d['q_numDiff_v_last'] if nd_last is None else nd_last[1])[..., None],
            (d['q_velocity_sge'][..., :nS] if sge is None else sge)]
    return np.ascontiguousarray(np.concatenate(cols, axis=-1))


def vms(d, kernel, dofs=None, params=None, **kw):
    """R (nE, 3, nD) and J (nE, 3, nD, 3, nD) in the order (p, u, v) of proteus, from the generated functor."""
    l2g, nodes = d['mesh_l2g'], d['mesh_dof']
    dofs = (d['p_dof'], d['u_dof'], d['v_dof']) if dofs is None else dofs
    ue = np.stack([x[l2g] for x in dofs], axis=1)[:, [1, 2, 0]]                   # (v_0, v_1, p)
    p = [float(d[k]) for k in ('alphaBDF', 'Ct_sge', 'Cd_sge', 'hFactor', 'MOMENTUM_SGE', 'PRESSURE_SGE', 'VELOCITY_SGE')] + [0.0]
    if params:
        p = [params.get(i, v) for i, v in enumerate(p)]
    R, J, qv, qnd, qcfl = adrh.vms_element(kernel, 2, nodes[l2g], np.ascontiguousarray(ue), np.ascontiguousarray(d['x_ref'][:, :2]),
                                           d['dV_ref'], fields(d, porous=kernel.startswith('porous_'), **kw), d['elementDiameter'], np.array(p))
    R = R[:, PERM]
    J = J[:, PERM][:, :, :, PERM]
    return R, J, qv, qnd, qcfl


def face_fields(d, sel=slice(None), clamp=True, porous=False):
    """The generated faces' per-point inputs on the fixture's exterior faces (vms_faces.h's VMSFaceFields): the functor's reads (chi_h,
    bounded to [0, 1] as proteus's kernel does), then the boundary data in the order isDOF_p, isAdvFlux_p, bc_p, bc_flux_mass and, per
    velocity component, isDOF, isAdvFlux, isDiffFlux, bc, bc_flux_adv, bc_flux_diff."""
    vf = d['ebqe_vf_ext'][sel]
    cols = [np.clip(vf, 0.0, 1.0) if clamp else vf] + ([d['ebqe_porosity_ext'][sel]] if porous else []) + [d['isDOFBoundary_p'][sel], d['isAdvectiveFluxBoundary_p'][sel], d['ebqe_bc_p_ext'][sel],
            d['ebqe_bc_flux_mass_ext'][sel]]
    comps = 'uv'
    for key in ('isDOFBoundary_%s', 'isAdvectiveFluxBoundary_%s', 'isDiffusiveFluxBoundary_%s', 'ebqe_bc_%s_ext', 'ebqe_bc_flux_mom_%s_adv_ext',
                'ebqe_bc_flux_%s_diff_ext'):
        cols += [d[key % c][sel] for c in comps]
    return np.ascontiguousarray(np.stack([np.asarray(c, dtype=float) for c in cols], axis=-1))


def faces(d, kernel, ebN=None, dofs=None, ff=None, C_b=None):
    """The generated exterior faces (vms_faces.h) of the faces `ebN` (default: the fixture's exterior faces) in the order (p, u, v)
    of proteus: eN, R (nF, 3, nD), J (nF, 3, nD, 3, nD), the mass flux (nF, nQf) and the face velocity (nF, nQf, nS)."""
    l2g, nodes = d['mesh_l2g'], d['mesh_dof']
    nS = l2g.shape[1] - 1
    ebN = d['exteriorElementBoundariesArray'] if ebN is None else ebN
    dofs = (d['p_dof'], d['u_dof'], d['v_dof']) if dofs is None else dofs
    eN = d['elementBoundaryElementsArray'][ebN, 0]
    k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
    ue = np.ascontiguousarray(np.stack([x[l2g[eN]] for x in dofs], axis=1)[:, [1, 2, 0]])
    xi = np.ascontiguousarray(d['vel_trial_trace_ref'][:, :, 1:])
    ff = face_fields(d, porous=kernel.startswith('porous_')) if ff is None else ff
    R, J, flux, vel = adrh.vms_faces(kernel, nS, nodes[l2g[eN]], ue, k, xi, d['dS_ref'], ff,
                                     np.array([float(d['C_b']) if C_b is None else C_b]))
    return eN, R[:, PERM], J[:, PERM][:, :, :, PERM], flux, vel


def blocks(a, b, scale=None):
    """The largest difference of each (row component, column component) block of J (nE, nc, nD, nc, nD), relative to that block's
    largest entry of b (and the whole matrix's largest: `scale`)."""
    out = {}
    names = 'puvw'[:a.shape[1]]
    for i, ri in enumerate(names):
        for j, cj in enumerate(names):
            blk = np.abs(a[:, i, :, j, :] - b[:, i, :, j, :]).max()
            mx = np.abs(b[:, i, :, j, :]).max()
            out[ri + cj] = (blk / mx if mx > 0 else blk, blk / scale)
    return out


def rel(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def load(argv):
    path = argv[0] if argv else os.path.join(HERE, 'rans2p_damBreak_he0.05.npz')
    d = dict(np.load(path))
    rt.check_configuration(d)
    return d


def against_proteus(d):
    say('1. generated flow (nonconservative inertia, proteus viscosity law) vs proteus RANS2P2D (fixture t=%.4f, %d elements)'
        % (float(d['t']), d['mesh_l2g'].shape[0]))
    R0, J0, qv0, qnd0, qcfl0 = rt.element_terms(d)         # the hand-written reference (matches proteus to 3e-16)
    R, J, qv, qnd, qcfl = vms(d, 'flow_proteus')
    r, Jg = rt.assemble(d, R, J)
    n = len(r)
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    import scipy.sparse as sp
    Jp = sp.csr_matrix((d['out_elem_globalJacobian'], colind, rowptr), shape=(n, n))
    re = d['out_elem_globalResidual']
    sJ = np.abs(J0).max()
    say('  per element, against rans2p.h (itself equal to proteus):')
    check('residual, per element (all components)', rel(R, R0))
    for k, name in enumerate('puv'):
        check('  residual block %s' % name, rel(R[:, k], R0[:, k]))
    check('jacobian, per element', np.abs(J - J0).max() / sJ)
    for key, (b, w) in blocks(J, J0, sJ).items():
        check('  jacobian block %s (rel. to the block; to the matrix %.1e)' % (key, w), b)
    check('q_velocity', rel(qv, qv0))
    check('q_numDiff (next lagged viscosity)', rel(qnd, qnd0))
    check('q_cfl', rel(qcfl, qcfl0))
    say('  assembled, against proteus (the fixture):')
    check('residual, element integrals', rel(r, re))
    check('jacobian, element integrals', abs(Jg - Jp).max() / abs(Jp).max())
    # elements + the engine's exterior faces (hand-written: the faces are not generated)
    dofs = (d['p_dof'], d['u_dof'], d['v_dof'])
    eN, Rf, Jf, flux, vel = rt.face_terms(d, dofs)
    rf, Jfg = rt.assemble(d, Rf, Jf, eN)
    rF, JF = r + rf, (Jg + Jfg).tocsr()
    Jfull = sp.csr_matrix((d['out_globalJacobian'], colind, rowptr), shape=(n, n))
    check('residual, generated elements + exterior faces', rel(rF, d['out_globalResidual']))
    check('jacobian, generated elements + exterior faces', abs(JF - Jfull).max() / abs(Jfull).max())
    comps = ('p', 'u', 'v')
    idx = [int(d['offset_' + c]) + int(d['stride_' + c]) * np.arange(len(d[c + '_dof'])) for c in comps]
    x, x_next = np.zeros(n), np.zeros(n)
    for i, c in zip(idx, comps):
        x[i], x_next[i] = d[c + '_dof'], d[c + '_next']
    x_new = x - spla.spsolve(JF.tocsc(), rF)
    check('one Newton step: next iterate', rel(x_new, x_next))
    return R0, J0


def spec_as_written(d, R0, J0):
    say('2. the spec as written')
    R, J = vms(d, 'flow_nc')[:2]
    vf = d['vf']
    interface = ((vf > 0) & (vf < 1)).any(axis=1)
    say('  %d of %d elements have an interface point' % (interface.sum(), len(interface)))
    check('spec viscosity law: elements without an interface point: residual', rel(R[~interface], R0[~interface]), 1e-13)
    check('spec viscosity law: elements without an interface point: jacobian',
          np.abs(J[~interface] - J0[~interface]).max() / np.abs(J0).max(), 1e-13)
    diff = np.abs(R[interface] - R0[interface]).max() / np.abs(R0).max()
    dJ = np.abs(J[interface] - J0[interface]).max() / np.abs(J0).max()
    say('  interface elements, spec vs proteus (the mixing laws differ: not a failure): residual %.2e, jacobian %.2e' % (diff, dJ))
    ok = diff > 1e-8
    global ok_all
    ok_all &= ok
    say('  %-62s %s' % ('the viscosity mixing laws do differ at the interface', 'ok' if ok else 'FAIL'))
    # the conservative form, consistency only: J against differences of the residual
    Rc, Jc = vms(d, 'flow')[:2]
    fd_check(d, 'flow', 'conservative inertia (as written), J vs central differences of R', n=6)


def fd_check(d, kernel, label, n=6, eps=1e-6, tol=5e-8, **kw):
    """The Jacobian of a few elements against central differences of the residual (inputs per point held)."""
    l2g = d['mesh_l2g']
    rng = np.random.default_rng(1)
    sel = rng.choice(l2g.shape[0], n, replace=False)
    base = [d['p_dof'], d['u_dof'], d['v_dof']]
    worst = 0.0
    for e in sel:
        nodes = l2g[e]
        _, J, *_ = vms(d, kernel, **kw)
        for ci in range(3):
            for b in range(3):
                dp = [x.copy() for x in base]
                dm = [x.copy() for x in base]
                dp[ci][nodes[b]] += eps
                dm[ci][nodes[b]] -= eps
                Rp = vms(d, kernel, dofs=dp, **kw)[0][e]
                Rm = vms(d, kernel, dofs=dm, **kw)[0][e]
                col = (Rp - Rm) / (2 * eps)
                worst = max(worst, np.abs(col - J[e][:, :, ci, b]).max() / max(np.abs(J[e]).max(), 1e-300))
    check(label, worst, tol)


def lagging(d):
    say('3. subgrid lagging (ASGS: `lagged: true` in the spec lags the subgrid velocity to the previous step)')
    # the lagged functor reads v_sge; the unlagged one takes the iterate's velocity (as proteus's v_last aliases q_velocity)
    sge = d['q_velocity_sge'][..., :2]
    u_it = d['out_q_velocity'][..., :2]
    R_l = vms(d, 'flow_proteus', sge=u_it)                      # lagged to v_sge = the iterate's own velocity
    R_u = vms(d, 'flow_unlagged', params={7: 0.0})              # unlagged, the iterate as a constant (Picard)
    # the unlagged functor evaluates the subgrid state at the current iterate's quadrature-point velocity, which is not out_q_velocity
    # (that is the velocity of the iterate proteus ran with, the same dofs): they agree to rounding
    check('lagged with v_sge = the iterate vs unlagged: residual', rel(R_l[0], R_u[0]))
    check('lagged with v_sge = the iterate vs unlagged (Picard): jacobian', rel(R_l[1], R_u[1]))
    R_x = vms(d, 'flow_unlagged', params={7: 1.0})
    check('exact unlagged vs Picard: same residual', rel(R_x[0], R_u[0]))
    dj = np.abs(R_x[1] - R_u[1]).max() / np.abs(R_u[1]).max()
    say('  exact unlagged Jacobian differs from the lagged (Picard) one by %.2e (the derivative of a* and tau, which the lag drops)' % dj)
    global ok_all
    ok_all &= dj > 1e-3
    say('  %-62s %s' % ('the lag drops a term of the Jacobian', 'ok' if dj > 1e-3 else 'FAIL'))
    fd_check(d, 'flow_proteus', 'lagged: J vs central differences of R (v_sge held)', n=6)
    fd_check(d, 'flow_unlagged', 'unlagged exact: J vs central differences of R (a*, tau differentiated)', n=6, tol=1e-6,
             params={7: 1.0})
    newton_theory(d)
    return dj


def newton(d, kernel, params, sge=None, its=7):
    """Newton's method on the assembled flow problem of the fixture's time level (generated elements + the engine's exterior
    faces), from proteus's iterate. Returns the solution and the residual norms. The unlagged functor takes the subgrid velocity from
    the iterate; the lagged one reads `sge` (nu_sc of the last step, BDF history and dV_last are the fixture's)."""
    import scipy.sparse as sp
    comps = ('p', 'u', 'v')
    idx = [int(d['offset_' + c]) + int(d['stride_' + c]) * np.arange(len(d[c + '_dof'])) for c in comps]
    n = len(d['out_globalResidual'])
    x = np.zeros(n)
    for i, c in zip(idx, comps):
        x[i] = d[c + '_dof']
    hist = []
    for _ in range(its):
        dofs = tuple(x[i] for i in idx)
        R, J = vms(d, kernel, dofs=dofs, params=params, sge=sge)[:2]
        r, Jg = rt.assemble(d, R, J)
        eN, Rf, Jf, _, _ = rt.face_terms(d, dofs)
        rf, Jfg = rt.assemble(d, Rf, Jf, eN)
        r = r + rf
        hist.append(np.linalg.norm(r))
        x = x - spla.spsolve((Jg + Jfg).tocsc(), r)
    return x, hist


def newton_theory(d):
    say('  Newton on the assembled time level (the fixture\'s BDF history), residual norms by iteration:')
    sge0 = d['q_velocity_sge'][..., :2]
    x_l, h_l = newton(d, 'flow_proteus', None, sge=sge0)
    x_p, h_p = newton(d, 'flow_unlagged', {7: 0.0})
    x_x, h_x = newton(d, 'flow_unlagged', {7: 1.0})
    for name, h in (('lagged (v_sge of the last step), exact in what it holds', h_l), ('unlagged, Picard (a*, tau frozen at the iterate)', h_p),
                    ('unlagged, exact (a*, tau differentiated)', h_x)):
        say('    %-58s %s' % (name, ' '.join('%.1e' % v for v in h)))
    global ok_all
    for name, h in (('lagged', h_l), ('unlagged exact', h_x)):
        good = h[4] < 1e-9 * h[0]
        ok_all &= good
        say('    %-58s %s' % (name + ': converged to 1e-9 of the first residual in 4 steps (quadratic)', 'ok' if good else 'FAIL'))
    ratios = [h_p[i + 1] / h_p[i] for i in range(1, 5)]
    good = h_p[4] > 1e-9 * h_p[0] and min(ratios) > 1e-3
    ok_all &= good
    say('    unlagged Picard: linear, ratios %s %s' % (' '.join('%.2f' % r for r in ratios), 'ok' if good else 'FAIL'))
    # the lagged and unlagged problems have different solutions, and the lagged one is the unlagged one at its fixed point
    rel_diff = np.abs(x_l - x_x).max() / np.abs(x_x).max()
    say('    solution, lagged (last step\'s v_sge) vs unlagged: %.2e apart (they solve different problems)' % rel_diff)
    ok_all &= rel_diff > 1e-8
    comps = ('p', 'u', 'v')
    idx = [int(d['offset_' + c]) + int(d['stride_' + c]) * np.arange(len(d[c + '_dof'])) for c in comps]
    dofs = tuple(x_x[i] for i in idx)
    sge_fixed = vms(d, 'flow_unlagged', dofs=dofs, params={7: 1.0})[2]            # the unlagged solution's own q_velocity
    x_f, h_f = newton(d, 'flow_proteus', None, sge=sge_fixed)
    fp = np.abs(x_f - x_x).max() / np.abs(x_x).max()
    check('lagged with v_sge = the unlagged solution\'s velocity gives the unlagged solution', fp, 1e-9)


def tets(nE=40, seed=7):
    """Random tetrahedra with a random state, 4-point quadrature: the nodes, quadrature, and the inputs both kernels take."""
    rng = np.random.default_rng(seed)
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    X = ref[None] * rng.uniform(0.05, 0.2, (nE, 1, 1)) + rng.normal(scale=0.01, size=(nE, 4, 3))
    a = 0.1381966011250105
    qp = np.array([[a, a, a], [1 - 3 * a, a, a], [a, 1 - 3 * a, a], [a, a, 1 - 3 * a]])
    qw = np.full(4, 1.0 / 24.0)
    det = np.abs(np.linalg.det(X[:, 1:] - X[:, :1]))
    nQ = 4
    f = dict(vf=np.clip(rng.uniform(-0.2, 1.2, (nE, nQ)), 0.0, 1.0), dV_last=det[:, None] * qw[None] * rng.uniform(0.98, 1.02, (nE, nQ)),
             beta=rng.normal(size=(nE, nQ, 3)), nd=rng.uniform(0.0, 0.05, (nE, nQ, 3)), sge=rng.normal(size=(nE, nQ, 3)))
    f['vf'][::5] = 1.0
    f['vf'][1::5] = 0.0
    return X, qp, qw, rng.normal(size=(nE, 4, 4)), f, 0.2 * np.ones(nE)


def three_dimensions():
    say('4. 3D: the generated functor (spec read in 3D) against the hand-written rans2p.h on random tetrahedra, and its Jacobian')
    X, qp, qw, ue, f, h = tets()
    nE = X.shape[0]
    alpha, Ct, Cd = 31.25, 4.0, 36.0
    hand_fields = np.concatenate([f['vf'][..., None], np.ones((nE, 4, 1)), f['dV_last'][..., None], f['beta'], f['nd'], f['sge']], axis=-1)
    params = [998.2, 1.004e-6, 1.205, 1.5e-5, 0.0, -9.8, 0.0, alpha, Ct, Cd, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    R0, J0 = adrh.rans2p_element(3, X, np.ascontiguousarray(ue), qp, qw, np.ascontiguousarray(hand_fields), h, np.array(params))[:2]
    gen_fields = np.ascontiguousarray(np.concatenate([f['vf'][..., None], f['dV_last'][..., None], f['beta'], f['nd'], f['sge']], axis=-1))

    def gen(kernel, ue_, exact=0.0, sge=None):
        fl = gen_fields if sge is None else np.ascontiguousarray(np.concatenate([gen_fields[..., :11], sge], axis=-1))
        R, J, qv, qnd, qcfl = adrh.vms_element(kernel, 3, X, np.ascontiguousarray(ue_[:, [1, 2, 3, 0]]), qp, qw, fl, h,
                                               np.array([alpha, Ct, Cd, 1.0, 1.0, 1.0, 1.0, exact]))
        perm = [3, 0, 1, 2]
        return R[:, perm], J[:, perm][:, :, :, perm], qv, qnd, qcfl
    R, J, qv, qnd, qcfl = gen('flow_proteus', ue)
    check('3D residual, generated vs hand-written (random tets)', rel(R, R0))
    check('3D jacobian, generated vs hand-written', np.abs(J - J0).max() / np.abs(J0).max())
    for key, (b, w) in blocks(J, J0, np.abs(J0).max()).items():
        check('  3D jacobian block %s' % key, b)
    # lagged: the Jacobian is the derivative of the residual with v_sge held; unlagged exact: with v_sge differentiated
    for kernel, exact, label in (('flow_proteus', 0.0, 'lagged'), ('flow_unlagged', 1.0, 'unlagged exact')):
        sge = None
        eps = 1e-6
        worst = 0.0
        _, Jk = gen(kernel, ue, exact)[:2]
        for ci in range(4):
            for b in range(4):
                up, um = ue.copy(), ue.copy()
                up[:, ci, b] += eps
                um[:, ci, b] -= eps
                col = (gen(kernel, up, exact)[0] - gen(kernel, um, exact)[0]) / (2 * eps)
                worst = max(worst, np.abs(col - Jk[:, :, :, ci, b]).max() / np.abs(Jk).max())
        check('3D %s: jacobian vs central differences of the residual' % label, worst, 1e-6)


def porosity(d):
    """RANS2P's porosity (C19 close-out): the functor `porous_flow_proteus` (ymf's porous spec, theta a per-point read of the driver: proteus's
    q_porosity and ebqe_porosity_ext) against the hand-written rans2p.h (which carries the porosity as a field), on the fixture with a porosity
    varying over the points (0.5 to 1) and over the faces; theta = 1 is `flow_proteus` to rounding (the factor theta = 1 is multiplied in a different order); and in 3D on random tetrahedra. The
    porous spec writes theta grad p as a Hamiltonian (not a divergence) and the continuity row div(theta v): the template reads both."""
    say('5. RANS2P porosity: porous_flow_proteus vs the hand-written rans2p.h (theta varying), 2D fixture and 3D random tetrahedra')
    rng = np.random.default_rng(5)
    dp = dict(d)
    dp['q_porosity'] = rng.uniform(0.5, 1.0, d['q_porosity'].shape)
    dp['ebqe_porosity_ext'] = rng.uniform(0.5, 1.0, d['ebqe_porosity_ext'].shape)
    R0, J0, qv0, qnd0, qcfl0 = rt.element_terms(dp)
    R, J, qv, qnd, qcfl = vms(dp, 'porous_flow_proteus')
    check('2D porous: residual vs rans2p.h', rel(R, R0))
    check('2D porous: jacobian vs rans2p.h', np.abs(J - J0).max() / np.abs(J0).max())
    for key, (b, w) in blocks(J, J0, np.abs(J0).max()).items():
        check('  2D porous jacobian block %s' % key, b)
    check('2D porous: q_numDiff, q_cfl', max(rel(qnd, qnd0), rel(qcfl, qcfl0)))
    # theta = 1 is the plain functor, bitwise
    one = dict(d)
    one['q_porosity'] = np.ones_like(d['q_porosity'])
    Rb, Jb = vms(one, 'porous_flow_proteus')[:2]
    Ra, Ja = vms(one, 'flow_proteus')[:2]
    check('2D theta = 1: porous_flow_proteus = flow_proteus (R, J)', max(np.abs(Rb - Ra).max(), np.abs(Jb - Ja).max()))
    # the exterior faces
    dofs = (d['p_dof'], d['u_dof'], d['v_dof'])
    eN0, Rf0, Jf0, flux0, vel0 = rt.face_terms(dp, dofs)
    eN, Rf, Jf, flux, vel = faces(dp, 'porous_flow_proteus', ff=face_fields(dp, porous=True))
    check('2D porous faces: residual vs rans2p.h', rel(Rf, Rf0))
    check('2D porous faces: jacobian vs rans2p.h', np.abs(Jf - Jf0).max() / np.abs(Jf0).max())
    check('2D porous faces: mass flux and face velocity', max(rel(flux, flux0), rel(vel, vel0)))
    # 3D random tetrahedra
    X, qp, qw, ue, f, h = tets()
    nE = X.shape[0]
    th = rng.uniform(0.5, 1.0, (nE, 4))
    alpha, Ct, Cd = 31.25, 4.0, 36.0
    hand_fields = np.concatenate([f['vf'][..., None], th[..., None], f['dV_last'][..., None], f['beta'], f['nd'], f['sge']], axis=-1)
    params = [998.2, 1.004e-6, 1.205, 1.5e-5, 0.0, 0.0, -9.8, alpha, Ct, Cd, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    R0, J0 = adrh.rans2p_element(3, X, np.ascontiguousarray(ue), qp, qw, np.ascontiguousarray(hand_fields), h, np.array(params))[:2]
    gf = np.ascontiguousarray(np.concatenate([f['vf'][..., None], th[..., None], f['dV_last'][..., None], f['beta'], f['nd'], f['sge']], axis=-1))
    R, J = adrh.vms_element('porous_flow_proteus', 3, X, np.ascontiguousarray(ue[:, [1, 2, 3, 0]]), qp, qw, gf, h,
                            np.array([alpha, Ct, Cd, 1.0, 1.0, 1.0, 1.0, 0.0]))[:2]
    perm = [3, 0, 1, 2]
    R, J = R[:, perm], J[:, perm][:, :, :, perm]
    # (gravity along z in the hand-written parameters, along y in this generated input: the 2D spec's second axis; compare with y)
    params[4:7] = [0.0, -9.8, 0.0]
    R0, J0 = adrh.rans2p_element(3, X, np.ascontiguousarray(ue), qp, qw, np.ascontiguousarray(hand_fields), h, np.array(params))[:2]
    check('3D porous: residual vs rans2p.h', rel(R, R0))
    check('3D porous: jacobian vs rans2p.h', np.abs(J - J0).max() / np.abs(J0).max())


def main(argv):
    say('vms_test: generated flow functor, ASGS template (module %s)' % os.environ['ADRH_MODULE'])
    d = load(argv)
    R0, J0 = against_proteus(d)
    spec_as_written(d, R0, J0)
    lagging(d)
    three_dimensions()
    porosity(d)
    say('PASS' if ok_all else 'FAIL')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
