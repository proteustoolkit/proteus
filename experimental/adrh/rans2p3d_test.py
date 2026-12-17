"""The engine's RANS2P in 3D (the hand-written rans2p.h and the generated flow functor, vms.h + vms_faces.h) against proteus's RANS2P
kernel (mprans/RANS2P.h, P1 tetrahedra: p, u, v, w) on the 3D dam break: the fixture for the engine plan's E2 (RANS2P in 3D runs).

The fixture (rans2p3d_damBreak_he0.4.npz, written by ``vof_capture.py OUT he=0.4 T=0.05 model=rans2p case=3d``) holds the first RANS2P
Newton iteration at t >= 0.05 of test/TwoPhaseFlow/damBreakLevelSet3D.py (RANS2P, VOF, NCLS, RDLS, MCorr; 988 tetrahedra, 272 nodes, 5-point
quadrature) as proteus ran it: the arguments its kernel was handed (only the ones the engine reads), its residual, CSR Jacobian and point and
boundary outputs, the same residual and Jacobian with the exterior faces switched off (the kernel called again with
nExteriorElementBoundaries_global = 0), and the next Newton iterate with proteus's residual there. Checks, for each of the two engines
(`hand`: rans2p.h; `generated`: the functor `flow_proteus` generated from ymf's dam break spec in 3D and the ASGS template):

* the configuration is the one the engines implement (what they leave out is zero in the deck);
* the element integrals alone (residual and Jacobian, pressure and three velocity components, interlaced as proteus numbers them)
  and the point outputs (velocity, the next shock-capturing viscosity, the CFL);
* elements plus exterior faces (weak boundary conditions) against proteus's full residual and Jacobian and the boundary outputs
  (the mass flux and ebqe_velocity);
* one Newton step with the engine's residual and Jacobian: the engine's residual at proteus's next iterate is proteus's.

Usage: rans2p3d_test.py [fixture.npz]    (needs adrh_gen: it takes the hand-written module's functions too)
"""
import importlib
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('ADRH_MODULE', 'adrh_gen')
adrh = importlib.import_module(os.environ['ADRH_MODULE'])
COMPS = ('p', 'u', 'v', 'w')
PERM = [3, 0, 1, 2]                      # the generated functor's (v_0, v_1, v_2, p) -> proteus's (p, u, v, w)
PARAMS = ('rho_0', 'nu_0', 'rho_1', 'nu_1', 'g', 'alphaBDF', 'Ct_sge', 'Cd_sge', 'C_dc', 'useMetrics', 'hFactor', 'useVF',
          'MOMENTUM_SGE', 'PRESSURE_SGE', 'VELOCITY_SGE')
TOL = 1e-12


def check_configuration(d):
    """What the engines leave out must be zero (or off) in the fixture."""
    for k in ('q_dragAlpha', 'q_dragBeta', 'q_mass_source', 'forcex', 'forcey', 'forcez', 'q_eddy_viscosity_last', 'mesh_velocity_dof'):
        assert not np.any(d[k]), k
    flags = {'NONCONSERVATIVE_FORM': 1.0, 'MOVING_DOMAIN': 0.0, 'useRBLES': 0.0, 'PRESSURE_PROJECTION_STABILIZATION': 0.0,
             'nParticles': 0, 'useExact': 0, 'turbulenceClosureModel': 0, 'useVF': 1.0, 'normalize_pressure': 0.0, 'useMetrics': 1.0}
    for k, v in flags.items():
        assert float(d[k]) == v, (k, d[k])
    assert (d['phi_solid'] > 1.0).all() and d['ebqe_phi_s'].min() > 1.0 and not np.any(d['ebqe_eddy_viscosity_last'])
    assert np.all(d['q_porosity'] == 1.0) and np.all(d['ebqe_porosity_ext'] == 1.0)
    l2g = d['mesh_l2g']
    assert l2g.shape[1] == 4 and (d['p_l2g'] == l2g).all() and (d['vel_l2g'] == l2g).all()
    ebN = d['exteriorElementBoundariesArray']
    assert (d['boundaryFlags'][ebN] >= 1).all() and (d['out_isActiveElement'] == 1).all()
    for c in COMPS:
        assert set(np.unique(d['isDOFBoundary_' + c])) <= {0, 1}
    assert [int(d['offset_' + c]) for c in COMPS] == [0, 1, 2, 3] and all(int(d['stride_' + c]) == 4 for c in COMPS)


def params_of(d):
    return np.concatenate([np.atleast_1d(np.asarray(d[k], dtype=float))[:3] if k == 'g' else [float(d[k])] for k in PARAMS])


def dofs_of(d):
    return tuple(d[c + '_dof'] for c in COMPS)


def point_fields(d, hand):
    # proteus's kernel bounds the volume fraction to [0, 1] (the spec's density is linear in it: the bound is the driver's)
    cols = [np.clip(d['vf'], 0.0, 1.0)[..., None]] + ([d['q_porosity'][..., None]] if hand else []) + [
        d['q_dV_last'][..., None], d['q_mom_u_acc_beta_bdf'][..., None], d['q_mom_v_acc_beta_bdf'][..., None],
        d['q_mom_w_acc_beta_bdf'][..., None], d['q_numDiff_u_last'][..., None], d['q_numDiff_v_last'][..., None],
        d['q_numDiff_w_last'][..., None], d['q_velocity_sge'][..., :3]]
    return np.ascontiguousarray(np.concatenate(cols, axis=-1))


def elements(d, dofs, hand):
    l2g, nodes = d['mesh_l2g'], d['mesh_dof']
    ue = np.ascontiguousarray(np.stack([x[l2g] for x in dofs], axis=1))
    qp, f = np.ascontiguousarray(d['x_ref'][:, :3]), point_fields(d, hand)
    if hand:
        return adrh.rans2p_element(3, nodes[l2g], ue, qp, d['dV_ref'], f, d['elementDiameter'], params_of(d))
    p = [float(d[k]) for k in ('alphaBDF', 'Ct_sge', 'Cd_sge', 'hFactor', 'MOMENTUM_SGE', 'PRESSURE_SGE', 'VELOCITY_SGE')] + [0.0]
    R, J, qv, qnd, qcfl = adrh.vms_element('flow_proteus_gz', 3, nodes[l2g], np.ascontiguousarray(ue[:, [1, 2, 3, 0]]), qp, d['dV_ref'], f,
                                           d['elementDiameter'], np.array(p))
    return R[:, PERM], J[:, PERM][:, :, :, PERM], qv, qnd, qcfl


def faces(d, dofs, hand):
    l2g, nodes = d['mesh_l2g'], d['mesh_dof']
    ebN = d['exteriorElementBoundariesArray']
    eN = d['elementBoundaryElementsArray'][ebN, 0]
    k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
    ue = np.ascontiguousarray(np.stack([x[l2g[eN]] for x in dofs], axis=1))
    xi = np.ascontiguousarray(d['vel_trial_trace_ref'][:, :, 1:])
    nF, nQf = d['ebqe_vf_ext'].shape
    one = np.ones((nF, nQf))
    vf = np.clip(d['ebqe_vf_ext'], 0.0, 1.0)
    bc = [d['isDOFBoundary_p'], d['isAdvectiveFluxBoundary_p'], d['ebqe_bc_p_ext'], d['ebqe_bc_flux_mass_ext']]
    comps = 'uvw'
    per = [d['isDOFBoundary_' + c] for c in comps] + [d['isAdvectiveFluxBoundary_' + c] for c in comps]
    per += [d['isDiffusiveFluxBoundary_' + c] for c in comps] + [d['ebqe_bc_%s_ext' % c] for c in comps]
    per += [d['ebqe_bc_flux_mom_%s_adv_ext' % c] for c in comps] + [d['ebqe_bc_flux_%s_diff_ext' % c] for c in comps]
    if hand:
        cols = [d['ebqe_vf_ext'], d['ebqe_porosity_ext'], d['ebqe_penalty_ext']] + bc + [float(d['C_b']) * one, float(d['eb_adjoint_sigma']) * one] + per
        ff = np.ascontiguousarray(np.stack([np.asarray(c, dtype=float) for c in cols], axis=-1))
        Rf, Jf, flux, vel = adrh.rans2p_faces(3, nodes[l2g[eN]], ue, k, xi, d['dS_ref'], ff, params_of(d))
        return eN, ebN, Rf, Jf, flux, vel
    ff = np.ascontiguousarray(np.stack([np.asarray(c, dtype=float) for c in [vf] + bc + per], axis=-1))
    Rf, Jf, flux, vel = adrh.vms_faces('flow_proteus_gz', 3, nodes[l2g[eN]], np.ascontiguousarray(ue[:, [1, 2, 3, 0]]), k, xi, d['dS_ref'], ff,
                                       np.array([float(d['C_b'])]))
    return eN, ebN, Rf[:, PERM], Jf[:, PERM][:, :, :, PERM], flux, vel


def assemble(d, R, J, eN=None):
    l2g = d['mesh_l2g'] if eN is None else d['mesh_l2g'][eN]
    nE, nD = l2g.shape
    dof = np.stack([int(d['offset_' + c]) + int(d['stride_' + c]) * l2g for c in COMPS], axis=1)
    n = len(d['out_globalResidual'])
    r = np.zeros(n)
    np.add.at(r, dof.ravel(), R.ravel())
    nc = len(COMPS)
    rows = np.broadcast_to(dof[:, :, :, None, None], (nE, nc, nD, nc, nD)).ravel()
    cols = np.broadcast_to(dof[:, None, None, :, :], (nE, nc, nD, nc, nD)).ravel()
    return r, sp.csr_matrix((J.ravel(), (rows, cols)), shape=(n, n))


def rel(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def full(d, dofs, hand):
    R, J = elements(d, dofs, hand)[:2]
    r, Jg = assemble(d, R, J)
    eN, ebN, Rf, Jf, flux, vel = faces(d, dofs, hand)
    rf, Jfg = assemble(d, Rf, Jf, eN)
    return r + rf, (Jg + Jfg).tocsr(), flux, vel


def run(d, hand):
    R, J, qv, qnd, qcfl = elements(d, dofs_of(d), hand)
    r, Jg = assemble(d, R, J)
    n = len(r)
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    Jp = sp.csr_matrix((d['out_elem_globalJacobian'], colind, rowptr), shape=(n, n))
    Jfull = sp.csr_matrix((d['out_globalJacobian'], colind, rowptr), shape=(n, n))
    re, rfull = d['out_elem_globalResidual'], d['out_globalResidual']
    rF, JF, flux, vel = full(d, dofs_of(d), hand)
    ebN = d['exteriorElementBoundariesArray']
    idx = [int(d['offset_' + c]) + int(d['stride_' + c]) * np.arange(len(d[c + '_dof'])) for c in COMPS]
    x, x_next = np.zeros(n), np.zeros(n)
    for i, c in zip(idx, COMPS):
        x[i], x_next[i] = d[c + '_dof'], d[c + '_next']
    r_next = full(d, tuple(x_next[i] for i in idx), hand)[0]
    x_new = x - spla.spsolve(JF.tocsc(), rF)
    return [
        ('residual, element integrals', rel(r, re)),
        ('jacobian, element integrals', abs(Jg - Jp).max() / abs(Jp).max()),
        ('jacobian entries inside the sparsity', abs(Jg - Jg.multiply(Jp != 0)).max() / abs(Jp).max()),
        ('q_velocity', rel(qv, d['out_q_velocity'][..., :3])),
        ('q_numDiff_u (next lagged viscosity)', rel(qnd, d['out_q_numDiff_u'])),
        ('q_cfl', rel(qcfl, d['out_q_cfl'])),
        ('residual, elements + exterior faces', rel(rF, rfull)),
        ('residual, the faces\' share', rel(rF - r, rfull - re)),
        ('jacobian, elements + exterior faces', abs(JF - Jfull).max() / abs(Jfull).max()),
        ('jacobian, the faces\' share', abs((JF - Jg) - (Jfull - Jp)).max() / abs(Jfull - Jp).max()),
        ('boundary mass flux', rel(flux, d['out_flux'].reshape(-1, flux.shape[1])[ebN])),
        ('ebqe_velocity', rel(vel, d['out_ebqe_velocity'][..., :3])),
        ('residual at proteus\'s next iterate', rel(r_next, d['out_residual_next'])),
        ('(info) the direct Newton step vs proteus\'s next iterate (proteus solves the system iteratively)', rel(x_new, x_next)),
    ]


def main(argv):
    path = argv[0] if argv else os.path.join(HERE, 'rans2p3d_damBreak_he0.4.npz')
    d = dict(np.load(path))
    check_configuration(d)
    ebN = d['exteriorElementBoundariesArray']
    print('RANS2P 3D engine vs proteus (RANS2P.h), damBreakLevelSet3D he=%g, t=%.4f, %d nodes, %d tetrahedra, %d exterior faces, %d unknowns; '
          '|R| %.2e (element integrals %.2e)' % (float(d['he']), float(d['t']), d['mesh_dof'].shape[0], d['mesh_l2g'].shape[0], len(ebN),
                                                  len(d['out_globalResidual']), np.abs(d['out_globalResidual']).max(),
                                                  np.abs(d['out_elem_globalResidual']).max()))
    ok = True
    for hand in (True, False):
        print(' %s:' % ('hand-written rans2p.h' if hand else 'generated flow_proteus (vms.h, vms_faces.h)'))
        for name, err in run(d, hand):
            good = err <= TOL or name.startswith('(info)')
            print('  %-42s %.2e  %s' % (name, err, 'ok' if good else 'FAIL'))
            ok &= good
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
