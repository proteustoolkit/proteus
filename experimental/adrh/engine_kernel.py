"""RANS2P's residual and Jacobian calls (the 2D kernel's `calculateResidual(args)` / `calculateJacobian(args)`) answered by the engine:
the generated flow functor in vms.h for the element integrals (vms_test.vms: spec's inertia form, proteus's viscosity law) and the
exterior faces of the same functor (vms_faces.h: generated from the spec's boundary declaration; ENGINE_FACES=hand takes rans2p.h's
hand-written ones instead) for the boundary terms, from the arguments proteus hands the kernel (recorded by engine_run.py's
ArgumentsDict). Used by engine_run.py; make(vt, rt, kernel) returns (residual, jacobian), each taking the recorded
arguments of one call and doing what the C++ kernel does to its output arrays:

  residual:  globalResidual (+=; proteus zeroes it), elementResidual_p_save, q_velocity, q_numDiff_u/v/w, q_cfl, q_rho, ebqe_velocity,
             flux, the isActive* flags (1: no solid).
  jacobian:  globalJacobian (+=, in proteus's CSR through the csrRowIndeces_/csrColumnOffsets_ block maps).
What it does not write: numerical_viscosity (only for use_numerical_viscosity), netForces_*, netMoments, wettedAreas (the force
and wetted-area histories of the deck), the analytic-error norms. The volume fraction is bounded to [0, 1] before the functor sees
it (proteus's kernel does; the spec's density is linear in chi, so the bound is the driver's: an ask for the spec).
"""
import os

import numpy as np

COMPS = ('p', 'u', 'v')


def make(vt, rt, kernel):
    adrh = rt.adrh
    seen = {'checked': False}

    def check_configuration(d):
        """What rans2p.h leaves out must be zero (or off), as rans2p_test.check_configuration checks it on a fixture; here on every
        call's arguments (faces with a boundary flag below 1 are the partitioner's, skipped as the kernel skips them)."""
        zero = ('q_dragAlpha', 'q_dragBeta', 'q_mass_source', 'forcex', 'forcey', 'q_eddy_viscosity_last', 'mesh_velocity_dof')
        for k in zero:
            assert not np.any(d[k]), k
        flags = {'NONCONSERVATIVE_FORM': 1.0, 'MOVING_DOMAIN': 0.0, 'useRBLES': 0.0, 'PRESSURE_PROJECTION_STABILIZATION': 0.0,
                 'nParticles': 0, 'useExact': 0, 'turbulenceClosureModel': 0, 'useVF': 1.0, 'normalize_pressure': 0.0}
        for k, v in flags.items():
            assert float(d[k]) == v, (k, d[k])
        assert (d['phi_solid'] > 1.0).all() and d['ebqe_phi_s'].min() > 1.0
        assert (d['p_l2g'] == d['mesh_l2g']).all() and (d['vel_l2g'] == d['mesh_l2g']).all()
        for c in COMPS:
            assert set(np.unique(d['isDOFBoundary_' + c])) <= {0, 1}

    def point_volumes(d):
        """q_dV: |det J| times the reference weights, as the kernel's dV. P1 triangle (2D)."""
        l2g, X = d['mesh_l2g'], d['mesh_dof']
        x0, x1, x2 = X[l2g[:, 0]], X[l2g[:, 1]], X[l2g[:, 2]]
        det = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
        return np.abs(det)[:, None] * np.asarray(d['dV_ref'])[None, :]

    def start(d):
        if not seen['checked']:
            check_configuration(d)
            seen['checked'] = True
        # the kernel's own initialization of the volume history (a sentinel until the first call), then q_dV
        dV = point_volumes(d)
        last = d['q_dV_last']
        old = last <= -100
        last[old] = dV.reshape(last.shape)[old]
        d['q_dV'][:] = dV.reshape(d['q_dV'].shape)

    def porous(d):
        """The porosity is not 1 somewhere (proteus's q_porosity, ebqe_porosity_ext: the flow model's field): the `porous_flow_*` functors, whose
        porosity is a per-point read of the driver (ymf's `via: driver`); the plain ones state none."""
        return not (np.all(d['q_porosity'] == 1.0) and np.all(d['ebqe_porosity_ext'] == 1.0))

    def lags(d):
        """proteus's two lag arrays alias the current iterate's (q_velocity, q_numDiff_u) until each switches to lagging, and the C++
        kernel then reads what it has just written at the point: the subgrid velocity and the shock-capturing viscosity of the current
        iterate. The functor with the matching `lagged` words is used (the spec states `lagged: true`; the first steps are the delay)."""
        sub = not np.shares_memory(d['q_velocity_sge'], d['q_velocity'])
        sc = not np.shares_memory(d['q_numDiff_u_last'], d['q_numDiff_u'])
        name = {(True, True): kernel, (False, True): 'flow_unlagged', (False, False): 'flow_alias', (True, False): 'flow_sc_alias'}[(sub, sc)]
        return ('porous_' + name) if porous(d) else name

    def elements(d):
        return vt.vms(d, lags(d), clamp=True)

    def face_set(d):
        nExt = int(d['nExteriorElementBoundaries_global'])
        ebN_all = d['exteriorElementBoundariesArray'][:nExt]
        sel = np.where(d['boundaryFlags'][ebN_all] >= 1)[0]
        return ebN_all[sel], sel

    hand_faces = os.environ.get('ENGINE_FACES', 'generated') == 'hand'

    def faces(d, dofs):
        ebN, sel = face_set(d)
        if not hand_faces:
            assert float(d['useMetrics']) == 1.0 and float(d['eb_adjoint_sigma']) == 1.0, 'the spec states tau metric, form symmetric'
            eN, Rf, Jf, flux, vel = vt.faces(d, ('porous_' + kernel) if porous(d) else kernel, ebN=ebN, dofs=dofs, ff=vt.face_fields(d, sel, porous=porous(d)))
            return eN, ebN, sel, Rf, Jf, flux, vel
        l2g, nodes = d['mesh_l2g'], d['mesh_dof']
        nS = l2g.shape[1] - 1
        eN = d['elementBoundaryElementsArray'][ebN, 0]
        k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
        ue = np.stack([x[l2g[eN]] for x in dofs], axis=1)
        xi = np.ascontiguousarray(d['vel_trial_trace_ref'][:, :, 1:])
        nQf = d['ebqe_vf_ext'].shape[1]
        one = np.ones((len(ebN), nQf))
        cols = [d['ebqe_vf_ext'][sel], d['ebqe_porosity_ext'][sel], d['ebqe_penalty_ext'][sel], d['isDOFBoundary_p'][sel],
                d['isAdvectiveFluxBoundary_p'][sel], d['ebqe_bc_p_ext'][sel], d['ebqe_bc_flux_mass_ext'][sel],
                float(d['C_b']) * one, float(d['eb_adjoint_sigma']) * one]
        comps = 'uv'
        cols += [d['isDOFBoundary_' + c][sel] for c in comps] + [d['isAdvectiveFluxBoundary_' + c][sel] for c in comps]
        cols += [d['isDiffusiveFluxBoundary_' + c][sel] for c in comps] + [d['ebqe_bc_%s_ext' % c][sel] for c in comps]
        cols += [d['ebqe_bc_flux_mom_%s_adv_ext' % c][sel] for c in comps] + [d['ebqe_bc_flux_%s_diff_ext' % c][sel] for c in comps]
        ff = np.ascontiguousarray(np.stack([np.asarray(c, dtype=float) for c in cols], axis=-1))
        Rf, Jf, flux, vel = adrh.rans2p_faces(nS, nodes[l2g[eN]], np.ascontiguousarray(ue), k, xi, d['dS_ref'], ff, rt.params_of(d))
        return eN, ebN, sel, Rf, Jf, flux, vel

    def residual(d):
        start(d)
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        nS = nD - 1
        R, J, qv, qnd, qcfl = elements(d)
        r = d['globalResidual']
        save = np.zeros((nE, nD))
        save += R[:, 0]
        for ci, c in enumerate(COMPS):
            dof = int(d['offset_' + c]) + int(d['stride_' + c]) * l2g
            np.add.at(r, dof.ravel(), R[:, ci].ravel())
        dofs = (d['p_dof'], d['u_dof'], d['v_dof'])
        eN, ebN, sel, Rf, Jf, flux, vel = faces(d, dofs)
        for ci, c in enumerate(COMPS):
            dof = int(d['offset_' + c]) + int(d['stride_' + c]) * l2g[eN]
            np.add.at(r, dof.ravel(), Rf[:, ci].ravel())
        np.add.at(save, eN, Rf[:, 0])
        d['elementResidual_p_save'][:] = save.reshape(d['elementResidual_p_save'].shape)
        d['q_velocity'][..., :nS] = qv
        # the accumulation (u for the non-conservative form) and the mass flux at the points: the time integrator's m
        d['q_mom_u_acc'][:] = qv[..., 0].reshape(d['q_mom_u_acc'].shape)
        d['q_mom_v_acc'][:] = qv[..., 1].reshape(d['q_mom_v_acc'].shape)
        d['q_mass_adv'][..., :nS] = qv * np.asarray(d['q_porosity'])[..., None]       # the mass flux theta v
        for name in ('q_numDiff_u', 'q_numDiff_v', 'q_numDiff_w'):
            d[name][:] = qnd.reshape(d[name].shape)
        d['q_cfl'][:] = qcfl.reshape(d['q_cfl'].shape)
        H = np.clip(d['vf'], 0.0, 1.0)
        d['q_rho'][:] = (float(d['rho_0']) * (1.0 - H) + float(d['rho_1']) * H).reshape(d['q_rho'].shape)
        d['ebqe_velocity'][sel, :, :nS] = vel
        nQf = flux.shape[1]
        d['flux'].reshape(-1, nQf)[ebN] = flux
        for name in ('isActiveElement', 'isActiveDOF_p', 'isActiveDOF_vel', 'isActiveR'):
            d[name][:] = 1

    def jacobian(d):
        start(d)
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        R, J = elements(d)[:2]
        G = d['globalJacobian']
        for i, ci in enumerate(COMPS):
            for j, cj in enumerate(COMPS):
                rows = np.asarray(d['csrRowIndeces_%s_%s' % (ci, cj)]).reshape(nE, nD)
                cols = np.asarray(d['csrColumnOffsets_%s_%s' % (ci, cj)]).reshape(nE, nD, nD)
                np.add.at(G, (rows[:, :, None] + cols).ravel(), J[:, i, :, j, :].ravel())
        dofs = (d['p_dof'], d['u_dof'], d['v_dof'])
        eN, ebN, sel, Rf, Jf, flux, vel = faces(d, dofs)
        for i, ci in enumerate(COMPS):
            for j, cj in enumerate(COMPS):
                rows = np.asarray(d['csrRowIndeces_%s_%s' % (ci, cj)]).reshape(nE, nD)[eN]
                cols = np.asarray(d['csrColumnOffsets_eb_%s_%s' % (ci, cj)]).reshape(-1, 4, nD, nD)[ebN, 0]
                np.add.at(G, (rows[:, :, None] + cols).ravel(), Jf[:, i, :, j, :].ravel())

    return residual, jacobian
