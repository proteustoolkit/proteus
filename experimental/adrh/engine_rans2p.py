"""RANS2P's residual and Jacobian calls in a real run, 2D and 3D: the kernel's `calculateResidual(args)` / `calculateJacobian(args)`
(proteus/kernels/RANS2P.h through `cRANS2P2D_base` and `cRANS2P_base`) answered by the generated flow functors (vms.h for the element
integrals, vms_faces.h for the exterior faces), from the arguments proteus hands the kernel (a dict of the call's arrays and scalars).
It plays the role engine_scalar.py and engine_level.py play for the level-set four; engine-2's C++ driver folds it in.

THE INTERFACE (narrow, so that the driver can take it over):

    residual, jacobian = engine_rans2p.make(adrh)         # adrh: the module with the generated functors (adrh_gen)
    ok, why = residual.supported(d)                       # (True, '') or (False, the refusal's name); decided per call
    residual(d)       writes what the C++ kernel writes (below), += into globalResidual (proteus zeroes it first)
    jacobian(d)       += into globalJacobian through the csr maps; d = the residual call's arrays, updated by the Jacobian call's own
    residual.stats    {'answered', 'refused': {why: n}, 'seconds', 'functor_seconds'} (the Jacobian's own in jacobian.stats)

Per call the engine reads: the dofs and old-iterate fields (p_dof, u_dof, ..., vf, q_porosity, q_dV_last, q_mom_*_acc_beta_bdf,
q_velocity_sge, q_numDiff_*_last), the mesh (mesh_dof, mesh_l2g, elementDiameter, the reference points and weights x_ref, dV_ref,
dS_ref, vel_trial_trace_ref), the exterior-face data (ebqe_*, isDOFBoundary_*, isAdvectiveFluxBoundary_*, isDiffusiveFluxBoundary_*,
boundaryFlags), the constants (rho_*, nu_*, g, alphaBDF, Ct_sge, Cd_sge, C_b, hFactor, useMetrics, MOMENTUM_SGE, PRESSURE_SGE, VELOCITY_SGE,
eb_adjoint_sigma) and, in the Jacobian, the csr maps csrRowIndeces_c_c', csrColumnOffsets_c_c', csrColumnOffsets_eb_c_c'. It writes:

  residual:  globalResidual, elementResidual_p_save, q_velocity, q_mom_{u,v,w}_acc, q_mass_adv, q_numDiff_{u,v,w}, q_cfl, q_rho, q_dV,
             q_dV_last (the first call's sentinel), ebqe_velocity, flux, the isActive* flags (1: no solid).
  jacobian:  globalJacobian.
It does not write numerical_viscosity (use_numerical_viscosity), netForces_*, netMoments, wettedAreas (the force and wetted-area histories
of the decks) or the analytic-error norms: a call that needs them is refused.

THE CONFIGURATION IT COVERS (what the generated functors state and the faces kernel generates): P1 simplices in 2D and 3D (equal-order
p, u, v[, w]); the non-conservative form; the two-phase density and viscosity law of the dam break (rho_0, nu_0, rho_1, nu_1 as the spec
states them); gravity along -y (2D) or -z (3D); the ASGS template with metric tau (useMetrics 1) and the three subgrid switches as
parameters; the shock-capturing factor and its lag; the symmetric weak Dirichlet condition (eb_adjoint_sigma 1) with C_b; the weak
boundary kinds RANS2P's decks use: a Dirichlet value on any subset of p, u, v, w per face (the upwinded inflow and the SIPG penalty),
prescribed advective and diffusive fluxes, and an open boundary (no flag set); porosity (q_porosity, ebqe_porosity_ext) as a per-point
read. Every lag state of the subgrid velocity and the shock-capturing viscosity (the delay at the start of a run) has its functor.
EVERYTHING ELSE IS REFUSED BY NAME (`supported` says which: see REFUSALS) and the call stays proteus's: a different density or
viscosity or gravity than the spec's, the conservative form, a moving domain, RBLES, a turbulence closure, drag, mass sources,
particles, a solid (phi_solid), useExact, pressure projection, normalize_pressure, forces, an eddy viscosity, a mesh velocity, higher
order spaces, mixed spaces, a non-symmetric weak Dirichlet condition.
"""
import time

import numpy as np

#: what the generated functors state about the fluid and gravity (dambreak_formulation.ymf), read from generated.h by the generator test
BAKED = {'rho_0': 998.2, 'nu_0': 1.004e-6, 'rho_1': 1.205, 'nu_1': 1.5e-5}
GRAVITY = {2: (0.0, -9.8), 3: (0.0, 0.0, -9.8)}
COMPS = ('p', 'u', 'v', 'w')
#: flags that must equal a value (the rest is refused by name)
REQUIRED = {'NONCONSERVATIVE_FORM': 1.0, 'MOVING_DOMAIN': 0.0, 'useRBLES': 0.0, 'PRESSURE_PROJECTION_STABILIZATION': 0.0, 'nParticles': 0,
            'useExact': 0, 'turbulenceClosureModel': 0, 'useVF': 1.0, 'normalize_pressure': 0.0, 'useMetrics': 1.0, 'eb_adjoint_sigma': 1.0}
#: arrays that must be identically zero
ZERO = ('q_dragAlpha', 'q_dragBeta', 'q_mass_source', 'forcex', 'forcey', 'forcez', 'q_eddy_viscosity_last', 'ebqe_eddy_viscosity_last',
        'mesh_velocity_dof')
REFUSALS = tuple('%s != %s' % kv for kv in REQUIRED.items()) + tuple(k + ' not zero' for k in ZERO) + (
    'the fluid constants are not the spec\'s', 'gravity is not the spec\'s', 'a solid (phi_solid)', 'not P1 simplices with one space for p and the velocity',
    'a boundary flag other than 0 or 1', 'the arguments are not those of RANS2P\'s kernel')


def _flag(d, k):
    return float(np.asarray(d[k]).ravel()[0])


def make(adrh, kernel='flow_proteus'):
    """(residual, jacobian) for the module `adrh` (adrh_gen); `kernel` is the lag-state-free name the functors share (3D adds `_gz`)."""
    clock = {'functor': 0.0}
    res_stats = {'answered': 0, 'refused': {}, 'seconds': 0.0, 'functor_seconds': 0.0, 'by_functor': {}}
    jac_stats = {'answered': 0, 'refused': {}, 'seconds': 0.0, 'functor_seconds': 0.0}
    cache = {}

    def timed(f, *a):
        t0 = time.perf_counter()
        out = f(*a)
        clock['functor'] += time.perf_counter() - t0
        return out

    # ---------------------------------------------------------------------------------------------------- what is covered
    def supported(d):
        try:
            l2g = d['mesh_l2g']
            nS = l2g.shape[1] - 1
        except (KeyError, AttributeError):
            return False, 'the arguments are not those of RANS2P\'s kernel'
        if nS not in (2, 3) or not (np.array_equal(d['p_l2g'], l2g) and np.array_equal(d['vel_l2g'], l2g)):
            return False, 'not P1 simplices with one space for p and the velocity'
        for k, v in REQUIRED.items():
            if k in d and _flag(d, k) != v:
                return False, '%s != %s' % (k, v)
        for k in ZERO:
            if k in d and np.any(d[k]):
                return False, k + ' not zero'
        if not (np.all(np.asarray(d['phi_solid']) > 1.0) and np.asarray(d['ebqe_phi_s']).min() > 1.0):
            return False, 'a solid (phi_solid)'
        if any(abs(_flag(d, k) - v) > 1e-14 * abs(v) for k, v in BAKED.items()):
            return False, 'the fluid constants are not the spec\'s'
        if not np.array_equal(np.asarray(d['g']).ravel()[:nS], GRAVITY[nS]):
            return False, 'gravity is not the spec\'s'
        for c in COMPS[:nS + 1]:
            if not set(np.unique(d['isDOFBoundary_' + c])) <= {0, 1}:
                return False, 'a boundary flag other than 0 or 1'
        return True, ''

    # ---------------------------------------------------------------------------------------------------- the inputs
    force = {'porous': False}                       # the tests take the porous functors at theta = 1 (they must equal the plain ones)

    def porous(d):
        return force['porous'] or not (np.all(d['q_porosity'] == 1.0) and np.all(d['ebqe_porosity_ext'] == 1.0))

    def functor(d):
        """The lag state proteus is in (its two lag arrays alias the current iterate's until each switches to lagging, and the kernel then
        reads what it has just written at the point) picks the functor; 3D has its own (gravity along z)."""
        nS = d['mesh_l2g'].shape[1] - 1
        sub = not np.shares_memory(d['q_velocity_sge'], d['q_velocity'])
        sc = not np.shares_memory(d['q_numDiff_u_last'], d['q_numDiff_u'])
        name = {(True, True): kernel, (False, True): 'flow_unlagged', (False, False): 'flow_alias', (True, False): 'flow_sc_alias'}[(sub, sc)]
        name = ('porous_' + name) if porous(d) else name
        return name + ('_gz' if nS == 3 else '')

    def params(d):
        return np.array([float(d[k]) for k in ('alphaBDF', 'Ct_sge', 'Cd_sge', 'hFactor', 'MOMENTUM_SGE', 'PRESSURE_SGE', 'VELOCITY_SGE')] + [0.0])

    def dV_of(d):
        """q_dV: |det J| times the reference weights, as the kernel's dV (P1 simplices)."""
        x = d['mesh_dof'][d['mesh_l2g']]
        det = np.abs(np.linalg.det(x[:, 1:, :x.shape[1] - 1] - x[:, :1, :x.shape[1] - 1]))
        return det[:, None] * np.asarray(d['dV_ref'])[None, :]

    def start(d):
        dV = dV_of(d)
        last = d['q_dV_last']
        old = last <= -100                       # the kernel's own initialization of the volume history (a sentinel until the first call)
        last[old] = dV.reshape(last.shape)[old]
        d['q_dV'][:] = dV.reshape(d['q_dV'].shape)

    def dofs_of(d, nS):
        return [d[c + '_dof'] for c in COMPS[:nS + 1]]

    def elements(d, name):
        l2g, nodes = d['mesh_l2g'], d['mesh_dof']
        nS = l2g.shape[1] - 1
        ue = np.ascontiguousarray(np.stack([x[l2g] for x in dofs_of(d, nS)], axis=1)[:, list(range(1, nS + 1)) + [0]])   # (v_0.., p)
        vf = np.clip(d['vf'], 0.0, 1.0)             # proteus's kernel bounds the volume fraction (the spec's density is linear in it)
        cols = [vf[..., None]] + ([np.asarray(d['q_porosity'])[..., None]] if name.startswith('porous_') else []) + [d['q_dV_last'][..., None]]
        cols += [d['q_mom_%s_acc_beta_bdf' % c][..., None] for c in 'uvw'[:nS]] + [d['q_numDiff_%s_last' % c][..., None] for c in 'uvw'[:nS]]
        cols += [d['q_velocity_sge'][..., :nS]]
        f = np.ascontiguousarray(np.concatenate(cols, axis=-1))
        R, J, qv, qnd, qcfl = timed(adrh.vms_element, name, nS, nodes[l2g], ue, np.ascontiguousarray(d['x_ref'][:, :nS]), d['dV_ref'], f,
                                    d['elementDiameter'], params(d))
        perm = [nS] + list(range(nS))                # the functor's (v_0.., p) -> proteus's (p, u, v[, w])
        return R[:, perm], J[:, perm][:, :, :, perm], qv, qnd, qcfl

    def face_set(d):
        nExt = int(d['nExteriorElementBoundaries_global'])
        ebN_all = d['exteriorElementBoundariesArray'][:nExt]
        sel = np.where(d['boundaryFlags'][ebN_all] >= 1)[0]      # the faces the partitioner flagged below 1 are skipped as the kernel skips them
        return ebN_all[sel], sel

    def faces(d, name):
        l2g, nodes = d['mesh_l2g'], d['mesh_dof']
        nS = l2g.shape[1] - 1
        ebN, sel = face_set(d)
        eN = d['elementBoundaryElementsArray'][ebN, 0]
        k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
        ue = np.ascontiguousarray(np.stack([x[l2g[eN]] for x in dofs_of(d, nS)], axis=1)[:, list(range(1, nS + 1)) + [0]])
        xi = np.ascontiguousarray(d['vel_trial_trace_ref'][:, :, 1:])
        vf = np.clip(d['ebqe_vf_ext'][sel], 0.0, 1.0)
        cols = [vf] + ([d['ebqe_porosity_ext'][sel]] if name.startswith('porous_') else []) + [
            d['isDOFBoundary_p'][sel], d['isAdvectiveFluxBoundary_p'][sel], d['ebqe_bc_p_ext'][sel], d['ebqe_bc_flux_mass_ext'][sel]]
        comps = 'uvw'[:nS]
        for key in ('isDOFBoundary_%s', 'isAdvectiveFluxBoundary_%s', 'isDiffusiveFluxBoundary_%s', 'ebqe_bc_%s_ext', 'ebqe_bc_flux_mom_%s_adv_ext',
                    'ebqe_bc_flux_%s_diff_ext'):
            cols += [d[key % c][sel] for c in comps]
        ff = np.ascontiguousarray(np.stack([np.asarray(c, dtype=float) for c in cols], axis=-1))
        R, J, flux, vel = timed(adrh.vms_faces, name, nS, nodes[l2g[eN]], ue, k, xi, d['dS_ref'], ff, np.array([float(d['C_b'])]))
        perm = [nS] + list(range(nS))
        return eN, ebN, sel, R[:, perm], J[:, perm][:, :, :, perm], flux, vel

    # ---------------------------------------------------------------------------------------------------- the two calls
    def residual(d):
        t0, f0 = time.perf_counter(), clock['functor']
        ok, why = supported(d)
        if not ok:
            raise ValueError('RANS2P engine: refused (%s)' % why)
        name = functor(d)
        start(d)
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        nS = nD - 1
        R, J, qv, qnd, qcfl = elements(d, name)
        r = d['globalResidual']
        save = np.zeros((nE, nD))
        save += R[:, 0]
        for ci, c in enumerate(COMPS[:nS + 1]):
            dof = int(d['offset_' + c]) + int(d['stride_' + c]) * l2g
            np.add.at(r, dof.ravel(), R[:, ci].ravel())
        eN, ebN, sel, Rf, Jf, flux, vel = faces(d, name)
        for ci, c in enumerate(COMPS[:nS + 1]):
            dof = int(d['offset_' + c]) + int(d['stride_' + c]) * l2g[eN]
            np.add.at(r, dof.ravel(), Rf[:, ci].ravel())
        np.add.at(save, eN, Rf[:, 0])
        d['elementResidual_p_save'][:] = save.reshape(d['elementResidual_p_save'].shape)
        d['q_velocity'][..., :nS] = qv
        # the accumulation (the velocity, for the non-conservative form) and the mass flux theta v at the points: the time integrator's m
        for i, c in enumerate('uvw'[:nS]):
            d['q_mom_%s_acc' % c][:] = qv[..., i].reshape(d['q_mom_%s_acc' % c].shape)
        d['q_mass_adv'][..., :nS] = qv * np.asarray(d['q_porosity'])[..., None]
        for c in 'uvw':
            d['q_numDiff_' + c][:] = qnd.reshape(d['q_numDiff_' + c].shape)
        d['q_cfl'][:] = qcfl.reshape(d['q_cfl'].shape)
        H = np.clip(d['vf'], 0.0, 1.0)
        d['q_rho'][:] = (float(d['rho_0']) * (1.0 - H) + float(d['rho_1']) * H).reshape(d['q_rho'].shape)
        d['ebqe_velocity'][sel, :, :nS] = vel
        d['flux'].reshape(-1, flux.shape[1])[ebN] = flux
        for k in ('isActiveElement', 'isActiveDOF_p', 'isActiveDOF_vel', 'isActiveR'):
            d[k][:] = 1
        res_stats['answered'] += 1
        res_stats['by_functor'][name] = res_stats['by_functor'].get(name, 0) + 1
        res_stats['seconds'] += time.perf_counter() - t0
        res_stats['functor_seconds'] += clock['functor'] - f0

    def jacobian(d):
        t0, f0 = time.perf_counter(), clock['functor']
        ok, why = supported(d)
        if not ok:
            raise ValueError('RANS2P engine: refused (%s)' % why)
        name = functor(d)
        start(d)
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        nS = nD - 1
        R, J = elements(d, name)[:2]
        G = d['globalJacobian']
        comps = COMPS[:nS + 1]
        for i, ci in enumerate(comps):
            for j, cj in enumerate(comps):
                rows = np.asarray(d['csrRowIndeces_%s_%s' % (ci, cj)]).reshape(nE, nD)
                cols = np.asarray(d['csrColumnOffsets_%s_%s' % (ci, cj)]).reshape(nE, nD, nD)
                np.add.at(G, (rows[:, :, None] + cols).ravel(), J[:, i, :, j, :].ravel())
        eN, ebN, sel, Rf, Jf, flux, vel = faces(d, name)
        for i, ci in enumerate(comps):
            for j, cj in enumerate(comps):
                rows = np.asarray(d['csrRowIndeces_%s_%s' % (ci, cj)]).reshape(nE, nD)[eN]
                eb = np.asarray(d['csrColumnOffsets_eb_%s_%s' % (ci, cj)])
                cols = eb.reshape(eb.shape[0], -1, nD, nD)[ebN, 0]
                np.add.at(G, (rows[:, :, None] + cols).ravel(), Jf[:, i, :, j, :].ravel())
        jac_stats['answered'] += 1
        jac_stats['seconds'] += time.perf_counter() - t0
        jac_stats['functor_seconds'] += clock['functor'] - f0

    def refused_for(stats):
        def note(d):
            ok, why = supported(d)
            if not ok:
                stats['refused'][why] = stats['refused'].get(why, 0) + 1
            return ok, why
        return note

    residual.supported = supported
    residual.refuse = refused_for(res_stats)         # supported(d) and count the refusal under its name
    residual.stats = res_stats
    residual.clock = clock
    residual.force = force
    jacobian.supported = supported
    jacobian.refuse = refused_for(jac_stats)
    jacobian.stats = jac_stats
    jacobian.refused = lambda d: supported(d)[1]     # the name engine_level's convention reads: '' when answered
    return residual, jacobian
