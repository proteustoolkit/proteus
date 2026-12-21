"""VOF's and NCLS's residual and Jacobian calls (the 2D kernels' `calculateResidualElementBased` / `calculateResidual` and
`calculateJacobian`) answered by their generated functors (generator/generate.py from the spec's `vof` and `ncls` sub-problems; the
SUPG element template and the face kernel the functor selects), from the arguments proteus hands the kernel (recorded by
engine_run.py's ArgumentsDict). make(adrh, name) returns (residual, jacobian) for the sub-problem `name` ('vof' | 'ncls'), each taking
the recorded arguments of one call and doing what the C++ kernel does to its output arrays:

  vof   residual:  globalResidual (+=; proteus zeroes it), q_u, q_m, q_numDiff_u, cfl, ebqe_u (the upwinded trace), ebqe_flux, the isActive*
                   flags (1: no solid), q_dV and q_dV_last's sentinel.
  ncls  residual:  globalResidual, q_u, q_m, q_n (grad u at the points), q_dH (the velocity), q_numDiff_u, cfl, ebqe_u, ebqe_grad_u (the
                   normalized trace gradient), interface_locator, q_dV and q_dV_last's sentinel.
  jacobian:        globalJacobian (+=, in proteus's CSR through csrRowIndeces_u_u / csrColumnOffsets_u_u and the eb map).
The scalar SUPG lag (`make(adrh, name, tau_lag=True)`, the spec's `stabilization: {lagged: true}`: the advective velocity in tau is the
previous time level's, the residual's own velocity the current one): proteus's VOF and NCLS kernels have no such lag, so this is the
engine only, and there is no hand-written run to compare it with (RDLS's kernel has `lag_subgridError`, engine_level.py). The functor
is the `_sglag` variant of the sub-problem; the driver keeps the previous level's a = df + dH at the points (`LagState`): the a of the
last call of the previous accepted step, handed over by `commit()` (engine_run.py calls it from the model's postStep); before the first
step there is none, and the first step uses its own a (tau as unlagged).
What the spec states is checked against what the deck set on the kernel (shock capturing, lag; porosity = the `vof_theta` variants, row E), as rans2p's configuration
is: the engine does not guess. Not written: the entropy-viscosity / edge-based paths (STABILIZATION_TYPE 0 only), the moving mesh.
"""
import numpy as np


class LagState(object):
    """The previous time level's a = df + dH at the points (nE, nQ, nS) for a functor that lags tau. `now` is the a of the latest call
    (the same within a step's Newton iterations: the velocity is another model's, fixed by then); commit() makes it the previous
    level's when the step is accepted."""

    def __init__(self):
        self.last = None
        self.now = None
        self.commits = 0
        self.ref_worst, self.ref_calls = 0.0, 0     # reference=True: the worst |R - the numpy transcription| / max |R| over the calls

    def commit(self):
        if self.now is not None:
            self.last = np.array(self.now, copy=True)
            self.commits += 1


def make(adrh, name, tau_lag=False, reference=False):
    seen = {}
    ncls = name == 'ncls'
    lag = LagState()

    def porous(d):
        """VOF's call carries a porosity (q_porosity or ebqe_porosity_ext not 1 anywhere): the `vof_theta` variants, whose porosity is a
        per-point input (ymf's `via: driver`). NCLS carries none."""
        return not ncls and not (np.all(d['q_porosity'] == 1.0) and np.all(d['ebqe_porosity_ext'] == 1.0))

    def functor(d):
        """The generated functor whose stated shock-capturing lag is the deck's: proteus evaluates the viscosity at the current iterate
        until its lag switches on (the first calls of a run), so there is a variant of the sub-problem for each (make_inputs.py:
        `shock_capturing: {lagged: false}`). The porosity is a variant too (`vof_theta`): a field of the point data. None if the spec has
        no such variant."""
        nS = d['mesh_l2g'].shape[1] - 1
        base = name + ('_theta' if porous(d) else '')
        for fname in (base + ('_sglag' if tau_lag else ''), base + ('_unlagged_sglag' if tau_lag else '_unlagged')):
            try:
                info = adrh.functor_info(fname, nS)
                if info['scLagged'] == bool(d['lag_shockCapturing']) and info['subgridLagged'] == bool(tau_lag):
                    return fname
            except (ValueError, KeyError, RuntimeError):
                pass
        return None

    def solid_on(d):
        """VOF's call has a solid: its level set is not above 0 (points, faces) or 1e-8 (nodes) anywhere, or useExact_s switched the cut-cell
        path on (VOF.h: gf_s.useExact). NCLS reads none."""
        if ncls:
            return False
        return (int(d.get('useExact', 0)) != 0 or not (d['phi_solid'] > 0).all() or not (d['ebqe_phi_s'] > 0).all()
                or not (d['phi_solid_nodes'] > 1.0e-8).all())

    solid_cache = {}

    def solid_case(d):
        """(icase (nE), H_s (nE, nQ), H_s at the exterior faces' points (nExt, nQf)) as VOF.h computes them: gf_s the moment fit of degree 2 on the
        element's nodal phi_solid_nodes, H(0, phi_solid) at the points and H(0, ebqe_phi_s) at the face points (calculate(.., xb_ref_calc, true)).
        The faces of an inactive element carry 0: VOF.h adds the boundary flux only for an active element."""
        key = (id(d['phi_solid_nodes']), id(d['phi_solid']), id(d['ebqe_phi_s']))
        same = (solid_cache.get('key') == key and np.array_equal(solid_cache['a'], d['phi_solid_nodes']) and np.array_equal(solid_cache['b'], d['phi_solid'])
                and np.array_equal(solid_cache['c'], d['ebqe_phi_s']))
        if not same:
            l2g = d['mesh_l2g']
            nS = l2g.shape[1] - 1
            nodes = d['mesh_dof']
            icase, Hs = adrh.mcorr_solid_case(nS, np.ascontiguousarray(nodes[l2g]), np.ascontiguousarray(d['phi_solid_nodes']), l2g,
                                              np.ascontiguousarray(d['x_ref'], dtype=np.float64), np.ascontiguousarray(d['phi_solid']),
                                              int(d['useExact']), 2)
            icase = np.asarray(icase)
            nExt = int(d['nExteriorElementBoundaries_global'])
            ebN = d['exteriorElementBoundariesArray'][:nExt]
            eN = d['elementBoundaryElementsArray'][ebN, 0]
            k = d['elementBoundaryLocalElementBoundariesArray'][ebN, 0]
            xb = np.zeros((nExt, d['u_trial_trace_ref'].shape[1], 3))
            xb[..., :nS] = d['u_trial_trace_ref'][k][..., 1:]          # xb_ref_calc: the face points in reference coordinates
            Hf = np.asarray(adrh.solid_faces(nS, np.ascontiguousarray(nodes[l2g[eN]]), np.ascontiguousarray(d['phi_solid_nodes'][l2g[eN]]), xb,
                                             np.ascontiguousarray(np.asarray(d['ebqe_phi_s'])[:nExt]), int(d['useExact'])))
            Hf = Hf * ((icase[eN] == 0) | (icase[eN] == 1))[:, None]
            solid_cache.update(key=key, a=np.array(d['phi_solid_nodes'], copy=True), b=np.array(d['phi_solid'], copy=True),
                               c=np.array(d['ebqe_phi_s'], copy=True), icase=icase, Hs=np.asarray(Hs), Hf=Hf)
        return solid_cache['icase'], solid_cache['Hs'], solid_cache['Hf']

    def ghost(d, ue_xn=None):
        """The ghost penalty on the solid's cut faces (VOF.h's cutfem_boundaries loop, gamma = ghost_penalty_constant): faces, Rf (nF, 2, nD),
        Jf (nF, 2, nD, 2, nD)."""
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        return adrh.mcorr_ghost(nS, d['mesh_dof'][l2g], d['u_dof'][l2g], np.ascontiguousarray(d['phi_solid_nodes']), l2g,
                                np.ascontiguousarray(solid_case(d)[0], dtype=np.int32), d['elementBoundariesArray'], d['elementBoundaryElementsArray'],
                                d['elementBoundaryLocalElementBoundariesArray'], d['elementBoundaryDiameter'], float(d['ghost_penalty_constant']))

    def supported(d):
        """(True, '') if a generated functor answers this call, else (False, the reason): the call stays proteus's."""
        if functor(d) is None:
            return False, 'lag_shockCapturing %s: no generated variant states it' % bool(d['lag_shockCapturing'])
        if solid_on(d):
            # VOF.h's cut-cell path (C19 close-out, item a): H_s per point as a factor of the element's and the face's integrands, the ghost
            # penalty on the cut faces, the active marks. The solid is the engine's with useExact (the moment fit of degree 2): without it
            # every element is fluid and H_s is a regularized Heaviside at eps = 0, which is proteus's.
            if int(d.get('useExact', 0)) == 0:
                return False, 'a solid without useExact_s: the regularized H_s at eps = 0 is proteus\'s'
            if d['x_ref'].shape[0] not in (3, 4, 5, 6, 7):
                return False, 'a solid with %d points per element: no moment-fit instance for it' % d['x_ref'].shape[0]
            if d['u_trial_trace_ref'].shape[1] not in (1, 2, 3, 4, 6):
                return False, 'a solid with %d points per face: no moment-fit instance for it' % d['u_trial_trace_ref'].shape[1]
            for k in ('elementBoundaryDiameter', 'ghost_penalty_constant', 'elementBoundariesArray', 'elementBoundaryLocalElementBoundariesArray'):
                if k not in d:
                    return False, 'a solid: the ghost penalty needs %s' % k
        return True, ''

    def check_configuration(d):
        nS = d['mesh_l2g'].shape[1] - 1
        info = adrh.functor_info(functor(d), nS)
        assert float(d['useMetrics']) == 1.0 and float(d['MOVING_DOMAIN']) == 0.0 and int(d['STABILIZATION_TYPE']) == 0
        assert float(d['sc_drop_time']) == 0.0, 'the template has no sc_drop_time (FLCBDF)'
        assert int(d['offset_u']) == 0 and int(d['stride_u']) == 1 and (d['u_l2g'] == d['mesh_l2g']).all()
        # the spec's words are the stabilization of the functor: the deck must say the same
        stated = {'shockCapturingDiffusion': info['scFactor'], 'sc_alpha': info['scBeta'], 'sc_uref': info['scReference']}
        for k, v in stated.items():
            assert float(d[k]) == v, '%s: the deck sets %r, the spec states %r' % (k, d[k], v)
        assert info['nFields'] == nS + (1 if porous(d) else 0), 'the functor reads the velocity, and the porosity if it has one'
        if ncls:
            assert int(d['PURE_BDF']) == 0
        else:
            assert supported(d)[0], 'a solid or useExact reached the engine: supported() must have refused it'     # (solid: item a, below)

    def point_volumes(d):
        """|det J| dV_ref at every point: the Jacobian of the affine map of the simplex (nS = 2: triangle, 3: tetrahedron)."""
        l2g, X = d['mesh_l2g'], d['mesh_dof']
        nS = l2g.shape[1] - 1
        J = np.stack([X[l2g[:, j + 1], :nS] - X[l2g[:, 0], :nS] for j in range(nS)], axis=-1)       # (nE, nS, nS)
        det = np.linalg.det(J) if nS == 3 else J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        return np.abs(det)[:, None] * np.asarray(d['dV_ref'])[None, :]

    def configure(d):
        """What the spec states against what the deck set, once per functor (the C++ driver calls this; start() is the numpy layer's)."""
        key = functor(d)
        if key not in seen:
            check_configuration(d)
            seen[key] = True
        return key

    def start(d):
        configure(d)
        # the kernel's own initialization of the volume history (a sentinel until the first call), then q_dV
        dV = point_volumes(d)
        last = d['q_dV_last']
        old = last <= -100
        last[old] = dV.reshape(last.shape)[old]
        d['q_dV'][:] = dV.reshape(d['q_dV'].shape)

    def elements(d):
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        qp = np.ascontiguousarray(d['u_trial_ref'][:, 1:])          # P1: the basis values at a point are its barycentric coordinates
        fields = np.ascontiguousarray(d['velocity'][..., :nS])
        if porous(d):                         # fields (v, theta): proteus's q_porosity, m = theta u, f = theta v u
            fields = np.ascontiguousarray(np.concatenate([fields, np.asarray(d['q_porosity'])[..., None]], axis=-1))
        xn, ue = d['mesh_dof'][l2g], d['u_dof'][l2g]
        # static mesh: proteus's history term is beta * dV_last / dV with dV_last the same dV
        args = (functor(d), nS, xn, ue, qp, d['dV_ref'], fields, d['q_m_betaBDF'], d['q_numDiff_u_last'], d['elementDiameter'],
                float(d['alphaBDF']), False)
        hs = solid_case(d)[1] if solid_on(d) else None          # VOF.h's H_s, a factor of every integrand of the point
        if not tau_lag:
            return adrh.generated_supg(*args, hs=hs), ue
        if lag.last is None:         # before the first step there is no previous level: its own a (one extra call, once)
            lag.now = np.array(adrh.generated_supg_lag(*args, np.zeros(fields.shape[:2] + (nS,)) + 1.0, hs=hs)[5], copy=True)
            lag.last = np.array(lag.now, copy=True)
        out = adrh.generated_supg_lag(*args, lag.last, hs=hs)
        lag.now = np.asarray(out[5])
        if reference and bool(d['lag_shockCapturing']) and hs is None:
            # an independent numpy transcription of the lagged element residual (the viscosity is the lagged one: numDiffLast), 2D and 3D,
            # with the porosity (fields hold the velocity only, then theta, in the porous variants)
            import supg_reference
            element = supg_reference.ncls_element if ncls else supg_reference.vof_element
            kw = {'theta': np.asarray(d['q_porosity'])} if porous(d) else {}
            R = element(xn, ue, qp, d['dV_ref'], np.ascontiguousarray(d['velocity'][..., :nS]), d['q_m_betaBDF'], d['q_numDiff_u_last'],
                        float(d['alphaBDF']), aLast=lag.last, **kw)
            lag.ref_worst = max(lag.ref_worst, float(np.abs(out[0] - R).max() / max(np.abs(R).max(), 1e-300)))
            lag.ref_calls += 1
        return out, ue

    def faces(d):
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        nExt = int(d['nExteriorElementBoundaries_global'])
        ebN = d['exteriorElementBoundariesArray'][:nExt]
        eN = d['elementBoundaryElementsArray'][ebN, 0]
        k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
        xi = np.ascontiguousarray(d['u_trial_trace_ref'][:, :, 1:])
        v = np.ascontiguousarray(d['ebqe_velocity_ext'][..., :nS])
        if porous(d):                         # (v, theta) at the face points
            v = np.ascontiguousarray(np.concatenate([v, np.asarray(d['ebqe_porosity_ext'])[..., None]], axis=-1))
        isD, g = d['isDOFBoundary_u'], d['ebqe_bc_u_ext']
        isF = d['isFluxBoundary_u'] if not ncls else np.zeros_like(isD)
        gF = d['ebqe_bc_flux_u_ext'] if not ncls else np.zeros_like(g)
        rd = d['ebqe_rd_u_ext'] if ncls else np.zeros_like(g)
        xnf, uef = d['mesh_dof'][l2g[eN]], d['u_dof'][l2g[eN]]
        hf = np.ascontiguousarray(solid_case(d)[2]) if solid_on(d) else None
        return (eN, ebN) + tuple(adrh.generated_faces(functor(d), nS, xnf, uef, k, xi, d['dS_ref'], v, isD, g, isF, gF, rd, hs=hf))

    def grad_p1(d):
        """grad u per element (P1), the value proteus stores at every point of the element in q_n (ncls_test.grad_p1)."""
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        X = d['mesh_dof'][l2g][..., :nS]
        Jm = (X[:, 1:, :] - X[:, :1, :]).transpose(0, 2, 1)
        du = d['u_dof'][l2g][:, 1:] - d['u_dof'][l2g][:, :1]
        return np.linalg.solve(Jm.transpose(0, 2, 1), du[..., None])[..., 0]

    def residual(d):
        start(d)
        residual.used[functor(d)] = residual.used.get(functor(d), 0) + 1
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        out, ue = elements(d)
        R, J, numDiff, cfl = out[:4]
        r = d['globalResidual']
        np.add.at(r, d['r_l2g'].ravel(), R.ravel())
        eN, ebN, Rf, Jf, a, b = faces(d)
        np.add.at(r, d['r_l2g'][eN].ravel(), Rf.ravel())
        if solid_on(d):
            gf, Rg, _ = ghost(d)
            np.add.at(r, d['r_l2g'][d['elementBoundaryElementsArray'][gf]].ravel(), Rg.ravel())
        uq = ue @ np.asarray(d['u_trial_ref']).T                       # u at the points (nE, nQ)
        d['q_u'][:] = uq.reshape(d['q_u'].shape)
        d['q_m'][:] = (uq * np.asarray(d['q_porosity']).reshape(uq.shape) if porous(d) else uq).reshape(d['q_m'].shape)   # m = theta u
        d['q_numDiff_u'][:] = numDiff.reshape(d['q_numDiff_u'].shape)
        d['cfl'][:] = cfl.reshape(d['cfl'].shape)
        if ncls:
            d['q_n'][..., :nS] = grad_p1(d)[:, None, :]
            d['q_dH'][..., :nS] = d['velocity'][..., :nS]
            cut = out[4]
            d['interface_locator'][l2g[cut.astype(bool)].ravel()] = 1.0
            d['ebqe_u'][:len(ebN)] = a.reshape(d['ebqe_u'][:len(ebN)].shape)
            d['ebqe_grad_u'][:len(ebN), :, :nS] = b
        else:
            d['ebqe_flux'][:len(ebN)] = a.reshape(d['ebqe_flux'][:len(ebN)].shape)
            d['ebqe_u'][:len(ebN)] = b.reshape(d['ebqe_u'][:len(ebN)].shape)
            if solid_on(d):
                icase = solid_case(d)[0]
                active = (icase == 0) | (icase == 1)
                d['isActiveElement'][:] = active.astype(d['isActiveElement'].dtype)
                d['isActiveR'][:] = 0
                d['isActiveDOF'][:] = 0
                d['isActiveR'][d['r_l2g'][active].ravel()] = 1.0          # offset_u 0, stride_u 1 (check_configuration)
                d['isActiveDOF'][d['u_l2g'][active].ravel()] = 1.0
            else:
                for key in ('isActiveR', 'isActiveDOF', 'isActiveElement'):
                    d[key][:] = 1

    def jacobian(d):
        start(d)
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        J = elements(d)[0][1]
        G = d['globalJacobian']
        rows = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)
        cols = np.asarray(d['csrColumnOffsets_u_u']).reshape(nE, nD, nD)
        np.add.at(G, (rows[:, :, None] + cols).ravel(), J.ravel())
        eN, ebN, Rf, Jf, a, b = faces(d)
        rows = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)[eN]
        cols = np.asarray(d['csrColumnOffsets_eb_u_u']).reshape(-1, 4, nD, nD)[ebN, 0]
        np.add.at(G, (rows[:, :, None] + cols).ravel(), Jf.ravel())
        if solid_on(d):
            # the ghost penalty's blocks into proteus's CSR: row of (side s, dof i) + csrColumnOffsets_eb_u_u[face, s, t, i, j] (VOF.h u_u_nz)
            gf, _, Jg = ghost(d)
            if len(gf):
                offs = np.asarray(d['csrColumnOffsets_eb_u_u']).reshape(-1, 2, 2, nD, nD)[gf]
                rowsg = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)[d['elementBoundaryElementsArray'][gf]]     # (nF, 2, nD)
                idx = rowsg[:, :, :, None, None] + offs.transpose(0, 1, 3, 2, 4)                                    # (nF, s, i, t, j)
                np.add.at(G, idx.ravel(), np.asarray(Jg).ravel())

    residual.supported = jacobian.supported = supported
    residual.configure, residual.solid_on, residual.functor = configure, solid_on, functor     # the C++ driver's hooks (engine_driver.py)
    residual.lag = lag
    residual.used = {}          # the functors that answered a residual call, and how many times
    return residual, jacobian
