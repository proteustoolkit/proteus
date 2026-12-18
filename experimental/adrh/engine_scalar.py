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

    def supported(d):
        """(True, '') if a generated functor answers this call, else (False, the reason): the call stays proteus's."""
        if functor(d) is None:
            return False, 'lag_shockCapturing %s: no generated variant states it' % bool(d['lag_shockCapturing'])
        if not ncls and (not (d['phi_solid'] > 0).all() or not (d['ebqe_phi_s'] > 0).all() or int(d.get('useExact', 0)) != 0):
            return False, 'a solid in the domain, or useExact: the cut-cell path of VOF.h is proteus\'s'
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
            assert supported(d)[0], 'a solid or useExact reached the engine: supported() must have refused it'

    def point_volumes(d):
        """|det J| dV_ref at every point: the Jacobian of the affine map of the simplex (nS = 2: triangle, 3: tetrahedron)."""
        l2g, X = d['mesh_l2g'], d['mesh_dof']
        nS = l2g.shape[1] - 1
        J = np.stack([X[l2g[:, j + 1], :nS] - X[l2g[:, 0], :nS] for j in range(nS)], axis=-1)       # (nE, nS, nS)
        det = np.linalg.det(J) if nS == 3 else J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        return np.abs(det)[:, None] * np.asarray(d['dV_ref'])[None, :]

    def start(d):
        key = functor(d)
        if key not in seen:
            check_configuration(d)
            seen[key] = True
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
        if not tau_lag:
            return adrh.generated_supg(*args), ue
        if lag.last is None:         # before the first step there is no previous level: its own a (one extra call, once)
            lag.now = np.array(adrh.generated_supg_lag(*args, np.zeros(fields.shape[:2] + (nS,)) + 1.0)[5], copy=True)
            lag.last = np.array(lag.now, copy=True)
        out = adrh.generated_supg_lag(*args, lag.last)
        lag.now = np.asarray(out[5])
        if reference and bool(d['lag_shockCapturing']):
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
        return (eN, ebN) + tuple(adrh.generated_faces(functor(d), nS, xnf, uef, k, xi, d['dS_ref'], v, isD, g, isF, gF, rd))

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

    residual.supported = jacobian.supported = supported
    residual.lag = lag
    residual.used = {}          # the functors that answered a residual call, and how many times
    return residual, jacobian
