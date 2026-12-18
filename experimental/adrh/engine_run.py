"""Generated functors inside a real run: test/TwoPhaseFlow/damBreakLevelSet.py (RANS2P, VOF, NCLS, RDLS, MCorr; `pro run`'s own
time loop, Newton solvers, step control, MCorr's mass correction, the conservative-flux postprocessing) with the element and face
kernels of RANS2P, VOF and NCLS answered by the engine: the generated flow functor in vms.h's ASGS template for RANS2P's element
integrals (the spec's flow sub-problem with the non-conservative inertia form and proteus's viscosity law, generator/make_inputs.py)
and the exterior faces of the same functor (vms_faces.h, generated from the boundary declaration: ENGINE_FACES=hand takes rans2p.h's
hand-written ones), and the SUPG element template and face kernel of the generated `vof` and `ncls` functors (engine_scalar.py).
and the generated `rdls_proteus` and `mcorr` functors for RDLS's and MCorr's residual and Jacobian calls (engine_level.py).
ENGINE_MODELS (default rans2p,vof,ncls,rdls,mcorr) picks which models the engine answers. The scalar SUPG lag (the spec's
`stabilization: {lagged: true}`: the advective velocity in tau is the previous time level's): ENGINE_TAU_LAG=1 switches it on in the
engine's VOF and NCLS (proteus's kernels have no such lag: the engine run then differs from proteus's by the lag, and
ENGINE_LAG_REFERENCE=1 checks each lagged element residual against an independent numpy transcription, supg_reference.py); the option
`rdls_lag=1` switches proteus's own RDLS lag on (`lag_subgridError` = 1: tau's dH from the previous step; proteus's deck pins it to 0)
in every mode, with a lagging subgrid-error class standing in for RDLS.SubgridError, so that the generated lagged functor answers a
call the hand-written kernel also answers. Everything else is proteus: the assembly,
the solves, MCorr's mass sum and write-back. engine_kernel.py, engine_scalar.py and engine_level.py do what the C++ kernels do to
their output arrays.

  ENGINE_RUN=<mode> [FI_PROVIDER=tcp PETSC_OPTIONS="-mat_partitioning_type current"] [mpiexec -n R] \\
      python engine_run.py OUT_PREFIX [he=0.05] [T=final time]
  python engine_run.py compare A_PREFIX B_PREFIX
(options: he=, T=, case=3d, porosity=a,b, rdls_lag=1, rdls_exact=1, mcorr_exact=1, quad=N, solid=CX,CY,R: a circular solid only MCorr sees, vofsolid=CX,CY,R: one only VOF sees)

modes: proteus (the C++ kernel; the baseline), engine (the engine answers), check (the C++ kernel runs the simulation and the engine
answers each call on a copy: the worst difference of every output and of the Jacobian over all calls is printed), shadow (the engine
runs it and the C++ kernel answers on copies: lists the outputs that differ, and the arrays the C++ kernel writes that the engine
does not), probe (which arrays the residual kernel writes).
Needs the proteus extensions built in the worktree (the environment's Python version), `sh build.sh gen`, and a ymf with the
archive writer proteus main needs (PYTHONPATH). Writes OUT_PREFIX.<rank>.npz at the end of the run: the RANS2P dofs (p, u, v), the
volume fraction at the quadrature points, the residual norm and alphaBDF of every call, every model's dofs after every time step
(hist_<model>_<component>, hist_t) and the wall time of each model's residual and Jacobian calls; `compare` prints the largest
relative differences per rank, per field and per step. The deck runs in the directory of OUT_PREFIX.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('ADRH_MODULE', 'adrh_gen')


def compare(a, b):
    import glob
    worst = 0.0
    for fa in sorted(glob.glob(a + '.*.npz')):
        fb = fa.replace(a, b, 1)
        da, db = dict(np.load(fa)), dict(np.load(fb))
        for key in ('p_dof', 'u_dof', 'v_dof', 'vf'):
            if key not in da or key not in db:
                continue                                # the 3D deck records no flow dofs
            x, y = da[key], db[key]
            err = np.abs(x - y).max() / max(np.abs(y).max(), 1e-300)
            worst = max(worst, err)
            print('%s %-6s max |diff| / max |ref| = %.2e   (max |ref| = %.3e)' % (os.path.basename(fa), key, err, np.abs(y).max()))
        n = min(len(da['rnorm']), len(db['rnorm']))
        if n:
          print('%s residual calls: %d and %d; norms of the first %d agree to %.2e (relative)'
              % (os.path.basename(fa), len(da['rnorm']), len(db['rnorm']), n,
                 np.abs(da['rnorm'][:n] - db['rnorm'][:n]).max() / np.abs(db['rnorm'][:n]).max()))
        for key in ('vof_dof', 'ncls_dof'):
            if key in da and key in db:
                err = np.abs(da[key] - db[key]).max() / max(np.abs(db[key]).max(), 1e-300)
                worst = max(worst, err)
                print('%s %-6s max |diff| / max |ref| = %.2e   (max |ref| = %.3e)' % (os.path.basename(fa), key[:-4], err, np.abs(db[key]).max()))
        print('%s time %.6f vs %.6f, steps %d vs %d' % (os.path.basename(fa), float(da['t']), float(db['t']), int(da['nsteps']), int(db['nsteps'])))
        # every field after every time step: the largest difference over the dofs of the step relative to the field's largest value at
        # that step, then the worst step
        names = sorted(k[5:] for k in da if k.startswith('hist_') and k != 'hist_t' and k in db)
        if names and da['hist_t'].shape == db['hist_t'].shape:
            print('%s per step (%d steps; worst step: max |diff| / max |ref| of that step; t of the two runs differ by %.1e):'
                  % (os.path.basename(fa), len(da['hist_t']), np.abs(da['hist_t'] - db['hist_t']).max()))
            for k in names:
                x, y = da['hist_' + k], db['hist_' + k]
                err = np.abs(x - y).max(axis=1) / np.maximum(np.abs(y).max(axis=1), 1e-300)
                step = int(err.argmax())
                absolute = np.abs(x - y).max(axis=1)
                print('    %-14s worst %.2e at step %d (final step %.2e); largest absolute %.2e, field max %.2e'
                      % (k, err[step], step + 1, err[-1], absolute.max(), np.abs(y).max()))
                worst = max(worst, err[step])
        elif names:
            print('%s: the runs took different numbers of steps (%d and %d): no per-step comparison' % (os.path.basename(fa), len(da['hist_t']), len(db['hist_t'])))
            worst = max(worst, 1.0)
        for key in sorted(k for k in da if k.startswith('time_') and k in db):
            print('%s %-18s %.3f s vs %.3f s' % (os.path.basename(fa), key, float(da[key]), float(db[key])))
        for key in sorted(k for k in da if k.endswith('_generated')):
            print('%s %-18s %.3f s (of it in the generated functors; the rest is the numpy around them)' % (os.path.basename(fa), key, float(da[key])))
    return worst


class Stop(Exception):
    pass


def main(argv):
    mode = os.environ.get('ENGINE_RUN', 'engine')
    three_d = [a for a in argv[1:] if a.startswith('case=')][-1:] == ['case=3d']
    # the 3D deck's flow is the RANS3PF family (proteus's): the engine answers the four level-set family models
    models = set(os.environ.get('ENGINE_MODELS', 'vof,ncls,rdls,mcorr' if three_d else 'rans2p,vof,ncls,rdls,mcorr').split(','))
    tau_lag = os.environ.get('ENGINE_TAU_LAG', '0') == '1'
    lag_reference = os.environ.get('ENGINE_LAG_REFERENCE', '0') == '1'
    out = os.path.abspath(argv[0])
    opts = dict(a.split('=', 1) for a in argv[1:])
    he = float(opts.get('he', 0.05))
    rdls_lag = opts.get('rdls_lag', '0') == '1'
    rdls_exact = opts.get('rdls_exact', '0') == '1'
    mcorr_exact = opts.get('mcorr_exact', '0') == '1'
    quad = int(opts.get('quad', '6' if mcorr_exact else '0'))    # the element quadrature order of the level-set family (0: the deck's: 3)
    solid = [float(v) for v in opts['solid'].split(',')] if 'solid' in opts else None       # CX,CY,R: a circular solid only MCorr sees (below)
    vofsolid = [float(v) for v in opts['vofsolid'].split(',')] if 'vofsolid' in opts else None     # CX,CY,R: a circular solid only VOF sees (below)
    porosity = opts.get('porosity', '1')                # 'a,b': q_porosity = a + (b - a) x / Lx (the flow model's field; 1 = none)
    kernel = opts.get('kernel', 'flow_proteus')
    from proteus import Comm
    Comm.init()
    comm = Comm.get()
    from proteus import cArgumentsDict

    base = cArgumentsDict.ArgumentsDict

    class Recording(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            object.__setattr__(self, 'seen', {})

        def __setitem__(self, key, value):
            self.seen[key] = value
            super().__setitem__(key, value)
    cArgumentsDict.ArgumentsDict = Recording
    import proteus.kernels.RANS2P as R2
    import proteus.kernels.VOF as VOFmod
    import proteus.kernels.NCLS as NCLSmod
    import proteus.kernels.RDLS as RDLSmod
    import proteus.kernels.MCorr as MCorrmod
    if rdls_lag:
        import proteus.SubgridError as SGEmod

        class LaggedRDLSSubgridError(SGEmod.SGE_base):
            """proteus's RDLS.SubgridError with its lag switched on (the class pins lag = False and aliases dH_sge to dH): dH_sge is the
            Hamiltonian's derivative of the previous step (the history is refreshed at initialization and after each step), the
            kernel's `lag_subgridError` = 1: tau from dH_sge, the strong residual and its adjoint from the current dH."""

            def __init__(self, coefficients, nd):
                SGEmod.SGE_base.__init__(self, coefficients, nd, True)

            def initializeElementQuadrature(self, mesh, t, cq):
                self.cq = cq
                for ci in range(self.nc):
                    cq[('dH_sge', ci, ci)] = np.array(cq[('dH', ci, ci)], copy=True)

            def calculateSubgridError(self, q):
                pass

            def updateSubgridErrorHistory(self, initializationPhase=False):
                for ci in range(self.nc):
                    self.cq[('dH_sge', ci, ci)][:] = self.cq[('dH', ci, ci)]
        RDLSmod.SubgridError = LaggedRDLSSubgridError
    if rdls_exact:
        # RDLS with proteus's useExact (the cut-cell Heaviside in its sign); the deck's SystemNumerics.useExact would also switch
        # MCorr's and the flow's, which are other lifts
        real_init = RDLSmod.Coefficients.__init__

        def init_exact(self, *a, **k):
            real_init(self, *a, **k)
            self.useExact = True
        RDLSmod.Coefficients.__init__ = init_exact
    if mcorr_exact:
        # MCorr with proteus's useExact (the Heaviside of the iterate is the cut-cell Heaviside), the deck's SystemNumerics.useExact would also
        # switch the flow's and RDLS's (and the solid's): the flow stays the deck's, RDLS and VOF/NCLS are not asked
        real_mc_init = MCorrmod.Coefficients.__init__

        def init_mcorr_exact(self, *a, **k):
            real_mc_init(self, *a, **k)
            self.useExact = True
        MCorrmod.Coefficients.__init__ = init_mcorr_exact
    if solid is not None:
        # a circular solid of radius R at (CX, CY) that only MCorr sees (vof_capture.py's solid=): around each MCorr residual and Jacobian call the
        # flow coefficients (which MCorr reads) get useExact = True and the solid's signed distance (positive in the fluid) at the nodes and the points; they are put back after the call, so the flow, VOF, NCLS and RDLS run as without a solid. MCorr takes its cut-cell
        # path (the active marks, H_s, the ghost penalty on the cut faces, the masking of the inactive rows in MCorr.py).
        def sdf(x):
            return np.hypot(x[..., 0] - solid[0], x[..., 1] - solid[1]) - solid[2]

        def with_solid(method):
            def wrapped(self, *a, **k):
                flow = self.coefficients.flowCoefficients
                keep = {n: np.array(getattr(flow, n), copy=True) for n in ('phi_s', 'q_phi_solid')}
                use = flow.useExact
                flow.useExact = True
                flow.phi_s[:] = sdf(self.mesh.nodeArray)
                flow.q_phi_solid[:] = sdf(flow.model.q['x'])
                try:
                    return method(self, *a, **k)
                finally:
                    flow.useExact = use
                    for n, v in keep.items():
                        getattr(flow, n)[:] = v
            return wrapped
        MCorrmod.LevelModel.getResidual = with_solid(MCorrmod.LevelModel.getResidual)
        MCorrmod.LevelModel.getJacobian = with_solid(MCorrmod.LevelModel.getJacobian)
    if vofsolid is not None:
        # a circular solid of radius R at (CX, CY) that only VOF sees (vof_capture.py solid= with model=vof): VOF's useExact_s is on from the start
        # (it fixes the Jacobian's sparsity: the ghost couplings of the cut cells), and around each VOF residual and Jacobian call the flow
        # coefficients (which VOF reads) get the solid's signed distance (positive in the fluid) at the nodes, the points and the exterior faces.
        # VOF takes its cut-cell path (VOF.h: H_s on the element and face terms, the ghost penalty, the active marks; VOF.py masks the inactive
        # rows). The other models run as without a solid.
        real_vof_init = VOFmod.Coefficients.__init__

        def init_vof_solid(self, *a, **k):
            real_vof_init(self, *a, **k)
            self.useExact_s = True
        VOFmod.Coefficients.__init__ = init_vof_solid

        def vsdf(x):
            return np.hypot(x[..., 0] - vofsolid[0], x[..., 1] - vofsolid[1]) - vofsolid[2]

        def with_vof_solid(method):
            def wrapped(self, *a, **k):
                flow = self.coefficients.flowCoefficients
                keep = {n: np.array(getattr(flow, n), copy=True) for n in ('phi_s', 'q_phi_solid', 'ebqe_phi_s')}
                flow.phi_s[:] = vsdf(self.mesh.nodeArray)
                flow.q_phi_solid[:] = vsdf(flow.model.q['x'])
                flow.ebqe_phi_s[:] = vsdf(flow.model.ebqe['x'])
                try:
                    return method(self, *a, **k)
                finally:
                    for n, v in keep.items():
                        getattr(flow, n)[:] = v
            return wrapped
        VOFmod.LevelModel.getResidual = with_vof_solid(VOFmod.LevelModel.getResidual)
        VOFmod.LevelModel.getJacobian = with_vof_solid(VOFmod.LevelModel.getJacobian)
    if quad:
        # the deck's useExact rule (TwoPhaseFlowProblem.setFESpace: order 6 for the P1 spaces, 3 otherwise): MCorr's 'auto' Jacobian is the
        # analytic one when the rule is exact to degree nP + 2 = 4
        import proteus.TwoPhaseFlow.TwoPhaseFlowProblem as TPFmod
        from proteus import FemTools as FTmod

        class QuadShim(object):
            def __getattr__(self, name):
                return getattr(FTmod, name)

            @staticmethod
            def SimplexGaussQuadrature(nd, order):
                return FTmod.SimplexGaussQuadrature(nd, quad if order == 3 else order)
        TPFmod.ft = QuadShim()
    if porosity != '1':
        # a non-uniform porosity in the flow model's field (VOF and MCorr read it from there): the flow, VOF, NCLS and RDLS are
        # proteus's in the comparison, MCorr is the lifted one
        lo, hi = [float(v) for v in porosity.split(',')]
        real_eq = R2.Coefficients.initializeElementQuadrature

        def init_porous(self, t, cq):
            real_eq(self, t, cq)
            x = cq['x'][..., 0]
            self.q_porosity[:] = lo + (hi - lo) * (x - x.min()) / (x.max() - x.min())
        R2.Coefficients.initializeElementQuadrature = init_porous
    import rans2p_test as rt
    import vms_test as vt

    state = {'calls': 0, 'rnorm': [], 'last': None, 'changed': {}}
    real_base = R2.cRANS2P2D_base

    # RANS2P is proteus's when the engine is not asked to answer it (ENGINE_MODELS without rans2p): the proxy still records the dofs
    rmode = mode if 'rans2p' in models else 'proteus'

    class Proxy(object):
        def __init__(self, kern):
            object.__setattr__(self, 'k', kern)

        def __getattr__(self, name):
            return getattr(self.k, name)

        def calculateResidual(self, args):
            d = args.seen
            t = float(d.get('t', 0.0)) if 't' in d else None
            if rmode == 'probe' and state['calls'] == 20:
                before = {k: np.array(v, copy=True) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object}
                self.k.calculateResidual(args)
                for k, v in before.items():
                    if v.shape == d[k].shape and not np.array_equal(v, d[k], equal_nan=True):
                        state['changed'][k] = (v.shape, float(np.abs(d[k] - v).max()))
                print('arrays the residual kernel changed:', sorted(state['changed']))
                print({k: v for k, v in d.items() if not isinstance(v, np.ndarray)})
                raise Stop()
            if rmode == 'check':
                # the C++ kernel runs the simulation; the engine answers the same call on a copy of the outputs, and the two are compared
                outs = ('globalResidual', 'elementResidual_p_save', 'q_velocity', 'q_numDiff_u', 'q_numDiff_v', 'q_cfl', 'q_rho',
                        'ebqe_velocity', 'flux')
                pre = {k: np.array(d[k], copy=True) for k in outs}
                self.k.calculateResidual(args)
                post = {k: np.array(d[k], copy=True) for k in outs}
                for k in outs:
                    d[k][:] = pre[k]
                engine_residual(d)
                worst = {k: np.abs(d[k] - post[k]).max() / max(np.abs(post[k]).max(), 1e-300) for k in outs}
                a = np.abs(d['globalResidual'] - post['globalResidual']).max()
                state['abs_r'] = max(a, state.get('abs_r', 0.0))
                state['max_r'] = max(np.abs(post['globalResidual']).max(), state.get('max_r', 0.0))
                state['min_own'] = max(a / max(np.abs(post['globalResidual']).max(), 1e-300) if np.abs(post['globalResidual']).max() > 1e-3 * state.get('max_r', 0.0) else 0.0, state.get('min_own', 0.0))
                state['worst_r'] = {k: max(worst[k], state.get('worst_r', {}).get(k, 0.0)) for k in outs}
                for k in outs:
                    d[k][:] = post[k]
            elif rmode == 'shadow':
                # the engine drives; the C++ kernel answers the same call on copies, and every output is compared
                engine_residual(d)
                outs = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object and v.dtype.kind in 'fi'
                        and k in ('globalResidual', 'elementResidual_p_save', 'q_velocity', 'q_numDiff_u', 'q_numDiff_v', 'q_numDiff_w', 'q_cfl', 'q_rho',
                                  'ebqe_velocity', 'flux', 'isActiveElement', 'isActiveDOF_p', 'isActiveDOF_vel', 'isActiveR', 'numerical_viscosity',
                                  'netForces_p', 'netForces_v', 'netMoments', 'wettedAreas')]
                mine = {k: np.array(d[k], copy=True) for k in outs}
                for k in outs:
                    if k != 'globalResidual':
                        pass
                d['globalResidual'][:] = 0.0
                allpre = {k: np.array(v, copy=True) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object}
                self.k.calculateResidual(args)
                other = sorted(k for k, v in allpre.items() if k not in outs and v.shape == d[k].shape and not np.array_equal(v, d[k], equal_nan=True))
                state.setdefault('other', set()).update(other)
                bad = {k: float(np.abs(mine[k] - d[k]).max()) for k in outs if np.abs(mine[k] - d[k]).max() > 1e-9 * max(1.0, np.abs(d[k]).max())}
                state.setdefault('shadow', []).append((state['calls'], bad))
                for k in outs:
                    d[k][:] = mine[k]          # the engine's values drive the run
            elif rmode == 'engine':
                engine_residual(d)
            else:
                self.k.calculateResidual(args)
            state['rseen'] = d
            state['calls'] += 1
            state['rnorm'].append(float(np.linalg.norm(d['globalResidual'])))
            state.setdefault('alpha', []).append(float(d['alphaBDF']))
            state['last'] = {k: np.array(d[k], copy=True) for k in ('p_dof', 'u_dof', 'v_dof', 'vf')}

        def calculateJacobian(self, args):
            d = dict(state['rseen'])         # the residual's arguments (the same arrays), then this call's own
            d.update(args.seen)
            if rmode == 'check':
                G = args.seen['globalJacobian']
                pre = np.array(G, copy=True)
                self.k.calculateJacobian(args)
                post = np.array(G, copy=True)
                G[:] = pre
                engine_jacobian(d)
                err = np.abs(G - post).max() / max(np.abs(post).max(), 1e-300)
                state['worst_j'] = max(err, state.get('worst_j', 0.0))
                G[:] = post
            elif rmode == 'engine':
                engine_jacobian(d)
            else:
                self.k.calculateJacobian(args)

    def factory(*a, **k):
        return Proxy(real_base(*a, **k))
    R2.cRANS2P2D_base = factory

    # VOF and NCLS: their residual and Jacobian calls answered by the generated functors (engine_scalar.py), or checked against the C++
    # kernel on copies of the outputs (mode check). state[name] holds the recorded arguments of the last residual call and the worst
    # differences.
    scalar_outputs = {'vof': ('globalResidual', 'q_u', 'q_m', 'q_numDiff_u', 'cfl', 'ebqe_u', 'ebqe_flux', 'isActiveR', 'isActiveDOF', 'isActiveElement'),
                      'ncls': ('globalResidual', 'q_u', 'q_m', 'q_n', 'q_dH', 'q_numDiff_u', 'cfl', 'ebqe_u', 'ebqe_grad_u', 'interface_locator'),
                      'rdls': ('globalResidual', 'q_u', 'q_m', 'q_numDiff_u', 'q_cfl', 'q_dH', 'ebqe_u', 'ebqe_n'),
                      'mcorr': ('globalResidual', 'q_u', 'q_r', 'q_n', 'ebqe_u', 'ebqe_n', 'isActiveR', 'isActiveDOF', 'isActiveElement')}
    scalar_methods = {'vof': ('calculateResidualElementBased', 'calculateJacobian'), 'ncls': ('calculateResidual', 'calculateJacobian'),
                      'rdls': ('calculateResidual', 'calculateJacobian'), 'mcorr': ('calculateResidual', 'calculateJacobian')}
    engines = {}

    def scalar_factory(name, real):
        outs = scalar_outputs[name]
        resid_name, jac_name = scalar_methods[name]
        info = state.setdefault(name, {'calls': 0, 'worst': {}, 'abs_r': 0.0, 'max_r': 0.0, 'worst_j': 0.0, 'rseen': None, 'u': None, 'fallback': {}, 'time': 0.0})

        class ScalarProxy(object):
            def __init__(self, *a, **k):
                object.__setattr__(self, 'k', real(*a, **k))

            def __getattr__(self, attr):
                if attr == resid_name:
                    return self.residual
                if attr == jac_name:
                    return self.jacobian
                return getattr(self.k, attr)

            def residual(self, args, *extra):
                d = args.seen
                good, why = engines[name][0].supported(d, *extra) if mode in ('engine', 'check') else (False, '')
                if mode in ('engine', 'check') and not good:
                    info['fallback'][why] = info['fallback'].get(why, 0) + 1
                    mode_here = 'proteus'
                else:
                    mode_here = mode
                t0 = time.perf_counter()
                if mode_here == 'check':
                    pre = {k: np.array(d[k], copy=True) for k in outs}
                    every = {k: np.array(v, copy=True) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object}
                    getattr(self.k, resid_name)(args, *extra)
                    post = {k: np.array(d[k], copy=True) for k in outs}
                    # every other array the C++ kernel changed: the engine does not write it (reported once at the end)
                    info.setdefault('unwritten', set()).update(k for k, v in every.items() if k not in outs and v.shape == d[k].shape
                                                               and not np.array_equal(v, d[k], equal_nan=True))
                    for k in outs:
                        d[k][:] = pre[k]
                    engines[name][0](d, *extra)
                    info.setdefault('per', {})[info['calls']] = [bool(d.get('lag_shockCapturing', 0)), 0.0, 0.0]
                    for k in outs:
                        err = np.abs(d[k] - post[k]).max() / max(np.abs(post[k]).max(), 1e-300)
                        info['worst'][k] = max(err, info['worst'].get(k, 0.0))
                        if k == 'q_numDiff_u':
                            info['per'][info['calls']][1] = err
                        if k == 'globalResidual':
                            info['abs_r'] = max(np.abs(d[k] - post[k]).max(), info['abs_r'])
                            info['max_r'] = max(np.abs(post[k]).max(), info['max_r'])
                        d[k][:] = post[k]
                elif mode_here == 'engine':
                    engines[name][0](d, *extra)
                else:
                    getattr(self.k, resid_name)(args, *extra)
                info['time'] += time.perf_counter() - t0
                info['calls'] += 1
                info['last_here'] = mode_here
                info['rseen'] = d
                info['u'] = np.array(d['u_dof'], copy=True)

            def jacobian(self, args, *extra):
                d = dict(info['rseen'])
                d.update(args.seen)
                mode_here = info['last_here'] if info['last_here'] == 'proteus' else mode     # the residual's call decides (same lag)
                refused = getattr(engines[name][1], 'refused', None) if name in engines else None
                if mode_here in ('engine', 'check') and refused is not None and refused(d, *extra):
                    # a Jacobian route the engine does not have (MCorr's nodal finite-difference one under useExact): proteus's matrix, the
                    # residual stays the engine's (the two are independent calls)
                    why = refused(d, *extra)
                    info['fallback'][why] = info['fallback'].get(why, 0) + 1
                    mode_here = 'proteus'
                t0 = time.perf_counter()
                if mode_here == 'check':
                    G = args.seen['globalJacobian']
                    pre = np.array(G, copy=True)
                    getattr(self.k, jac_name)(args, *extra)
                    post = np.array(G, copy=True)
                    G[:] = pre
                    engines[name][1](d, *extra)
                    ej = np.abs(G - post).max() / max(np.abs(post).max(), 1e-300)
                    info['worst_j'] = max(ej, info['worst_j'])
                    info.setdefault('per', {}).setdefault(info['calls'] - 1, [bool(d.get('lag_shockCapturing', 0)), 0.0, 0.0])[2] = ej
                    G[:] = post
                elif mode_here == 'engine':
                    engines[name][1](d, *extra)
                else:
                    getattr(self.k, jac_name)(args, *extra)
                info['time'] += time.perf_counter() - t0
        return ScalarProxy

    if mode in ('engine', 'check', 'proteus'):          # proteus mode records the dofs of VOF and NCLS for the comparison
        if 'vof' in models or mode == 'proteus':
            VOFmod.cVOF_base = scalar_factory('vof', VOFmod.cVOF_base)
        if 'ncls' in models or mode == 'proteus':
            NCLSmod.cNCLS_base = scalar_factory('ncls', NCLSmod.cNCLS_base)
        if 'rdls' in models or mode == 'proteus':
            RDLSmod.cRDLS_base = scalar_factory('rdls', RDLSmod.cRDLS_base)
        if 'mcorr' in models or mode == 'proteus':
            MCorrmod.cMCorr_base = scalar_factory('mcorr', MCorrmod.cMCorr_base)

    def engine_residual(d):
        raise NotImplementedError

    def engine_jacobian(d):
        raise NotImplementedError

    if mode in ('engine', 'check', 'shadow') and 'rans2p' in models:
        import engine_kernel
        engine_residual, engine_jacobian = engine_kernel.make(vt, rt, kernel)
    if mode in ('engine', 'check'):
        import engine_scalar
        import engine_level
        for name in ('vof', 'ncls'):
            if name in models:
                engines[name] = engine_scalar.make(rt.adrh, name, tau_lag=tau_lag, reference=lag_reference)
        for name in ('rdls', 'mcorr'):
            if name in models:
                engines[name] = engine_level.make(rt.adrh, name)

    # every model's dofs after every time step (after the last model's postStep, which is when MCorr has written back into VOF and NCLS)
    import proteus.NumericalSolution as NSmod
    hist = {'t': []}
    real_post = NSmod.NS_base.postStep

    def post_step(self, model):
        real_post(self, model)
        # the accepted step's velocity in tau is the next step's previous level (the scalar SUPG lag)
        for name in ('vof', 'ncls'):
            if tau_lag and name in engines and model.name == name:
                engines[name][0].lag.commit()
        if model is self.modelList[-1]:
            hist['t'].append(float(model.stepController.t_model))
            for m in self.modelList:
                for ci, u in m.levelModelList[-1].u.items():
                    hist.setdefault('%s_%d' % (m.name, ci), []).append(np.array(u.dof, copy=True))
    NSmod.NS_base.postStep = post_step
    from proteus.cli import main as pro
    final = float(opts.get('T', 0.5))
    if opts.get('case', '2d') == '3d':
        # damBreakLevelSet3D.py (row E): the flow is RANS3PF-family, proteus's; VOF, NCLS, RDLS and MCorr are the engine's (the 3D
        # functors, generator/make_inputs.py). The 3D deck has no genMesh option and writes its own poly.
        case = os.path.join(HERE, '..', '..', 'test', 'TwoPhaseFlow', 'damBreakLevelSet3D.py')
        ctx = 'final_time=%r dt_output=%r he=%r' % (final, final, he)
    else:
        case = os.path.join(HERE, '..', '..', 'test', 'TwoPhaseFlow', 'damBreakLevelSet.py')
        ctx = 'final_time=%r dt_output=%r he=%r genMesh=True' % (final, final, he)
    wd = os.path.dirname(out)
    os.makedirs(wd, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(wd)
    wall0 = time.perf_counter()
    try:
        status = pro(['run', case, '-C', ctx, '-l', '1', '-v'])
    except Stop:
        status = 0
    finally:
        os.chdir(cwd)
    wall = time.perf_counter() - wall0
    rank = comm.rank()
    last = state['last']
    tl = os.path.join(wd, 'timeHistory.txt')
    nsteps = sum(1 for _ in open(tl)) if os.path.exists(tl) else -1
    if last is not None or hist['t']:          # the 3D deck's flow model is not recorded: the per-model histories are
        last = last or {}
        extra = {name + '_dof': state[name]['u'] for name in ('vof', 'ncls', 'rdls', 'mcorr') if name in state and state[name]['u'] is not None}
        times = {'time_' + name: np.array(state[name]['time']) for name in ('vof', 'ncls', 'rdls', 'mcorr') if name in state}
        times.update({'time_' + name + '_generated': np.array(engines[name][0].clock.seconds) for name in ('rdls', 'mcorr') if name in engines})
        hists = {'hist_' + k: np.array(v) for k, v in hist.items()}
        np.savez_compressed('%s.%d.npz' % (out, rank), rnorm=np.array(state['rnorm']), alpha=np.array(state.get('alpha', [])), t=np.array(final), nsteps=np.array(nsteps),
                            time_wall=np.array(wall), **times, **hists, **extra, **last)
    print('rank %d: status %s, %d residual calls' % (rank, status, state['calls']))
    if mode == 'shadow':
        print('arrays the C++ kernel changed that the engine does not write:', sorted(state['other']))
        for c, bad in state['shadow'][:20]:
            print(c, bad)
    if mode in ('engine', 'check'):
        for name in ('vof', 'ncls', 'rdls', 'mcorr'):
            if name in models and name in state:
                print('rank %d: %s: %d residual calls, %s' % (rank, name, state[name]['calls'], 'calls left to proteus: ' + str(state[name]['fallback']) if state[name]['fallback'] else 'all answered by the engine'))
                if name in engines and hasattr(engines[name][0], 'used'):
                    print('rank %d: %s: functors that answered: %s' % (rank, name, engines[name][0].used))
    if mode == 'engine' and tau_lag:
        for name in ('vof', 'ncls'):
            if name in engines:
                lg = engines[name][0].lag
                print('rank %d: %s tau lag: %d steps handed over; %s' % (rank, name, lg.commits,
                      ('%d lagged element residuals vs the numpy transcription (supg_reference.py): worst relative difference %.2e' % (lg.ref_calls, lg.ref_worst))
                      if lag_reference else 'reference not requested'))
    if mode == 'check':
        for name in ('vof', 'ncls', 'rdls', 'mcorr'):
            if name in models and name in state:
                i = state[name]
                print('rank %d: %s: %d calls; residual: largest |engine - proteus| %.2e, relative to the largest residual of the run (%.2e) %.2e; worst relative difference of the outputs %s, jacobian %.2e'
                      % (rank, name, i['calls'], i['abs_r'], i['max_r'], i['abs_r'] / max(i['max_r'], 1e-300),
                         {k: '%.1e' % v for k, v in i['worst'].items() if k != 'globalResidual'}, i['worst_j']))
    if mode == 'check':
        for name in ('rdls', 'mcorr'):
            if name in models and name in state and state[name].get('unwritten') is not None:
                print('rank %d: %s: arrays the C++ kernel changed that the engine does not write: %s' % (rank, name, sorted(state[name]['unwritten'])))
    print('rank %d: wall %.2f s; residual + Jacobian calls: %s' % (rank, wall, {n: '%.2f s' % state[n]['time'] for n in ('vof', 'ncls', 'rdls', 'mcorr') if n in state}))
    if mode == 'check':
        for name in ('vof', 'ncls', 'rdls', 'mcorr'):
            if name in models and name in state and state[name].get('per'):
                per = state[name]['per']
                top = sorted(per.items(), key=lambda kv: -kv[1][2])[:3]
                print('rank %d: %s: the calls with the largest Jacobian difference (call, lag_shockCapturing, numDiff diff, Jacobian diff): %s'
                      % (rank, name, ', '.join('(%d, %s, %.1e, %.1e)' % (c, v[0], v[1], v[2]) for c, v in top)))
                lag = [v for v in per.values() if v[0]]
                unl = [v for v in per.values() if not v[0]]
                print('rank %d: %s: lagged calls %d (worst numDiff %.1e, Jacobian %.1e), not lagged %d (%.1e, %.1e)'
                      % (rank, name, len(lag), max([v[1] for v in lag] or [0]), max([v[2] for v in lag] or [0]), len(unl),
                         max([v[1] for v in unl] or [0]), max([v[2] for v in unl] or [0])))
    if mode == 'check' and 'rans2p' in models:
        print('rank %d: residual: largest |engine - proteus| %.2e over all calls, relative to the largest residual of the run (%.2e) %.2e; relative to the call\'s own largest where that is above 1e-3 of the run\'s %.2e' % (rank, state['abs_r'], state['max_r'], state['abs_r'] / state['max_r'], state['min_own']))
        print('rank %d: worst relative difference over %d calls: residual/outputs %s, jacobian %.2e' % (rank, state['calls'], {k: '%.1e' % v for k, v in state['worst_r'].items()}, state['worst_j']))
    return 0


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) < 1e-9 else 1)
    sys.exit(main(sys.argv[1:]))
