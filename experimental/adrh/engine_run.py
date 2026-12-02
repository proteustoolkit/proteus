"""Generated functors inside a real run: test/TwoPhaseFlow/damBreakLevelSet.py (RANS2P, VOF, NCLS, RDLS, MCorr; `pro run`'s own
time loop, Newton solvers, step control, MCorr's mass correction, the conservative-flux postprocessing) with the element and face
kernels of RANS2P, VOF and NCLS answered by the engine: the generated flow functor in vms.h's ASGS template for RANS2P's element
integrals (the spec's flow sub-problem with the non-conservative inertia form and proteus's viscosity law, generator/make_inputs.py)
and the exterior faces of the same functor (vms_faces.h, generated from the boundary declaration: ENGINE_FACES=hand takes rans2p.h's
hand-written ones), and the SUPG element template and face kernel of the generated `vof` and `ncls` functors (engine_scalar.py).
ENGINE_MODELS (default rans2p,vof,ncls) picks which models the engine answers. Everything else is proteus: RDLS and MCorr, the
assembly, the solves. engine_kernel.py and engine_scalar.py do what the C++ kernels do to their output arrays.

  ENGINE_RUN=<mode> [FI_PROVIDER=tcp PETSC_OPTIONS="-mat_partitioning_type current"] [mpiexec -n R] \\
      python engine_run.py OUT_PREFIX [he=0.05] [T=final time]
  python engine_run.py compare A_PREFIX B_PREFIX

modes: proteus (the C++ kernel; the baseline), engine (the engine answers), check (the C++ kernel runs the simulation and the engine
answers each call on a copy: the worst difference of every output and of the Jacobian over all calls is printed), shadow (the engine
runs it and the C++ kernel answers on copies: lists the outputs that differ, and the arrays the C++ kernel writes that the engine
does not), probe (which arrays the residual kernel writes).
Needs the proteus extensions built in the worktree (the environment's Python version), `sh build.sh gen`, and a ymf with the
archive writer proteus main needs (PYTHONPATH). Writes OUT_PREFIX.<rank>.npz at the end of the run: the RANS2P dofs (p, u, v), the
volume fraction at the quadrature points, the residual norm and alphaBDF of every call; `compare` prints the largest relative
differences per rank. The deck runs in the directory of OUT_PREFIX.
"""
import os
import sys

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
            x, y = da[key], db[key]
            err = np.abs(x - y).max() / max(np.abs(y).max(), 1e-300)
            worst = max(worst, err)
            print('%s %-6s max |diff| / max |ref| = %.2e   (max |ref| = %.3e)' % (os.path.basename(fa), key, err, np.abs(y).max()))
        n = min(len(da['rnorm']), len(db['rnorm']))
        print('%s residual calls: %d and %d; norms of the first %d agree to %.2e (relative)'
              % (os.path.basename(fa), len(da['rnorm']), len(db['rnorm']), n,
                 np.abs(da['rnorm'][:n] - db['rnorm'][:n]).max() / np.abs(db['rnorm'][:n]).max()))
        for key in ('vof_dof', 'ncls_dof'):
            if key in da and key in db:
                err = np.abs(da[key] - db[key]).max() / max(np.abs(db[key]).max(), 1e-300)
                worst = max(worst, err)
                print('%s %-6s max |diff| / max |ref| = %.2e   (max |ref| = %.3e)' % (os.path.basename(fa), key[:-4], err, np.abs(db[key]).max()))
        print('%s time %.6f vs %.6f, steps %d vs %d' % (os.path.basename(fa), float(da['t']), float(db['t']), int(da['nsteps']), int(db['nsteps'])))
    return worst


class Stop(Exception):
    pass


def main(argv):
    mode = os.environ.get('ENGINE_RUN', 'engine')
    models = set(os.environ.get('ENGINE_MODELS', 'rans2p,vof,ncls').split(','))
    out = os.path.abspath(argv[0])
    opts = dict(a.split('=', 1) for a in argv[1:])
    he = float(opts.get('he', 0.05))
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
    import rans2p_test as rt
    import vms_test as vt

    state = {'calls': 0, 'rnorm': [], 'last': None, 'changed': {}}
    real_base = R2.cRANS2P2D_base

    class Proxy(object):
        def __init__(self, kern):
            object.__setattr__(self, 'k', kern)

        def __getattr__(self, name):
            return getattr(self.k, name)

        def calculateResidual(self, args):
            d = args.seen
            t = float(d.get('t', 0.0)) if 't' in d else None
            if mode == 'probe' and state['calls'] == 20:
                before = {k: np.array(v, copy=True) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object}
                self.k.calculateResidual(args)
                for k, v in before.items():
                    if v.shape == d[k].shape and not np.array_equal(v, d[k], equal_nan=True):
                        state['changed'][k] = (v.shape, float(np.abs(d[k] - v).max()))
                print('arrays the residual kernel changed:', sorted(state['changed']))
                print({k: v for k, v in d.items() if not isinstance(v, np.ndarray)})
                raise Stop()
            if mode == 'check':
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
            elif mode == 'shadow':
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
            elif mode == 'engine':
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
            if mode == 'check':
                G = args.seen['globalJacobian']
                pre = np.array(G, copy=True)
                self.k.calculateJacobian(args)
                post = np.array(G, copy=True)
                G[:] = pre
                engine_jacobian(d)
                err = np.abs(G - post).max() / max(np.abs(post).max(), 1e-300)
                state['worst_j'] = max(err, state.get('worst_j', 0.0))
                G[:] = post
            elif mode == 'engine':
                engine_jacobian(d)
            else:
                self.k.calculateJacobian(args)

    def factory(*a, **k):
        return Proxy(real_base(*a, **k))
    if 'rans2p' in models:
        R2.cRANS2P2D_base = factory

    # VOF and NCLS: their residual and Jacobian calls answered by the generated functors (engine_scalar.py), or checked against the C++
    # kernel on copies of the outputs (mode check). state[name] holds the recorded arguments of the last residual call and the worst
    # differences.
    scalar_outputs = {'vof': ('globalResidual', 'q_u', 'q_m', 'q_numDiff_u', 'cfl', 'ebqe_u', 'ebqe_flux'),
                      'ncls': ('globalResidual', 'q_u', 'q_m', 'q_n', 'q_dH', 'q_numDiff_u', 'cfl', 'ebqe_u', 'ebqe_grad_u', 'interface_locator')}
    scalar_methods = {'vof': ('calculateResidualElementBased', 'calculateJacobian'), 'ncls': ('calculateResidual', 'calculateJacobian')}
    engines = {}

    def scalar_factory(name, real):
        outs = scalar_outputs[name]
        resid_name, jac_name = scalar_methods[name]
        info = state.setdefault(name, {'calls': 0, 'worst': {}, 'abs_r': 0.0, 'max_r': 0.0, 'worst_j': 0.0, 'rseen': None, 'u': None, 'fallback': {}})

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
                good, why = engines[name][0].supported(d) if mode in ('engine', 'check') else (False, '')
                if mode in ('engine', 'check') and not good:
                    info['fallback'][why] = info['fallback'].get(why, 0) + 1
                    mode_here = 'proteus'
                else:
                    mode_here = mode
                if mode_here == 'check':
                    pre = {k: np.array(d[k], copy=True) for k in outs}
                    getattr(self.k, resid_name)(args, *extra)
                    post = {k: np.array(d[k], copy=True) for k in outs}
                    for k in outs:
                        d[k][:] = pre[k]
                    engines[name][0](d)
                    info.setdefault('per', {})[info['calls']] = [bool(d['lag_shockCapturing']), 0.0, 0.0]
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
                    engines[name][0](d)
                else:
                    getattr(self.k, resid_name)(args, *extra)
                info['calls'] += 1
                info['last_here'] = mode_here
                info['rseen'] = d
                info['u'] = np.array(d['u_dof'], copy=True)

            def jacobian(self, args, *extra):
                d = dict(info['rseen'])
                d.update(args.seen)
                mode_here = info['last_here'] if info['last_here'] == 'proteus' else mode     # the residual's call decides (same lag)
                if mode_here == 'check':
                    G = args.seen['globalJacobian']
                    pre = np.array(G, copy=True)
                    getattr(self.k, jac_name)(args, *extra)
                    post = np.array(G, copy=True)
                    G[:] = pre
                    engines[name][1](d)
                    ej = np.abs(G - post).max() / max(np.abs(post).max(), 1e-300)
                    info['worst_j'] = max(ej, info['worst_j'])
                    info.setdefault('per', {}).setdefault(info['calls'] - 1, [bool(d['lag_shockCapturing']), 0.0, 0.0])[2] = ej
                    G[:] = post
                elif mode_here == 'engine':
                    engines[name][1](d)
                else:
                    getattr(self.k, jac_name)(args, *extra)
        return ScalarProxy

    if mode in ('engine', 'check', 'proteus'):          # proteus mode records the dofs of VOF and NCLS for the comparison
        if 'vof' in models or mode == 'proteus':
            VOFmod.cVOF_base = scalar_factory('vof', VOFmod.cVOF_base)
        if 'ncls' in models or mode == 'proteus':
            NCLSmod.cNCLS_base = scalar_factory('ncls', NCLSmod.cNCLS_base)

    def engine_residual(d):
        raise NotImplementedError

    def engine_jacobian(d):
        raise NotImplementedError

    if mode in ('engine', 'check', 'shadow') and 'rans2p' in models:
        import engine_kernel
        engine_residual, engine_jacobian = engine_kernel.make(vt, rt, kernel)
    if mode in ('engine', 'check'):
        import engine_scalar
        for name in ('vof', 'ncls'):
            if name in models:
                engines[name] = engine_scalar.make(rt.adrh, name)

    from proteus.cli import main as pro
    case = os.path.join(HERE, '..', '..', 'test', 'TwoPhaseFlow', 'damBreakLevelSet.py')
    final = float(opts.get('T', 0.5))
    ctx = 'final_time=%r dt_output=%r he=%r genMesh=True' % (final, final, he)
    wd = os.path.dirname(out)
    os.makedirs(wd, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(wd)
    try:
        status = pro(['run', case, '-C', ctx, '-l', '1', '-v'])
    except Stop:
        status = 0
    finally:
        os.chdir(cwd)
    rank = comm.rank()
    last = state['last']
    tl = os.path.join(wd, 'timeHistory.txt')
    nsteps = sum(1 for _ in open(tl)) if os.path.exists(tl) else -1
    if last is not None:
        extra = {name + '_dof': state[name]['u'] for name in ('vof', 'ncls') if name in state and state[name]['u'] is not None}
        np.savez_compressed('%s.%d.npz' % (out, rank), rnorm=np.array(state['rnorm']), alpha=np.array(state['alpha']), t=np.array(final), nsteps=np.array(nsteps), **extra, **last)
    print('rank %d: status %s, %d residual calls' % (rank, status, state['calls']))
    if mode == 'shadow':
        print('arrays the C++ kernel changed that the engine does not write:', sorted(state['other']))
        for c, bad in state['shadow'][:20]:
            print(c, bad)
    if mode in ('engine', 'check'):
        for name in ('vof', 'ncls'):
            if name in models and name in state:
                print('rank %d: %s: %d residual calls, %s' % (rank, name, state[name]['calls'], 'calls left to proteus: ' + str(state[name]['fallback']) if state[name]['fallback'] else 'all answered by the engine'))
    if mode == 'check':
        for name in ('vof', 'ncls'):
            if name in models and name in state:
                i = state[name]
                print('rank %d: %s: %d calls; residual: largest |engine - proteus| %.2e, relative to the largest residual of the run (%.2e) %.2e; worst relative difference of the outputs %s, jacobian %.2e'
                      % (rank, name, i['calls'], i['abs_r'], i['max_r'], i['abs_r'] / max(i['max_r'], 1e-300),
                         {k: '%.1e' % v for k, v in i['worst'].items() if k != 'globalResidual'}, i['worst_j']))
    if mode == 'check':
        for name in ('vof', 'ncls'):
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
