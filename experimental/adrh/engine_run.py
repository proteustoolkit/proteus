"""A generated functor inside a real run: test/TwoPhaseFlow/damBreakLevelSet.py (RANS2P, VOF, NCLS, RDLS, MCorr; `pro run`'s own
time loop, Newton solvers, step control, MCorr's mass correction, the conservative-flux postprocessing) with RANS2P's element and
face kernels answered by the engine: the generated flow functor in vms.h's ASGS template for the element integrals (the spec's flow
sub-problem with the non-conservative inertia form and proteus's viscosity law, generator/make_inputs.py) and the engine's exterior
faces (rans2p.h, not generated). Everything else is proteus: the other four models, the assembly, the solves. engine_kernel.py does
what the C++ kernel does to its output arrays.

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
        print('%s time %.6f vs %.6f, steps %d vs %d' % (os.path.basename(fa), float(da['t']), float(db['t']), int(da['nsteps']), int(db['nsteps'])))
    return worst


class Stop(Exception):
    pass


def main(argv):
    mode = os.environ.get('ENGINE_RUN', 'engine')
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
    R2.cRANS2P2D_base = factory

    def engine_residual(d):
        raise NotImplementedError

    def engine_jacobian(d):
        raise NotImplementedError

    if mode in ('engine', 'check', 'shadow'):
        import engine_kernel
        engine_residual, engine_jacobian = engine_kernel.make(vt, rt, kernel)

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
        np.savez_compressed('%s.%d.npz' % (out, rank), rnorm=np.array(state['rnorm']), alpha=np.array(state['alpha']), t=np.array(final), nsteps=np.array(nsteps), **last)
    print('rank %d: status %s, %d residual calls' % (rank, status, state['calls']))
    if mode == 'shadow':
        print('arrays the C++ kernel changed that the engine does not write:', sorted(state['other']))
        for c, bad in state['shadow'][:20]:
            print(c, bad)
    if mode == 'check':
        print('rank %d: residual: largest |engine - proteus| %.2e over all calls, relative to the largest residual of the run (%.2e) %.2e; relative to the call\'s own largest where that is above 1e-3 of the run\'s %.2e' % (rank, state['abs_r'], state['max_r'], state['abs_r'] / state['max_r'], state['min_own']))
        print('rank %d: worst relative difference over %d calls: residual/outputs %s, jacobian %.2e' % (rank, state['calls'], {k: '%.1e' % v for k, v in state['worst_r'].items()}, state['worst_j']))
    return 0


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) < 1e-9 else 1)
    sys.exit(main(sys.argv[1:]))
