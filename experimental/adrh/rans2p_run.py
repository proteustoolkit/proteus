"""RANS2P's calls answered by engine_rans2p.py inside a real run of test/TwoPhaseFlow/damBreakLevelSet.py (2D) or damBreakLevelSet3D.py
(3D): `pro run`'s own time loop, Newton solvers and step control, with VOF, NCLS, RDLS and MCorr proteus's own (engine_run.py answers
those). The flow model's `cRANS2P2D_base` / `cRANS2P_base` is wrapped; nothing else of proteus is touched.

  RANS2P_RUN=<mode> [FI_PROVIDER=tcp PETSC_OPTIONS="-mat_partitioning_type current"] [mpiexec -n R] \\
      python rans2p_run.py OUT_PREFIX [case=2d|3d] [he=0.05] [T=0.5] [noslip=1] [porosity=a,b] [refuse=key:value [refuse_every=N]]
  python rans2p_run.py compare A_PREFIX B_PREFIX            (engine_run.compare: per field, per step)

modes: proteus (the C++ kernel; the baseline), engine (the engine answers every call it covers, proteus's kernel the rest, by name), check
(the C++ kernel drives; the engine answers each call on a copy of the outputs and every array the kernel changed is compared: the largest
difference per call, relative to the run's largest entry of that array; the kernel-call times of the two are kept side by side).
Writes OUT_PREFIX.<rank>.npz (engine_run.py's format: every model's dofs after every step, the residual norms) and prints, per rank,
the calls answered and refused (by name), the per-call differences and the times.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('ADRH_MODULE', 'adrh_gen')

RES_OUTS = ('globalResidual', 'elementResidual_p_save', 'q_velocity', 'q_mom_u_acc', 'q_mom_v_acc', 'q_mom_w_acc', 'q_mass_adv', 'q_numDiff_u',
            'q_numDiff_v', 'q_numDiff_w', 'q_cfl', 'q_rho', 'q_dV', 'q_dV_last', 'ebqe_velocity', 'flux', 'isActiveElement', 'isActiveDOF_p',
            'isActiveDOF_vel', 'isActiveR')


def main(argv):
    import importlib
    mode = os.environ.get('RANS2P_RUN', 'engine')
    out = os.path.abspath(argv[0])
    opts = dict(a.split('=', 1) for a in argv[1:])
    three_d = opts.get('case', '2d') == '3d'
    final = float(opts.get('T', 0.5))
    he = float(opts.get('he', 0.4 if three_d else 0.05))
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
    if 'porosity' in opts:
        # a non-uniform porosity in the flow model's field, q_porosity = a + (b - a) (x - x_min) / Lx (VOF, NCLS, RDLS and MCorr stay proteus's)
        lo, hi = [float(v) for v in opts['porosity'].split(',')]
        real_eq = R2.Coefficients.initializeElementQuadrature

        def init_porous(self, t, cq):
            real_eq(self, t, cq)
            x = cq['x'][..., 0]
            self.q_porosity[:] = lo + (hi - lo) * (x - x.min()) / (x.max() - x.min())
        R2.Coefficients.initializeElementQuadrature = init_porous
    import engine_rans2p
    adrh = importlib.import_module(os.environ['ADRH_MODULE'])
    eng_r, eng_j = engine_rans2p.make(adrh)

    st = {'calls': 0, 'rnorm': [], 'alpha': [], 'last': None, 'refused': {}, 'r_ans': 0, 'j_ans': 0, 'rseen': None,
          't_proteus_r': 0.0, 't_engine_r': 0.0, 't_proteus_j': 0.0, 't_engine_j': 0.0, 't_call_r': 0.0, 't_call_j': 0.0,
          'worst': {}, 'abs_r': [], 'abs_j': [], 'max_r': 0.0, 'max_j': 0.0, 'unwritten': set(), 'jcalls': 0}

    class Proxy(object):
        def __init__(self, kern):
            object.__setattr__(self, 'k', kern)

        def __getattr__(self, name):
            return getattr(self.k, name)

        def calculateResidual(self, args):
            d = args.seen
            view = d
            if 'refuse' in opts and st['calls'] % int(opts.get('refuse_every', '1')) == 0:
                # a configuration the engine does not cover, made up for the test: the decision is made on a view of the arguments with
                # one changed (key:value), proteus's kernel sees the real ones; refuse_every=N: every Nth residual call only
                k, v = opts['refuse'].split(':')
                view = dict(d)
                view[k] = np.asarray(float(v))
            ok, why = eng_r.supported(view) if mode != 'proteus' else (False, '')
            if mode != 'proteus' and not ok:
                st['refused'][why] = st['refused'].get(why, 0) + 1
            st['here'] = mode if ok else 'proteus'
            t0 = time.perf_counter()
            if st['here'] == 'check':
                pre = {k: np.array(d[k], copy=True) for k in RES_OUTS if k in d}
                every = {k: np.array(v, copy=True) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object}
                t1 = time.perf_counter()
                self.k.calculateResidual(args)
                st['t_proteus_r'] += time.perf_counter() - t1
                post = {k: np.array(d[k], copy=True) for k in pre}
                st['unwritten'].update(k for k, v in every.items() if k not in pre and v.shape == d[k].shape
                                       and not np.array_equal(v, d[k], equal_nan=True))
                for k in pre:
                    d[k][:] = pre[k]
                t1 = time.perf_counter()
                eng_r(d)
                st['t_engine_r'] += time.perf_counter() - t1
                for k in pre:
                    a = np.abs(d[k].astype(float) - post[k]).max()
                    m = np.abs(post[k]).max()
                    w = st['worst'].setdefault(k, [0.0, 0.0])
                    w[0], w[1] = max(w[0], a), max(w[1], m)
                st['abs_r'].append(np.abs(d['globalResidual'] - post['globalResidual']).max())
                st['max_r'] = max(st['max_r'], np.abs(post['globalResidual']).max())
                for k in pre:
                    d[k][:] = post[k]
                st['t_call_r'] += time.perf_counter() - t0
            elif st['here'] == 'engine':
                eng_r(d)
                st['t_call_r'] += time.perf_counter() - t0
            else:
                self.k.calculateResidual(args)
                st['t_call_r'] += time.perf_counter() - t0
            st['r_ans'] += st['here'] != 'proteus'
            st['rseen'] = d
            st['calls'] += 1
            st['rnorm'].append(float(np.linalg.norm(d['globalResidual'])))
            st['alpha'].append(float(d['alphaBDF']))
            st['last'] = {k: np.array(d[k], copy=True) for k in ('p_dof', 'u_dof', 'v_dof', 'vf') if k in d}

        def calculateJacobian(self, args):
            d = dict(st['rseen'])
            d.update(args.seen)
            here = st['here']                  # the residual call's lag state and refusals decide (the same iterate)
            t0 = time.perf_counter()
            if here == 'check':
                G = args.seen['globalJacobian']
                pre = np.array(G, copy=True)
                t1 = time.perf_counter()
                self.k.calculateJacobian(args)
                st['t_proteus_j'] += time.perf_counter() - t1
                post = np.array(G, copy=True)
                G[:] = pre
                t1 = time.perf_counter()
                eng_j(d)
                st['t_engine_j'] += time.perf_counter() - t1
                st['abs_j'].append(np.abs(G - post).max())
                st['max_j'] = max(st['max_j'], np.abs(post).max())
                G[:] = post
            elif here == 'engine':
                eng_j(d)
            else:
                self.k.calculateJacobian(args)
            st['t_call_j'] += time.perf_counter() - t0
            st['j_ans'] += here != 'proteus'
            st['jcalls'] += 1

    cls2, cls3 = R2.cRANS2P2D_base, R2.cRANS2P_base
    R2.cRANS2P2D_base = lambda *a, **k: Proxy(cls2(*a, **k))
    R2.cRANS2P_base = lambda *a, **k: Proxy(cls3(*a, **k))

    import proteus.NumericalSolution as NSmod
    hist = {'t': []}
    real_post = NSmod.NS_base.postStep

    def post_step(self, model):
        real_post(self, model)
        if model is self.modelList[-1]:
            hist['t'].append(float(model.stepController.t_model))
            for m in self.modelList:
                for ci, u in m.levelModelList[-1].u.items():
                    hist.setdefault('%s_%d' % (m.name, ci), []).append(np.array(u.dof, copy=True))
    NSmod.NS_base.postStep = post_step
    from proteus.cli import main as pro
    if three_d:
        case = os.path.join(HERE, '..', '..', 'test', 'TwoPhaseFlow', 'damBreakLevelSet3D.py')
        ctx = 'final_time=%r dt_output=%r he=%r' % (final, final, he) + (' noSlip=True' if opts.get('noslip') == '1' else '')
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
    finally:
        os.chdir(cwd)
    wall = time.perf_counter() - wall0
    rank = comm.rank()
    tl = os.path.join(wd, 'timeHistory.txt')
    nsteps = sum(1 for _ in open(tl)) if os.path.exists(tl) else -1
    hists = {'hist_' + k: np.array(v) for k, v in hist.items()}
    np.savez_compressed('%s.%d.npz' % (out, rank), rnorm=np.array(st['rnorm']), alpha=np.array(st['alpha']), t=np.array(final),
                        nsteps=np.array(nsteps), time_wall=np.array(wall), time_call_r=np.array(st['t_call_r']),
                        time_call_j=np.array(st['t_call_j']), **hists, **(st['last'] or {}))
    P = 'rank %d: ' % rank
    print(P + 'status %s, %d residual calls, %d Jacobian calls; answered by the engine: residual %d, Jacobian %d; refused: %s'
          % (status, st['calls'], st['jcalls'], st['r_ans'], st['j_ans'], st['refused'] or 'none'))
    print(P + 'functors that answered: %s' % eng_r.stats['by_functor'])
    if mode == 'check' and st['abs_r']:
        ar, aj = np.array(st['abs_r']), np.array(st['abs_j'])
        print(P + 'residual per call: worst |engine - proteus| %.2e of the run\'s largest entry %.2e = %.2e (median over calls %.2e)'
              % (ar.max(), st['max_r'], ar.max() / st['max_r'], np.median(ar) / st['max_r']))
        print(P + 'Jacobian per call: worst |engine - proteus| %.2e of the run\'s largest entry %.2e = %.2e (median over calls %.2e)'
              % (aj.max(), st['max_j'], aj.max() / st['max_j'], np.median(aj) / st['max_j']))
        print(P + 'every output, worst |difference| / the run\'s largest entry of it: ' +
              ', '.join('%s %.1e' % (k, v[0] / max(v[1], 1e-300)) for k, v in st['worst'].items()))
        print(P + 'arrays proteus changed that the engine does not write: %s' % sorted(st['unwritten']))
        print(P + 'kernel-call time, residual: proteus %.3f s, engine %.3f s (%.3f s of it in the generated functors); Jacobian: proteus %.3f s, '
              'engine %.3f s (%.3f s)' % (st['t_proteus_r'], st['t_engine_r'], eng_r.stats['functor_seconds'], st['t_proteus_j'], st['t_engine_j'],
                                          eng_j.stats['functor_seconds']))
    print(P + 'wall %.2f s; flow-model kernel calls (residual + Jacobian, whatever answered): %.3f s + %.3f s' % (wall, st['t_call_r'], st['t_call_j']))
    return 0


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        import engine_run
        sys.exit(0 if engine_run.compare(sys.argv[2], sys.argv[3]) < 1e-9 else 1)
    sys.exit(main(sys.argv[1:]))
