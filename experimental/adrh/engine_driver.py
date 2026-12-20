"""The engine's model driver for the scalar models (the level-set four: VOF, NCLS, RDLS, MCorr; 2D and 3D): the one interface the
engine switch (proteus/EngineSwitch.py, row A2) and engine_run.py call. C18 phase 1 (E1).

Contract (stable; what is behind it changes from the numpy glue of engine_scalar.py / engine_level.py to the C++ driver of driver.h):

  make(adrh, name, tau_lag=False, reference=False) -> (residual, jacobian)
      adrh   the compiled module (`adrh_gen`; engine_run.py imports it as rt.adrh)
      name   'vof' | 'ncls' | 'rdls' | 'mcorr'
      residual(d, *extra), jacobian(d, *extra)
             d       the kernel's argument set of ONE call: proteus's `cArgumentsDict.ArgumentsDict` of that call (or any mapping of the
                     same keys to the same numpy arrays and scalars, e.g. engine_run.py's recorded `.seen`). The Jacobian call carries
                     fewer keys than the residual call: pass the residual's merged with the Jacobian's (`merged(res, jac)`), as
                     kernel_class does.
             extra   `(useExact,)` for 'rdls' and 'mcorr' (the second argument of their `calculateResidual(args, useExact)` /
                     `calculateJacobian(args, useExact)`); nothing for 'vof' and 'ncls'.
      They do what the C++ kernel does to its output arrays: globalResidual / globalJacobian (+=; proteus zeroes them), the point
      outputs (q_u, q_m, q_numDiff_u, cfl, ...), the exterior-face outputs, the active marks. Nothing is returned.
      residual.supported(d, *extra) -> (True, '') | (False, reason): False says the call stays proteus's (the reason is reported).
      jacobian.refused(d, *extra) -> '' | reason: a Jacobian route the engine does not have ('mcorr' only; the residual stays the engine's).
      residual.lag: the scalar SUPG lag state ('vof', 'ncls' with tau_lag); residual.lag.commit() after an accepted step.

  kernel_class(real_base, name, mode, stats, ...) -> class
      A drop-in for proteus.kernels.{VOF,NCLS,RDLS,MCorr}.c{VOF,NCLS,RDLS,MCorr}_base (replace the module attribute before the model is
      built, as engine_run.py does): `calculateResidual[ElementBased]` / `calculateJacobian` are answered by the engine
        mode 'engine'   the engine answers every call it supports, proteus's kernel the others (the reason is counted in stats['fallback']);
        mode 'check'    proteus's kernel answers; the engine runs on a copy of the outputs; the worst relative difference over all calls is
                        kept in stats (the 1e-12 gate);
        mode 'proteus'  proteus's kernel; the dofs are recorded for comparisons.
      Everything else is forwarded to the real kernel object.  stats is a dict (see `new_stats`).
"""
import time

import numpy as np

OUTPUTS = {'vof': ('globalResidual', 'q_u', 'q_m', 'q_numDiff_u', 'cfl', 'ebqe_u', 'ebqe_flux', 'isActiveR', 'isActiveDOF', 'isActiveElement'),
           'ncls': ('globalResidual', 'q_u', 'q_m', 'q_n', 'q_dH', 'q_numDiff_u', 'cfl', 'ebqe_u', 'ebqe_grad_u', 'interface_locator'),
           'rdls': ('globalResidual', 'q_u', 'q_m', 'q_numDiff_u', 'q_cfl', 'q_dH', 'ebqe_u', 'ebqe_n'),
           'mcorr': ('globalResidual', 'q_u', 'q_r', 'q_n', 'ebqe_u', 'ebqe_n', 'isActiveR', 'isActiveDOF', 'isActiveElement')}
METHODS = {'vof': ('calculateResidualElementBased', 'calculateJacobian'), 'ncls': ('calculateResidual', 'calculateJacobian'),
           'rdls': ('calculateResidual', 'calculateJacobian'), 'mcorr': ('calculateResidual', 'calculateJacobian')}


class ArgsView(object):
    """A flat read-only mapping over proteus's `ArgumentsDict` (which keeps its keys in six typed maps and has no `get` or `in`)."""
    TYPED = ('darray', 'iarray', 'larray', 'dscalar', 'iscalar', 'lscalar')

    def __init__(self, args):
        self.args = args

    def __getitem__(self, key):
        for t in self.TYPED:
            try:
                return getattr(self.args, t)[key]
            except (RuntimeError, KeyError):
                continue
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        try:
            self[key]
        except KeyError:
            return False
        return True


def as_mapping(args):
    """The recorded flat dict of a recording ArgumentsDict (engine_run.py), else a view of the ArgumentsDict itself."""
    seen = getattr(args, 'seen', None)
    return seen if seen is not None else ArgsView(args)


class Merged(object):
    """The residual call's keys with the Jacobian call's over them (the Jacobian's argument set is smaller)."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def __getitem__(self, key):
        try:
            return self.second[key]
        except KeyError:
            return self.first[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return key in self.second or key in self.first


def merged(residual_args, jacobian_args):
    return Merged(residual_args, jacobian_args)


class _Clock(object):
    """Seconds spent in the C++ driver's calls (engine_run.py reports it as `time_<model>_generated`)."""
    seconds = 0.0


def make(adrh, name, tau_lag=False, reference=False, cxx=None):
    """(residual, jacobian) for the sub-problem `name`; see the module docstring. The C++ driver (module `adrh.driver`, driver.cpp)
    answers the plain calls: no solid in the domain, no useExact, no elliptic redistancing. A call outside that is answered by the
    numpy layers (engine_scalar.py, engine_level.py), whose `supported` still decides whether the engine answers at all. With
    `cxx=False` (or ENGINE_DRIVER=numpy, or a module without `driver`) everything is the numpy layers'."""
    if name not in ('vof', 'ncls', 'rdls', 'mcorr'):
        raise ValueError("no engine model '%s' (vof, ncls, rdls, mcorr)" % name)
    if name in ('vof', 'ncls'):
        import engine_scalar
        legacy = engine_scalar.make(adrh, name, tau_lag=tau_lag, reference=reference)
    else:
        import engine_level
        legacy = engine_level.make(adrh, name)
    import os
    if cxx is None:
        cxx = hasattr(adrh, 'driver') and os.environ.get('ENGINE_DRIVER', 'cxx') != 'numpy'
    if not cxx or reference:
        return legacy
    return _cxx(adrh, name, tau_lag, legacy)


def _cxx(adrh, name, tau_lag, legacy):
    lres, ljac = legacy
    clock = _Clock()
    clock.seconds = 0.0
    used = getattr(lres, 'used', None)
    if used is None:
        used = {}                      # the functors that answered a residual call, and how many times

    def nspace(d):
        return d['mesh_l2g'].shape[1] - 1

    if name in ('vof', 'ncls'):
        lag = lres.lag
        buf = {}

        def run(d, jac):
            nS = nspace(d)
            fn = lres.configure(d)
            params = {}
            if tau_lag:
                if jac:
                    params['aLast'] = lag.last
                else:
                    shape = (d['mesh_l2g'].shape[0], d['dV_ref'].shape[0], nS)
                    if buf.get('a') is None or buf['a'].shape != shape:
                        buf['a'] = np.zeros(shape)
                    if lag.last is None:          # before the first step there is no previous level: its own a (one extra call, once)
                        r0 = np.array(d['globalResidual'], copy=True)           # the priming call adds to it: undone below
                        adrh.driver(name, False, fn, nS, d, {'aLast': np.ones(shape), 'aOut': buf['a']})
                        d['globalResidual'][:] = r0
                        lag.now = np.array(buf['a'], copy=True)
                        lag.last = np.array(lag.now, copy=True)
                    params['aLast'], params['aOut'] = lag.last, buf['a']
            adrh.driver(name, jac, fn, nS, d, params)
            if tau_lag and not jac:
                lag.now = buf['a']
            return fn

        def residual(d, *extra):
            if lres.solid_on(d):
                return lres(d, *extra)
            fn = run_timed(d, False)
            used[fn] = used.get(fn, 0) + 1

        def jacobian(d, *extra):
            if lres.solid_on(d):
                return ljac(d, *extra)
            run_timed(d, True)
    else:
        def plain(d, extra):
            useExact = int(extra[0]) if extra else 0
            if useExact != 0:
                return False
            return not (name == 'mcorr' and lres.has_solid(d))

        def run(d, jac, extra):
            nS = nspace(d)
            lres.configure(d)
            fn = lres.functor_of(d, 0)
            params = {'epsFact': lres.eps_fact} if name == 'rdls' else {}
            adrh.driver(name, jac, fn, nS, d, params)
            return fn

        def residual(d, *extra):
            if not plain(d, extra):
                return lres(d, *extra)
            fn = run_timed(d, False, extra)
            used[fn] = used.get(fn, 0) + 1

        def jacobian(d, *extra):
            if not plain(d, extra):
                return ljac(d, *extra)
            run_timed(d, True, extra)

    def run_timed(d, jac, extra=()):
        t0 = time.perf_counter()
        try:
            return run(d, jac, extra) if name in ('rdls', 'mcorr') else run(d, jac)
        finally:
            clock.seconds += time.perf_counter() - t0

    residual.supported, jacobian.supported = lres.supported, ljac.supported
    if hasattr(ljac, 'refused'):
        jacobian.refused = ljac.refused
    residual.used = used
    if name in ('vof', 'ncls'):
        residual.lag = lres.lag
    residual.clock = clock
    return residual, jacobian


def new_stats():
    return {'calls': 0, 'worst': {}, 'abs_r': 0.0, 'max_r': 0.0, 'worst_j': 0.0, 'rseen': None, 'u': None, 'fallback': {}, 'time': 0.0}


def kernel_class(real, name, mode, stats=None, engines=None, adrh=None, tau_lag=False, reference=False):
    """See the module docstring. `engines` maps name -> (residual, jacobian) (made on first use with `adrh` if absent)."""
    outs = OUTPUTS[name]
    resid_name, jac_name = METHODS[name]
    info = new_stats() if stats is None else stats
    engines = {} if engines is None else engines

    def engine():
        if name not in engines:
            engines[name] = make(adrh, name, tau_lag=tau_lag, reference=reference)
        return engines[name]

    class KernelProxy(object):
        def __init__(self, *a, **k):
            object.__setattr__(self, 'k', real(*a, **k))

        def __getattr__(self, attr):
            if attr == resid_name:
                return self.residual
            if attr == jac_name:
                return self.jacobian
            return getattr(self.k, attr)

        def residual(self, args, *extra):
            d = as_mapping(args)
            good, why = engine()[0].supported(d, *extra) if mode in ('engine', 'check') else (False, '')
            if mode in ('engine', 'check') and not good:
                info['fallback'][why] = info['fallback'].get(why, 0) + 1
                mode_here = 'proteus'
            else:
                mode_here = mode
            t0 = time.perf_counter()
            if mode_here == 'check':
                pre = {k: np.array(d[k], copy=True) for k in outs}
                every = {k: np.array(v, copy=True) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object} if hasattr(d, 'items') else {}
                getattr(self.k, resid_name)(args, *extra)
                post = {k: np.array(d[k], copy=True) for k in outs}
                # every other array the C++ kernel changed: the engine does not write it (reported once at the end)
                info.setdefault('unwritten', set()).update(k for k, v in every.items() if k not in outs and v.shape == d[k].shape
                                                           and not np.array_equal(v, d[k], equal_nan=True))
                for k in outs:
                    d[k][:] = pre[k]
                engine()[0](d, *extra)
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
                engine()[0](d, *extra)
            else:
                getattr(self.k, resid_name)(args, *extra)
            info['time'] += time.perf_counter() - t0
            info['calls'] += 1
            info['last_here'] = mode_here
            info['rseen'] = d
            info['u'] = np.array(d['u_dof'], copy=True)

        def jacobian(self, args, *extra):
            d = merged(info['rseen'], as_mapping(args))
            mode_here = info['last_here'] if info['last_here'] == 'proteus' else mode     # the residual's call decides (same lag)
            refused = getattr(engine()[1], 'refused', None) if mode in ('engine', 'check') else None
            if mode_here in ('engine', 'check') and refused is not None and refused(d, *extra):
                # a Jacobian route the engine does not have (MCorr's nodal finite-difference one under useExact): proteus's matrix, the
                # residual stays the engine's (the two are independent calls)
                why = refused(d, *extra)
                info['fallback'][why] = info['fallback'].get(why, 0) + 1
                mode_here = 'proteus'
            t0 = time.perf_counter()
            if mode_here == 'check':
                G = d['globalJacobian']
                pre = np.array(G, copy=True)
                getattr(self.k, jac_name)(args, *extra)
                post = np.array(G, copy=True)
                G[:] = pre
                engine()[1](d, *extra)
                ej = np.abs(G - post).max() / max(np.abs(post).max(), 1e-300)
                info['worst_j'] = max(ej, info['worst_j'])
                info.setdefault('per', {}).setdefault(info['calls'] - 1, [bool(d.get('lag_shockCapturing', 0)), 0.0, 0.0])[2] = ej
                G[:] = post
            elif mode_here == 'engine':
                engine()[1](d, *extra)
            else:
                getattr(self.k, jac_name)(args, *extra)
            info['time'] += time.perf_counter() - t0

    return KernelProxy
