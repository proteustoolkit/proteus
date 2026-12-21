"""The ``engine`` switch: which models' element and face kernels the generated-functor engine answers.

One choice per model, ``off`` (the default), ``on`` or ``check``:

``off``    proteus's own kernel, untouched. Nothing is patched, imported or wrapped: the switch costs nothing in a run.
``on``     the engine answers the model's residual and Jacobian calls. A call the engine does not cover (a configuration no
           generated functor states: the reason is recorded) stays proteus's, so a run never changes model silently: see
           :func:`report`.
``check``  proteus's kernel drives the run; the engine answers the same call on copies of the outputs, and the two are
           compared (largest difference of each output relative to the largest entry of that output in the run so far). A
           difference above ``tolerance`` raises :class:`EngineCheckError` at the call that shows it.

The choices live on the problem: ``TwoPhaseFlowProblem.engine`` (``problem.engine.vof = 'check'``,
``problem.engine.set_all('on')``) and ``ADRProblem.run(..., engine=...)``. ``TwoPhaseFlowProblem.initializeAll`` hands them to
:func:`apply`, which is the only place a kernel is replaced. Without a deck change the environment variable
``PROTEUS_ENGINE`` sets the choices the problem starts with: ``on``, ``check``, ``off``, or per model
``vof=on,ncls=check``; ``PROTEUS_ENGINE_TOLERANCE`` the tolerance of ``check``.

Models: the level-set four (``vof``, ``ncls``, ``rdls``, ``mcorr``; 2D and 3D, the kernels of proteus.kernels.VOF, NCLS, RDLS,
MCorr) are covered today. ``flow`` (RANS2P) and the ADR family are named so that the choice exists, and ``on``/``check`` for
them raises :class:`EngineUnavailable` until their glue lands (RANS2P in runs: engine-1 row B1; ADR, TADR, Richards: engine-2).

Backends (what answers the call): ``PROTEUS_ENGINE_BACKEND`` = ``driver``, ``python`` or ``auto`` (default). ``driver`` is engine-1
row A1's model driver behind its one interface module ``experimental/adrh/engine_driver.py`` (``make(adrh, name) -> (residual,
jacobian)``; what is behind it, the numpy glue today and the C++ driver once it lands, is A1's); ``python`` is today's numpy glue
(``engine_scalar.py``, ``engine_level.py``); ``auto`` is ``driver`` when ``engine_driver`` is importable, else ``python``. Both over
the pybind module ``adrh_gen`` (``experimental/adrh/build.sh gen``, or CMake), found through ``PROTEUS_ENGINE_PATH`` (a path list; the
source tree's ``experimental/adrh`` is always searched) and ``ADRH_MODULE`` (the module's name).
"""
import importlib
import os
import sys
import time

__all__ = ["MODES", "MODELS", "EngineChoices", "EngineUnavailable", "EngineCheckError", "apply", "report", "format_report",
           "reset", "installed", "resolve_adr"]

MODES = ("off", "on", "check")

#: model name (the TwoPhaseFlowProblem.SystemPhysics.modelDict key) -> what the engine has for it today
MODELS = {
    "vof": dict(module="proteus.kernels.VOF", base="cVOF_base",
                methods=("calculateResidualElementBased", "calculateJacobian"),
                outputs=("globalResidual", "q_u", "q_m", "q_numDiff_u", "cfl", "ebqe_u", "ebqe_flux", "isActiveR", "isActiveDOF",
                         "isActiveElement")),
    "ncls": dict(module="proteus.kernels.NCLS", base="cNCLS_base",
                 methods=("calculateResidual", "calculateJacobian"),
                 outputs=("globalResidual", "q_u", "q_m", "q_n", "q_dH", "q_numDiff_u", "cfl", "ebqe_u", "ebqe_grad_u",
                          "interface_locator")),
    "rdls": dict(module="proteus.kernels.RDLS", base="cRDLS_base",
                 methods=("calculateResidual", "calculateJacobian"),
                 outputs=("globalResidual", "q_u", "q_m", "q_numDiff_u", "q_cfl", "q_dH", "ebqe_u", "ebqe_n")),
    "mcorr": dict(module="proteus.kernels.MCorr", base="cMCorr_base",
                  methods=("calculateResidual", "calculateJacobian"),
                  outputs=("globalResidual", "q_u", "q_r", "q_n", "ebqe_u", "ebqe_n", "isActiveR", "isActiveDOF",
                           "isActiveElement")),
}
#: choices that exist but have no glue yet: name -> who brings it
PLANNED = {"flow": "RANS2P in runs (engine-1 row B1, experimental/adrh/engine_rans2p.py)",
           "adr": "ADR, TADR and Richards on the engine (engine-2 row B3)"}

# measured on damBreak 2D, serial (he = 0.03, t = 1, 417-623 calls per model): the Python glue differs from proteus's kernels by at most
# 3e-12 in a residual or Jacobian and 1e-10 in RDLS's point outputs (q_dH, q_cfl); the C++ driver's gate (engine-1 row A1) is 1e-12
DEFAULT_TOLERANCE = 1.0e-8


class EngineUnavailable(RuntimeError):
    """The engine was asked for something it cannot answer (a model without glue, the module not built)."""


class EngineCheckError(AssertionError):
    """``check``: the engine and proteus's kernel differ by more than the tolerance."""


def _parse_environment(text):
    """``on`` | ``check`` | ``off`` | ``vof=on,ncls=check`` -> {model: mode} ('*' is every model)."""
    out = {}
    for item in [t.strip() for t in (text or "").split(",") if t.strip()]:
        key, _, mode = item.partition("=")
        if not _:
            key, mode = "*", key
        if mode not in MODES:
            raise ValueError("PROTEUS_ENGINE: %r is not one of %s" % (item, ", ".join(MODES)))
        out[key.strip()] = mode
    return out


class EngineChoices(object):
    """The ``engine`` choice of each model: ``off`` (default), ``on`` or ``check``. Setting an unknown model or mode raises."""

    _names = tuple(MODELS) + tuple(PLANNED)

    def __init__(self):
        object.__setattr__(self, "_modes", dict.fromkeys(self._names, "off"))
        object.__setattr__(self, "tolerance", DEFAULT_TOLERANCE)
        env = os.environ.get("PROTEUS_ENGINE")
        if env:
            for key, mode in _parse_environment(env).items():
                if key == "*":
                    self.set_all(mode)
                else:
                    setattr(self, key, mode)
        if os.environ.get("PROTEUS_ENGINE_TOLERANCE"):
            object.__setattr__(self, "tolerance", float(os.environ["PROTEUS_ENGINE_TOLERANCE"]))

    def __getattr__(self, name):
        modes = object.__getattribute__(self, "_modes")
        if name in modes:
            return modes[name]
        raise AttributeError("engine has no choice %r (models: %s)" % (name, ", ".join(self._names)))

    def __setattr__(self, name, value):
        if name == "tolerance":
            object.__setattr__(self, name, float(value))
            return
        if name not in self._modes:
            raise AttributeError("engine has no choice %r (models: %s)" % (name, ", ".join(self._names)))
        if value is True:
            value = "on"
        elif value is False or value is None:
            value = "off"
        if value not in MODES:
            raise ValueError("engine.%s = %r: choose one of %s" % (name, value, ", ".join(MODES)))
        self._modes[name] = value

    def set_all(self, mode):
        """Every model the engine covers today (the level-set four) to ``mode``."""
        for name in MODELS:
            setattr(self, name, mode)

    def as_dict(self):
        return dict(self._modes)

    def active(self):
        """{model: mode} of the models not ``off``."""
        return {k: v for k, v in self._modes.items() if v != "off"}

    def __repr__(self):
        return "EngineChoices(%s)" % ", ".join("%s=%s" % kv for kv in self._modes.items())


def resolve_adr(engine):
    """ADRProblem's engine option: validate it; anything but ``off`` raises :class:`EngineUnavailable` until the ADR family has
    glue (PLANNED['adr']). Returns the mode."""
    if engine is True:
        engine = "on"
    elif engine in (False, None):
        engine = "off"
    if engine not in MODES:
        raise ValueError("engine=%r: choose one of %s" % (engine, ", ".join(MODES)))
    if engine != "off":
        raise EngineUnavailable("engine=%r: the ADR family is not on the engine yet (%s); use engine='off'" % (engine, PLANNED["adr"]))
    return engine


# ---------------------------------------------------------------------------------------------------------------------
# the backends


class Backend(object):
    """What answers a call. ``make(name)`` returns an object with ``residual(d, *extra)``, ``jacobian(d, *extra)``,
    ``supported(d, *extra) -> (bool, why)`` and ``refused(d, *extra) -> why or None`` for the model ``name``; ``d`` is the
    dict of the call's arguments (arrays by name)."""

    name = "?"

    def make(self, name):
        raise NotImplementedError


def _search_path():
    """PROTEUS_ENGINE_PATH, then the source tree's experimental/adrh, put on sys.path (the glue modules and the compiled module live
    there)."""
    path = [p for p in os.environ.get("PROTEUS_ENGINE_PATH", "").split(os.pathsep) if p]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path.append(os.path.join(here, "experimental", "adrh"))
    for p in reversed(path):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _import_engine(*modules):
    _search_path()
    name = os.environ.get("ADRH_MODULE", "adrh_gen")
    try:
        return [importlib.import_module(m) for m in (name,) + modules]
    except ImportError as e:
        raise EngineUnavailable("the engine module %r or its glue (%s) is not importable (%s); build it with "
                                "`sh experimental/adrh/build.sh gen` and set PROTEUS_ENGINE_PATH to its directory if it is not in "
                                "the source tree" % (name, ", ".join(modules), e))


class PythonBackend(Backend):
    """Today's engine: the numpy glue of experimental/adrh/engine_scalar.py (VOF, NCLS) and engine_level.py (RDLS, MCorr) over the
    generated functors of the pybind module."""

    name = "python"

    def __init__(self):
        self.adrh, self.scalar, self.level = _import_engine("engine_scalar", "engine_level")

    def make(self, name):
        if name in ("vof", "ncls"):
            residual, jacobian = self.scalar.make(self.adrh, name)
        else:
            residual, jacobian = self.level.make(self.adrh, name)
        return _callables(residual, jacobian)


class DriverBackend(Backend):
    """Engine-1 row A1's model driver, through its one interface module ``experimental/adrh/engine_driver.py``:
    ``engine_driver.make(adrh, name) -> (residual, jacobian)``, the same shape as the glue's (``residual.supported``,
    ``jacobian.refused``). What is behind it (the numpy glue, then the C++ driver) is A1's to change; this switch does not follow."""

    name = "driver"

    def __init__(self):
        self.adrh, self.driver = _import_engine("engine_driver")

    def make(self, name):
        residual, jacobian = self.driver.make(self.adrh, name)
        return _callables(residual, jacobian)


def _callables(residual, jacobian):
    supported = getattr(residual, "supported", None) or (lambda d, *extra: (True, ""))
    refused = getattr(jacobian, "refused", None) or (lambda d, *extra: None)
    return _Callables(residual, jacobian, supported, refused)


class _Callables(object):
    def __init__(self, residual, jacobian, supported, refused):
        self.residual, self.jacobian, self.supported, self.refused = residual, jacobian, supported, refused


def _backend():
    choice = os.environ.get("PROTEUS_ENGINE_BACKEND", "auto")
    if choice == "python":
        return PythonBackend()
    if choice in ("driver", "auto"):
        try:
            return DriverBackend()
        except EngineUnavailable:
            if choice == "driver":
                raise
            return PythonBackend()
    raise ValueError("PROTEUS_ENGINE_BACKEND=%r: python, driver or auto" % choice)


# ---------------------------------------------------------------------------------------------------------------------
# the proxy that stands in for a model's C++ kernel object

class _State(object):
    def __init__(self):
        self.patched = []        # (module, attribute, original)
        self.stats = {}          # model -> dict
        self.backend = None


_STATE = _State()


def installed():
    """The {model: mode} the switch currently answers (empty when nothing is patched)."""
    return {name: s["mode"] for name, s in _STATE.stats.items()}


def _new_stats(name, mode, tolerance):
    return dict(mode=mode, tolerance=tolerance, calls=0, engine_calls=0, fallback={}, scale={}, worst={}, worst_j=0.0, abs_r=0.0, max_r=0.0,
                time_engine=0.0, time_proteus=0.0)


def _recording_namespace(real_module):
    """Stand-in for the ``cArgumentsDict`` name of one kernel module: its ArgumentsDict keeps a plain dict of what was set (the
    pybind map has no way to read the keys back)."""
    base = real_module.ArgumentsDict

    class Recording(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            object.__setattr__(self, "seen", {})

        def __setitem__(self, key, value):
            self.seen[key] = value
            super().__setitem__(key, value)

    class Namespace(object):
        ArgumentsDict = Recording

        def __getattr__(self, attr):
            return getattr(real_module, attr)

    return Namespace()


def _relative(a, b, scale, key):
    """max |a - b| over the largest |b| of this output in the run so far (``scale[key]``, updated here): a converged call's own
    residual is ~1e-14, and its rounding must not read as a relative difference of 1."""
    import numpy as np
    scale[key] = max(scale.get(key, 0.0), float(np.abs(b).max()))
    return float(np.abs(a - b).max() / max(scale[key], 1e-300))


def _proxy_class(name, real, mode, backend, stats):
    import numpy as np
    spec = MODELS[name]
    resid_name, jac_name = spec["methods"]
    outs = spec["outputs"]
    tolerance = stats["tolerance"]

    class Proxy(object):
        def __init__(self, *a, **k):
            object.__setattr__(self, "k", real(*a, **k))
            object.__setattr__(self, "engine", backend.make(name))
            object.__setattr__(self, "rseen", None)
            object.__setattr__(self, "last", "proteus")

        def __getattr__(self, attr):
            if attr == resid_name:
                return self.residual
            if attr == jac_name:
                return self.jacobian
            return getattr(self.k, attr)

        def _fail(self, what, err):
            raise EngineCheckError("engine check, %s %s: the engine and proteus's kernel differ by %.2e (relative to the run's largest entry) "
                                   "above the tolerance %.1e (call %d)" % (name, what, err, tolerance, stats["calls"]))

        def residual(self, args, *extra):
            d = args.seen
            kernel = getattr(self.k, resid_name)
            ok, why = self.engine.supported(d, *extra)
            here = mode
            if not ok:
                stats["fallback"][why] = stats["fallback"].get(why, 0) + 1
                here = "proteus"
            t0 = time.perf_counter()
            if here == "check":
                pre = {k: np.array(d[k], copy=True) for k in outs}
                kernel(args, *extra)
                post = {k: np.array(d[k], copy=True) for k in outs}
                for k in outs:
                    d[k][:] = pre[k]
                t1 = time.perf_counter()
                stats["time_proteus"] += t1 - t0
                self.engine.residual(d, *extra)
                stats["time_engine"] += time.perf_counter() - t1
                stats["engine_calls"] += 1
                for k in outs:
                    err = _relative(d[k], post[k], stats["scale"], k)
                    stats["worst"][k] = max(err, stats["worst"].get(k, 0.0))
                    if k == "globalResidual":
                        stats["abs_r"] = max(float(np.abs(d[k] - post[k]).max()), stats["abs_r"])
                        stats["max_r"] = max(float(np.abs(post[k]).max()), stats["max_r"])
                    d[k][:] = post[k]
                    if err > tolerance:
                        self._fail("residual output " + k, err)
            elif here == "on":
                self.engine.residual(d, *extra)
                stats["engine_calls"] += 1
                stats["time_engine"] += time.perf_counter() - t0
            else:
                kernel(args, *extra)
                stats["time_proteus"] += time.perf_counter() - t0
            stats["calls"] += 1
            object.__setattr__(self, "last", here)
            object.__setattr__(self, "rseen", d)

        def jacobian(self, args, *extra):
            kernel = getattr(self.k, jac_name)
            d = dict(self.rseen or {})
            d.update(args.seen)
            here = self.last if self.last == "proteus" else mode      # the residual's call decides: the same lag
            if here != "proteus":
                why = self.engine.refused(d, *extra)
                if why:
                    stats["fallback"][why] = stats["fallback"].get(why, 0) + 1
                    here = "proteus"
            t0 = time.perf_counter()
            if here == "check":
                G = args.seen["globalJacobian"]
                pre = np.array(G, copy=True)
                kernel(args, *extra)
                post = np.array(G, copy=True)
                G[:] = pre
                t1 = time.perf_counter()
                stats["time_proteus"] += t1 - t0
                self.engine.jacobian(d, *extra)
                stats["time_engine"] += time.perf_counter() - t1
                err = _relative(G, post, stats["scale"], "globalJacobian")
                stats["worst_j"] = max(err, stats["worst_j"])
                G[:] = post
                if err > tolerance:
                    self._fail("Jacobian", err)
            elif here == "on":
                self.engine.jacobian(d, *extra)
                stats["time_engine"] += time.perf_counter() - t0
            else:
                kernel(args, *extra)
                stats["time_proteus"] += time.perf_counter() - t0

    return Proxy


# ---------------------------------------------------------------------------------------------------------------------
# the switch itself


def reset():
    """Put every kernel back (tests, and a problem whose choices are all ``off`` after one that was not)."""
    for module, attr, original in reversed(_STATE.patched):
        setattr(module, attr, original)
    _STATE.patched = []
    _STATE.backend = None


def apply(choices):
    """Install the engine for the models ``choices`` (an :class:`EngineChoices`) names ``on`` or ``check``; with all ``off`` nothing
    is touched (and an earlier install is undone). Called by ``TwoPhaseFlowProblem.initializeAll`` before any model is built.
    Returns the {model: mode} installed."""
    active = choices.active()
    if not active:
        if _STATE.patched:
            reset()
        return {}
    for name in active:
        if name in PLANNED:
            raise EngineUnavailable("engine.%s = %r: not available yet: %s" % (name, active[name], PLANNED[name]))
    reset()
    _STATE.stats = {}
    backend = _backend()
    _STATE.backend = backend
    from proteus import cArgumentsDict
    for name, mode in active.items():
        spec = MODELS[name]
        module = importlib.import_module(spec["module"])
        stats = _STATE.stats[name] = _new_stats(name, mode, choices.tolerance)
        real = getattr(module, spec["base"])
        _STATE.patched.append((module, spec["base"], real))
        _STATE.patched.append((module, "cArgumentsDict", module.cArgumentsDict))
        module.cArgumentsDict = _recording_namespace(cArgumentsDict)
        setattr(module, spec["base"], _proxy_class(name, real, mode, backend, stats))
    return {name: s["mode"] for name, s in _STATE.stats.items()}


def report():
    """Per model: mode, calls, how many the engine answered, the calls left to proteus by reason, and in ``check`` the worst
    relative differences of the outputs and the Jacobian."""
    return {name: dict(s, backend=_STATE.backend.name if _STATE.backend else None) for name, s in _STATE.stats.items()}


def format_report():
    lines = []
    for name, s in report().items():
        line = "engine %-5s %-5s %5d calls, %5d answered by the engine" % (name, s["mode"], s["calls"], s["engine_calls"])
        if s["fallback"]:
            line += "; left to proteus: " + "; ".join("%s (%d)" % kv for kv in s["fallback"].items())
        if s["mode"] == "check" and s["engine_calls"]:
            line += "; worst relative difference: residual %.1e, Jacobian %.1e" % (s["worst"].get("globalResidual", 0.0), s["worst_j"])
        lines.append(line)
    return "\n".join(lines)
