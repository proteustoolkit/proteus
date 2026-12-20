"""The ``engine`` switch (proteus.EngineSwitch): default off, one choice per model, ``check`` against the legacy kernel.

Without the engine module (``experimental/adrh/build.sh gen``, or CMake's ``adrh_gen``) the damBreak runs skip; the switch's own
behaviour (defaults, validation, nothing patched while every choice is off) always runs.

damBreak 2D (test/TwoPhaseFlow/damBreakLevelSet.py: RANS2P, VOF, NCLS, RDLS, MCorr; he = 0.1, to t = 0.05, serial) with the
level-set four answered by the engine against the same run on proteus's kernels (measured on macOS arm64, 2026-12-20, the Python
glue of experimental/adrh/engine_scalar.py and engine_level.py): largest relative difference of the final dofs per model
4e-13 (RANS2P p), 2e-12 (u, v), 9e-13 (VOF, NCLS, RDLS), 2.5e-10 (MCorr); ``check`` over the run: largest per-call difference of an
output relative to the run's largest entry of it 4e-12 (RDLS q_numDiff_u), residuals <= 2e-13, Jacobians <= 9e-13; at he = 0.03 to t = 1
(417-623 calls per model): residuals <= 8e-13, Jacobians <= 3e-12, RDLS point outputs q_cfl 6e-11 and q_dH 1e-10 (hence the
default tolerance 1e-8 of ``check``); final dofs of ``on`` against off <= 4.7e-12 (MCorr), of ``check`` against off <= 5.4e-14.
"""
import json
import os
import subprocess
import sys

import numpy
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "step_retry_mpi.py")
ADRH = os.path.join(os.path.dirname(HERE), "experimental", "adrh")

# the run's own driver: the step_retry helper (it writes u.csv, every model's dofs) plus the switch's report at exit
WRAPPER = '''
import atexit, json, os, runpy
def dump():
    from proteus import EngineSwitch
    json.dump(EngineSwitch.report(), open("engine_report.json", "w"), default=str)
atexit.register(dump)
runpy.run_path(os.environ["ENGINE_HELPER"], run_name="__main__")
'''


def _importable(*modules):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [ADRH] + [p for p in os.environ.get("PROTEUS_ENGINE_PATH", "").split(os.pathsep) if p] + [p for p in sys.path if p]
        + [os.environ.get("PYTHONPATH", "")]))
    code = "import importlib, os; [importlib.import_module(m) for m in (os.environ.get('ADRH_MODULE', 'adrh_gen'),) + %r]" % (modules,)
    try:
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, timeout=300).returncode == 0
    except subprocess.TimeoutExpired:
        return False


needs_engine = pytest.mark.skipif(not _importable("engine_scalar", "engine_level"),
                                  reason="the engine module adrh_gen is not built (sh experimental/adrh/build.sh gen)")
# both backends of the switch: today's numpy glue, and row A1's driver interface (engine_driver.py) once it is in the tree
BACKENDS = ["python", pytest.param("driver", marks=pytest.mark.skipif(
    not _importable("engine_driver"), reason="experimental/adrh/engine_driver.py (engine-1 row A1) is not in the tree"))]


def _run(cwd, engine, **overrides):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", DECK="damBreakLevelSet.py", ENGINE_HELPER=HELPER, PROTEUS_ENGINE=engine)
    env.pop("PROTEUS_ENGINE_TOLERANCE", None)
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join(
        [ADRH] + [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.update({k: str(v) for k, v in overrides.items()})
    wrapper = os.path.join(str(cwd), "driver.py")
    with open(wrapper, "w") as fh:
        fh.write(WRAPPER)
    out = subprocess.run([sys.executable, wrapper], capture_output=True, text=True, timeout=1800, env=env, cwd=str(cwd))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    u = numpy.loadtxt(os.path.join(str(cwd), "u.csv"), delimiter=",", skiprows=1)
    with open(os.path.join(str(cwd), "engine_report.json")) as fh:
        return u, json.load(fh)


def _worst_per_model(a, b):
    assert a.shape == b.shape and numpy.abs(a[:, :4] - b[:, :4]).max() < 1e-10
    worst = {}
    for key in numpy.unique(a[:, 0]):
        k = a[:, 0] == key
        worst[int(key)] = numpy.abs(a[k, 4] - b[k, 4]).max() / (numpy.abs(a[k, 4]).max() + 1e-300)
    return worst


# ---------------------------------------------------------------------------------------------------------------------
# the switch itself: needs no engine module

def test_default_is_off_and_nothing_is_patched():
    from proteus import EngineSwitch
    from proteus.TwoPhaseFlow import TwoPhaseFlowProblem as TP
    import proteus.kernels.VOF as VOF
    import proteus.kernels.NCLS as NCLS
    import proteus.kernels.RDLS as RDLS
    import proteus.kernels.MCorr as MCorr
    before = (VOF.cVOF_base, NCLS.cNCLS_base, RDLS.cRDLS_base, MCorr.cMCorr_base, VOF.cArgumentsDict)
    if "PROTEUS_ENGINE" in os.environ:
        pytest.skip("PROTEUS_ENGINE sets the default")
    problem = TP.TwoPhaseFlowProblem()
    assert problem.engine.active() == {}
    assert set(problem.engine.as_dict().values()) == {"off"}
    assert EngineSwitch.apply(problem.engine) == {}
    assert EngineSwitch.installed() == {}
    assert before == (VOF.cVOF_base, NCLS.cNCLS_base, RDLS.cRDLS_base, MCorr.cMCorr_base, VOF.cArgumentsDict)


def test_choices_are_validated():
    from proteus import EngineSwitch
    choices = EngineSwitch.EngineChoices()
    choices.vof = "check"
    choices.ncls = True
    assert choices.active() == {"vof": "check", "ncls": "on"}
    choices.set_all("off")
    assert choices.active() == {}
    with pytest.raises(ValueError):
        choices.vof = "maybe"
    with pytest.raises(AttributeError):
        choices.vofx = "on"             # a typo is not a silent no-op
    with pytest.raises(AttributeError):
        choices.vofx


def test_environment_sets_the_starting_choices(monkeypatch):
    from proteus import EngineSwitch
    monkeypatch.setenv("PROTEUS_ENGINE", "vof=check,mcorr=on")
    assert EngineSwitch.EngineChoices().active() == {"vof": "check", "mcorr": "on"}
    monkeypatch.setenv("PROTEUS_ENGINE", "on")
    assert set(EngineSwitch.EngineChoices().active()) == set(EngineSwitch.MODELS)
    monkeypatch.setenv("PROTEUS_ENGINE", "vof=sometimes")
    with pytest.raises(ValueError):
        EngineSwitch.EngineChoices()


def test_models_without_glue_refuse():
    from proteus import EngineSwitch
    choices = EngineSwitch.EngineChoices()
    choices.flow = "on"                 # RANS2P in runs: engine-1 row B1
    with pytest.raises(EngineSwitch.EngineUnavailable):
        EngineSwitch.apply(choices)
    assert EngineSwitch.installed() == {}


def test_adr_problem_takes_the_option_and_refuses_it_for_now():
    from proteus import ADRProblem, EngineSwitch
    assert EngineSwitch.resolve_adr("off") == "off"
    for engine in ("on", "check"):
        with pytest.raises(EngineSwitch.EngineUnavailable):
            ADRProblem.run(None, None, None, engine=engine)      # refused before the problem is looked at
    with pytest.raises(ValueError):
        ADRProblem.run(None, None, None, engine="fast")


# ---------------------------------------------------------------------------------------------------------------------
# damBreak 2D on the engine

@needs_engine
@pytest.mark.parametrize("backend", BACKENDS)
def test_dambreak_2d_engine_matches_legacy(tmp_path, backend):
    legacy, none = _run(tmp_path / "off", "off")
    assert none == {}                                    # nothing was installed
    engine, report = _run(tmp_path / "on", "on", PROTEUS_ENGINE_BACKEND=backend)
    assert set(report) == {"vof", "ncls", "rdls", "mcorr"}
    for name, s in report.items():
        assert s["backend"] == backend
        assert s["engine_calls"] == s["calls"] > 0, (name, s["fallback"])     # the engine answered every call
        assert s["fallback"] == {}
    worst = _worst_per_model(legacy, engine)
    assert max(worst.values()) < 1e-8, worst


@needs_engine
@pytest.mark.parametrize("backend", BACKENDS)
def test_dambreak_2d_check_mode_agrees_call_by_call(tmp_path, backend):
    u, report = _run(tmp_path / "check", "check", PROTEUS_ENGINE_BACKEND=backend)        # raises EngineCheckError on the first call above the tolerance
    for name, s in report.items():
        assert s["engine_calls"] == s["calls"] > 0
        assert s["worst_j"] < s["tolerance"] and s["worst"]["globalResidual"] < s["tolerance"], name
    legacy, none = _run(tmp_path / "off", "off")
    worst = _worst_per_model(legacy, u)          # check mode keeps proteus's answer (to rounding: measured 6e-14, MCorr)
    assert max(worst.values()) < 1e-11, worst
