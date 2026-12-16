"""MCorr and MCorr3P ``correctionType`` 'dg' (ElementNewton) and 'dgp0' (ElementConstantNewton): the element solves, serial and on 2 ranks (C0 round 27).

The element solves drive each element's own mass imbalance, int theta (H(phi + u) - H_vof) dV, to zero with a local u. They have no root
where H(phi + u) does not depend on u (an element outside the smoothed Heaviside band), and used to run Newton there anyway
(du = -R/J, J ~ 0: |q_u| 1e12 and more). Now an element with a singular Jacobian keeps u = 0, a step that does not decrease the residual is undone, the
damped steps start from the iterate the step started from, and the debugging prints are gone. ``mcorr3p_correction_mpi.py``
(MCORR_MODEL = MCorr: the damBreakLevelSet deck with RANS2P, VOF, NCLS, RDLS and MCorr, t = 0.05; MCorr3P: the 2D rising bubble, t = 0.004)
reports the element sums of the residual before the solve (u = 0, from a first call with no Newton iterations) and after.

Measured on ceds-model (sum over the owned elements of |int r dV|, before -> after; max |q_u|):

  MCorr   dg     1.84e-2 -> 1.86e-3 (serial), 1.85e-3 (2 ranks); 0.37 / 0.35
  MCorr   dgp0   1.32e-1 -> 1.55e-3 (both);                      4.5   (an element needs a large shift: its root is far)
  MCorr3P dg     1.16e-2 -> 7.0e-4 (both, 1e-13);               0.19
  MCorr3P dgp0   3.83e-2 -> 9.4e-3 (both, 1e-13; its 38 corrected elements: 6e-11); 0.09

The remaining imbalance is in the elements without a root in reach; the correction is in q_u and the CG dofs of the model stay 0 (so
``massConservationError`` is that of 'none'). 'dg' is not rank independent to round-off: the local solve is a discontinuous map (a
pivot or a line search decision), so a 1e-10 difference in the coupled state moves one element (88 against 87 corrected, 1% in the sum).
"""
import importlib.util
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_output", os.path.join(HERE, "launch_output.py"))
launch_output = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch_output)
HELPER = os.path.join(HERE, "mcorr3p_correction_mpi.py")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def _run(cwd, model, correction, ranks):
    env = dict(os.environ, OMP_NUM_THREADS="1", CORRECTION=correction, MCORR_MODEL=model)
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [HERE, env.get("PYTHONPATH", "")]).strip(os.pathsep)
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    launch_output.run(argv, cwd=cwd, env=env, timeout=1200)
    return json.load(open(os.path.join(str(cwd), "mcorr3p.json")))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    cache = {}

    def go(model, correction, ranks):
        key = (model, correction, ranks)
        if key not in cache:
            cache[key] = _run(tmp_path_factory.mktemp("%s_%s_%d" % key), *key)
        return cache[key]
    return go


@pytest.mark.parametrize("model", ["MCorr", "MCorr3P"])
@pytest.mark.parametrize("correction, solver", [("dg", "ElementNewton"), ("dgp0", "ElementConstantNewton")])
def test_the_element_solve_is_bounded_and_reduces_the_imbalance(run, model, correction, solver):
    r = run(model, correction, 1)
    assert r["solver"] == solver and r["finite"]
    assert r["distinct"] == 1, "the dofs of the model stay 0: a CG dof cannot hold an element-wise correction"
    assert r["n_moved"] > 0
    assert r["qu_max"] < 10.0, "the element Newton diverges again (1e12 'dg', 1e5 'dgp0' before)"
    # the imbalance falls by 10x ('dg' MCorr), 85x ('dgp0' MCorr), 17x ('dg' MCorr3P), 4x ('dgp0' MCorr3P): the elements without a root stay
    assert r["sum_abs_residual"] < 0.3 * r["sum_abs_before"], r


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("model", ["MCorr", "MCorr3P"])
@pytest.mark.parametrize("correction, rtol", [("dg", 0.25), ("dgp0", 1e-6)])
def test_two_ranks_give_the_serial_element_solve(run, model, correction, rtol):
    s, p = run(model, correction, 1), run(model, correction, 2)
    # 'dgp0' is partition independent to the round off (1e-12 measured). 'dg' is not bit for bit and is not meant to be: it feeds its
    # correction back into the next step's state, the state differs at the round off between ranks (1e-15 in the mass error, and
    # that differs between platforms: FMA, the order of the sums), and the local solve is discontinuous (an element on either side
    # of the branch of the Heaviside band moves or not). The element imbalance of the run then differs by a few percent, and the
    # difference depends on the platform: 3.8% on x86 (ceds-model), 8% on linux-aarch64 and Apple Silicon CI (0.0197 vs 0.0213).
    # So 'dg' is compared at 25% on the sums and, on each rank count, by the bounds the serial test asserts (finite, bounded
    # q_u, the imbalance falling below 0.3 of the one before the solve); the counts of moved elements stay within 1.
    for key in ("sum_abs_before", "sum_abs_residual"):
        assert p[key] == pytest.approx(s[key], rel=rtol), (key, s, p)
    if correction == "dg":
        for r in (s, p):
            assert r["finite"] and r["distinct"] == 1 and r["qu_max"] < 10.0
            assert r["sum_abs_residual"] < 0.3 * r["sum_abs_before"], r
    assert abs(p["n_moved"] - s["n_moved"]) <= (1 if correction == "dg" else 0)
