"""FLCBDF with a tight error tolerance on both the level set and the VOF model must not stall.

The lagged shock capturing of NCLS and VOF used to take the BDF time derivative into its residual.
Per step the level set changes by about 1e-3 however small dt is, so that derivative grows like
1/dt, the viscosity (numDiff * dt ~ const) with it, and the controller kept cutting dt: vortex2D
died at t = 0.9326 with "step size reduced to machine precision" (dt_min only worked around it).
FLCBDF now keeps the time term out of the shock capturing residual.

The run is the hot start measurement harness, test/hotstart_measure, in a subprocess.
"""
import os
import subprocess
import sys

import pytest

h5py = pytest.importorskip("h5py")

here = os.path.dirname(os.path.abspath(__file__))
harness = os.path.join(here, "hotstart_measure")
experimental = os.path.join(os.path.dirname(here), "experimental", "flcbdf")


def test_flcbdf_with_a_tight_tolerance_on_ls_and_vof_passes_the_old_stall_time(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="1", HS_TI_LS="flcbdf", HS_TI_VOF="flcbdf",
               HS_FLCBDF_TOL="1e-4", HS_ENDN="12",
               PYTHONPATH=os.pathsep.join([harness, os.environ.get("PYTHONPATH", "")]))
    env.pop("HS_DTMIN", None)
    run = subprocess.run([sys.executable, os.path.join(harness, "run_case.py"), str(tmp_path), "flcbdf", "1", "full"],
                         env=env, capture_output=True, text=True, timeout=600)
    # no skip: flcbdfWrappers is built by setup.py since 2026-11-30 (C14 decision D10)
    assert run.returncode == 0, run.stderr[-2000:]
    # t = 1.2 is past the stall at 0.93; the last archived step exists only if the run got there
    with h5py.File(tmp_path / "hs_flcbdf1.h5", "r") as f:
        assert "u_t12" in f


def _case(out, mode, n, endn=None):
    env = dict(os.environ, OMP_NUM_THREADS="1", HS_TI_LS="flcbdf", HS_TI_VOF="flcbdf",
               PYTHONPATH=os.pathsep.join([harness, os.environ.get("PYTHONPATH", "")]))
    if endn is not None:
        env["HS_ENDN"] = str(endn)
    cmd = [sys.executable, os.path.join(harness, "run_case.py"), str(out), "flcbdf", "1", mode] + ([str(n)] if mode != "full" else [])
    run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]


def test_flcbdf_hot_start_is_the_run_that_was_not_stopped(tmp_path):
    """FLCBDF on ls and vof (vortex2D, default tolerance), stopped at step 6 and continued to 10: the fields are the
    uninterrupted run's to 1e-10 (measured 2026-11-30, serial, Mac: bitwise; linux-aarch64 CI: not bitwise). Two ranks to two ranks: 4e-14; another rank count restarts the
    history and is 0.5-1.2 off (the partition-crossing state, C14 M1, is the open item)."""
    import numpy as np
    _case(tmp_path / "full", "full", 0, endn=10)
    _case(tmp_path / "hot", "stop", 6)
    _case(tmp_path / "hot", "hot", 6, endn=10)
    name = "hs_flcbdf1.h5"
    worst = 0.0
    with h5py.File(tmp_path / "full" / name, "r") as a, h5py.File(tmp_path / "hot" / name, "r") as b:
        for step in range(7, 11):
            for f in ("u", "vof"):
                x, y = np.array(a["%s_t%d" % (f, step)]).ravel(), np.array(b["%s_t%d" % (f, step)]).ravel()
                worst = max(worst, np.linalg.norm(x - y) / np.linalg.norm(x))
    # bitwise on macOS arm64 and (CI) linux-64; linux-aarch64 is not bitwise at step 7 (last-bit platform difference, as the
    # 1e-10 of test_hotstart_state.py's VBDF test); a restart is 0.5 off, so this cannot pass by restarting
    assert worst < 1e-10, worst
