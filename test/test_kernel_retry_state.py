"""A step that is retried must give the state of a run that was never retried (C0 round 21).

A failed solve makes the system step controller run the step again from the state the step started with
(``NumericalSolution.restoreSystemStepState``). Whatever a failed attempt changed and the retry does not put back, the
retried step reads: the stage counter of an SSP integrator (``VOS3P.RKEV.lstage`` went up by the attempt's stages, and
``updateStage`` tripped ``assert self.lstage <= self.timeOrder`` at the retried step's last stage; found by the
bed_sediment restart of test_hotstart_repartition, whose scrambled start made a solve fail), TADR's carried mass, the
shallow-water models' first-step set-up.

``retry_inject.py`` runs one of the partition-independence helpers (serial, a small deck per kernel) with the n-th
solve of the run reported as failed after it ran, and the step size kept across the retry (the controllers halve
it, and half a step is another run). The retried step is then the failed step again, and the end of the run must be
the end of the run without the failure, bit for bit: the dofs of every model, compared with ``==``.

``RETRY_NOSTAGE=1`` is the control: the SSP stage counter is left where the attempt put it (the state before this
round), and the run stops in the assert.
"""
import importlib.util
import os
import shutil
import sys

import numpy
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_output", os.path.join(HERE, "launch_output.py"))
launch_output = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch_output)
INJECT = os.path.join(HERE, "retry_inject.py")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()

#: kernel -> (helper script, its environment, the failed solves): three-stage SSP where the kernel has them. A failed
#: solve is one that leaves the integrator's stage counter up: the last stage of the first step (the first step's
#: preStep runs again), a middle stage of the second step (a step that is part way through its stages). The deck of
#: NCLS has two stages, and a first stage fails before the counter moves, so its calls are second stages.
KERNELS = {
    "vos3p": ("vos_partition_mpi.py", {"OPTS": "SSPOrder=3"}, (3, 5)),
    "vof": ("vof_fct_partition_mpi.py", {"MODEL": "VOF", "TIMEORDER": 3}, (3, 5)),
    "vof3p": ("vof_fct_partition_mpi.py", {"MODEL": "VOF3P", "TIMEORDER": 3}, (3, 5)),
    "tadr": ("tadr_partition_mpi.py", {"OPTS": "SSPOrder=3"}, (3, 5)),
    "sw2dcv": ("sw2dcv_partition_mpi.py", {}, (3, 5)),
    "gn_sw2dcv": ("gn_sw2dcv_partition_mpi.py", {}, (3, 5)),
    # NCLS (SSP, order 2) with its redistancing, and NCLS + VOF + mass correction: PAR=False is LU, a PETSc Krylov solve
    # warm starts from the failed attempt's solution and differs in the last bit (6.7e-16 on the mass correction deck)
    "ncls": ("ncls_edge_partition_mpi.py", {}, (4, 6)),
    "ncls_vof_mcorr": ("mcorr_partition_mpi.py", {"PAR": "False"}, (3, 5)),
    # Richards (the 1D sand column, Galerkin: Newton with the weak flux and the lagged van Genuchten state) and m_comp_co2 (the
    # hydrostatic column, two-phase compositional flow; direct LU, its deck needs it): step_retry_mpi.py runs the deck under parun
    # the ymf dam break with RDLS stabilization `lagged: true` (pro_run_mpi.py through the dispatch): the lag reads the dH the previous
    # residual left, so a retry after RDLS's (or a later model's) solve needs RDLS.SubgridError's dH back (the end of the run was 0.58
    # off in the pressure without it). The failed solve is the first step's (call 2 of the model's: call 1 is the initial redistancing)
    "rdls_lag": ("pro_run_mpi.py", {"RDLS_LAGGED": 1, "RETRY_MODEL": "rdls"}, (2, 4)),
    "rdls_lag_mcorr": ("pro_run_mpi.py", {"RDLS_LAGGED": 1, "RETRY_MODEL": "mcorr"}, (2, 4)),
    "richards": ("step_retry_mpi.py", {"DIR": "richards", "SO": "re_vgm_sand_10m_1d_p.py re_vgm_sand_10m_1d_c0p1_n.py",
                                       "OPTS": "num='galerkin'"}, (2, 3)),
    # the monitor-function mesh motion (MoveMeshMonitor: five fixed steps, each displacing the mesh): its time scalars
    # (t, t_last, nt, dt_last, ...) and the model's mesh time are state a failed attempt moves (C14 round 6)
    "movemesh_monitor": ("step_retry_mpi.py", {"DIR": "MoveMeshMonitor", "SO": "movemesh_monitor_steps_so.py -O petsc.options.asm",
                                               "OPTS": "", "STEPEXACT": "1"}, (2, 3)),
    "m_comp_co2": ("step_retry_mpi.py", {"DIR": "m_comp_co2", "SO": "m_comp_co2_p.py m_comp_co2_n.py", "OPTS": "case='hydrostatic'",
                                         "PETSC_OPTIONS": "-ksp_type preonly -pc_type lu -pc_factor_mat_solver_type superlu"},
                   (3, 5)),
}

_clean = {}


def _run(ranks, cwd, script, env, **overrides):
    cwd.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ, OMP_NUM_THREADS="1")
    e.setdefault("FI_PROVIDER", "tcp")
    e.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    e.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    e["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [e.get("PYTHONPATH", "")]).strip(os.pathsep)
    e.update({k: str(v) for k, v in env.items()})
    e.update({k: str(v) for k, v in overrides.items()})
    argv = [sys.executable, INJECT, os.path.join(HERE, script)]
    if ranks > 1:
        argv = [MPIEXEC, "-n", str(ranks)] + argv
    return launch_output.run(argv, cwd=cwd, env=e, timeout=1800)


def _dofs(cwd, ranks):
    return [dict(numpy.load(os.path.join(str(cwd), "dofs_rank%d.npz" % r))) for r in range(ranks)]


def _counts(cwd):
    words = open(os.path.join(str(cwd), "retry_inject.txt")).read().split()
    return dict(zip(words[0::2], map(int, words[1::2])))


def _same(a, b):
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert sorted(ra) == sorted(rb)
        for k in ra:
            assert numpy.array_equal(ra[k], rb[k]), "%s: max |difference| %g" % (k, numpy.abs(ra[k] - rb[k]).max())


def _compare(kernel, call, ranks, tmp_path):
    script, env, _ = KERNELS[kernel]
    if script == "pro_run_mpi.py":
        pytest.importorskip("ymf.symbolic.split")
    key = (kernel, ranks)
    if key not in _clean:
        _run(ranks, tmp_path / "clean", script, env)
        _clean[key] = _dofs(tmp_path / "clean", ranks)
    _run(ranks, tmp_path / "retried", script, env, RETRY_CALL=call, RETRY_KEEPDT=1)
    counts = _counts(tmp_path / "retried")
    assert counts["failures"] == 1 and counts["retries"] >= 1, counts
    _same(_clean[key], _dofs(tmp_path / "retried", ranks))


CASES = [(kernel, call) for kernel in sorted(KERNELS) for call in KERNELS[kernel][2]]


@pytest.mark.parametrize("kernel,call", CASES)
def test_retried_step_is_the_step_without_the_failure(kernel, call, tmp_path_factory):
    _compare(kernel, call, 1, tmp_path_factory.mktemp("%s%d" % (kernel, call)))


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("kernel", ["vos3p", "tadr"])
def test_retried_step_on_two_ranks(kernel, tmp_path_factory):
    _compare(kernel, 5, 2, tmp_path_factory.mktemp("%s2" % kernel))


def test_without_the_stage_counter_restored_the_retry_stops_in_the_assert(tmp_path):
    script, env, _ = KERNELS["vos3p"]
    with pytest.raises(AssertionError) as e:
        _run(1, tmp_path, script, env, RETRY_CALL=5, RETRY_KEEPDT=1, RETRY_NOSTAGE=1)
    assert "self.lstage <= self.timeOrder" in str(e.value)


def test_without_the_rdls_dH_restored_the_lagged_retry_is_another_run(tmp_path):
    """The control of rdls_lag: RDLS.SubgridError's state() and set_state() do nothing (RDLS_NOSTATE=1), as before this round."""
    pytest.importorskip("ymf.symbolic.split")
    script, env, _ = KERNELS["rdls_lag"]
    _run(1, tmp_path / "clean", script, env)
    _run(1, tmp_path / "retried", script, env, RETRY_CALL=2, RETRY_KEEPDT=1, RDLS_NOSTATE=1)
    a, b = _dofs(tmp_path / "clean", 1)[0], _dofs(tmp_path / "retried", 1)[0]
    assert max(numpy.abs(a[k] - b[k]).max() for k in a) > 1e-3
