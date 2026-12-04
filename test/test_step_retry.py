"""A retried system step gives the answer of a run that took the same steps without failing.

When a model's solve fails, the system step is cut and retried. The retry used to start from the failed attempt:
the models' dofs were the failed iterate (CLSVOF builds its normals "at t_n" from that initial guess), the dof
history was shifted a second time, and a model that had finished in the failed attempt kept the lags its postStep had
moved forward (CLSVOF's previous solution and velocity, RANS3PF's boundary velocity). NumericalSolution now restores
every model to the start of the system step (dofs and the state() of its lagged objects) before the retry.

One forced failure of the named model; largest relative difference, over every model, against a failure-free run
that lands on the same accepted times (measured, macOS arm64; velocity before):
  fillingTank         CLSVOF 5.7e-3, RANS3PF 1.3e-1, PresInc 1.3e-1, Pres 4.5e-1   after: 5.6e-13
  damBreakLevelSet    VOF, NCLS, RDLS or MCorr 6.1e-2 (RANS2P 2.6e-15)             after: 3.8e-13
The retry also read the failed attempt's fields at the quadrature points (RANS2P reads VOF's and NCLS's), and RANS2P
and RANS3PF wrote a history row for the failed attempt; both are covered here.
Round 4 (same measure; before is main 9fca0b95):
  rising_bubble_rans3p  MCorr3P (or RANS3PF, PresInc) failure 7.6e-1   after: 2.7e-13   the solver's unknowns (uList)
                        were rebuilt from the dofs; RDLS's are not its dofs at the start of a step
                        Pres failure                 1.1e-5    after: 2.7e-13   RANS3PF's ebqe_velocity_last, which
                        PresInc's postStep sets, was not in RANS3PF's state()
  damBreakLevelSet interface=1 (RANS2P + CLSVOF), CLSVOF failure 1.1e-3   after: 0.0   CLSVOF's interface locator
  SWFlow circular_damBreak, SW2DCV failing in a middle SSP stage: crashed (stage counter past the order)   after: 0.0
                        the integrator's stage counter, stage values, the transport's *_dof_old and dLow are its state()
A failure in the first step (C17/C14 round 1): the replay could not take the forced run's first step, whose dt
initialize_dt_system chose; the system step controller now takes a schedule (so.systemStepSchedule) for every step.
And CLSVOF's spin-up for a discontinuous initial condition runs in the first solve and clears coefficients.disc_ICs,
which was not in its state(): the retry skipped the spin-up and diverged (three cuts instead of one).
  damBreakLevelSet    VOF failure in step 1      5.0e-2 (replay's first step 1e-3, not 5e-4)   after: 0.0
  fillingTank         CLSVOF failure in step 1   1.03 (schedule alone 3.0e-1)                   after: 3.4e-14
(The 16% first reported was mostly the different step sequence: the same steps without a failure differ from the
default run by 15-17% in velocity at t=0.05; fillingTank is that sensitive to dt.)
"""
import os
import subprocess
import sys

import numpy
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "step_retry_mpi.py")


def _run(cwd, **overrides):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.update({k: str(v) for k, v in overrides.items()})
    out = subprocess.run([sys.executable, HELPER], capture_output=True, text=True, timeout=1800, env=env, cwd=str(cwd))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    return (numpy.loadtxt(os.path.join(str(cwd), "u.csv"), delimiter=",", skiprows=1),
            os.path.join(str(cwd), "accepted.txt"))


def _worst(a, b):
    assert a.shape == b.shape and numpy.abs(a[:, :4] - b[:, :4]).max() < 1e-10
    worst = 0.0
    for key in numpy.unique(a[:, 0]):
        k = a[:, 0] == key
        worst = max(worst, numpy.abs(a[k, 4] - b[k, 4]).max() / (numpy.abs(a[k, 4]).max() + 1e-300))
    return worst


_LU = "-rans2p_ksp_type preonly -rans2p_pc_type lu -rans2p_pc_factor_mat_solver_type superlu"

CASES = {
    "fillingTank-clsvof": dict(DECK="fillingTank.py", ATOL=1e-9, FAILMODEL="clsvof", FAILAT=10, BIGAUGES="1,2,3,4"),
    "fillingTank-pressureIncrement": dict(DECK="fillingTank.py", ATOL=1e-9, FAILMODEL="pressureIncrement", FAILAT=10),
    "damBreakLevelSet-vof": dict(DECK="damBreakLevelSet.py", FAILMODEL="vof", FAILAT=5),
    # a failure in the first step: its dt comes from initialize_dt_system
    "damBreakLevelSet-vof-first-step": dict(DECK="damBreakLevelSet.py", FAILMODEL="vof", FAILAT=1),
    "fillingTank-clsvof-first-step": dict(DECK="fillingTank.py", ATOL=1e-9, FAILMODEL="clsvof", FAILAT=1),
    "rising_bubble_rans3p-mcorr3p": dict(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py",
                                         OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1", ATOL=1e-10,
                                         MAXITS=200, FAILMODEL="ls_consrv_p0", FAILAT=4),
    "rising_bubble_rans3p-pressure": dict(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py",
                                          OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1", ATOL=1e-10,
                                          MAXITS=200, FAILMODEL="pressure0", FAILAT=4),
    # FAILAT=3 fails a first stage of the TwoStageNewton (NCLS3P, RDLS elliptic): main ran the second stage, which
    # reset the failure, and took the step
    "rising_bubble_rans3p-ncls3p-first-stage": dict(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py",
                                                    OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1", ATOL=1e-10,
                                                    MAXITS=200, FAILMODEL="ls_p", FAILAT=3),
    "rising_bubble_rans3p-rdls-first-stage": dict(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py",
                                                  OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1", ATOL=1e-10,
                                                  MAXITS=200, FAILMODEL="redist_p", FAILAT=3),
    "rising_bubble_rans3p-vof3p-first-stage": dict(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py",
                                                   OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1", ATOL=1e-10,
                                                   MAXITS=200, FAILMODEL="vof_p", FAILAT=3),
    # k-epsilon: Kappa's and Dissipation's postStep move u_old_dof; a Dissipation failure left Kappa's at the failed
    # attempt (main: 5.8e-7 in kappa, 1.4e-7 in dissipation)
    "damBreakLevelSet-turbulence-dissipation": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 turbulence=1", FT=0.1,
                                                    ATOL=1e-10, MAXITS=1000, FAILMODEL="dissipation", FAILAT=5),
    "damBreakLevelSet-turbulence-kappa": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 turbulence=1", FT=0.1,
                                              ATOL=1e-10, MAXITS=1000, FAILMODEL="kappa", FAILAT=5),
    "damBreakLevelSet-rans2p-clsvof": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=1", FT=0.1, ATOL=1e-10,
                                           MAXITS=1000, FAILMODEL="clsvof", FAILAT=6),
    # RANS2P_IB with a rigid and a flexible beam (the beam bends in postStep, after an accepted step only): measured
    # 0.0, the failed attempt leaving no row in the deflection history
    "beam_channel-rans2p_ib": dict(DIR="rans2p_ib", SO="beam_channel_p.py beam_channel_n.py", OPTS="beamRigid=True",
                                   PETSC_OPTIONS=_LU, FAILMODEL="beam_channel", FAILAT=3),
    "beam_channel-rans2p_ib-flexible": dict(DIR="rans2p_ib", SO="beam_channel_p.py beam_channel_n.py",
                                            OPTS="beamRigid=False", PETSC_OPTIONS=_LU, FAILMODEL="beam_channel",
                                            FAILAT=3),
    # the deck whose restart tripped the VOS3P stage-counter assert (test_hotstart_repartition): the sediment model's
    # SSP integrator (VOS3P.RKEV) steps first, and a later model that fails sends it round again with the counter at
    # the end of its stage (assert lstage <= timeOrder); a failure of the sediment model itself retries it as well
    "bed_sediment-twp-after-vos3p": dict(DIR="RANS3PSed/bed_sediment", SO="tank_so.py", STEPEXACT=1,
                                         OPTS="duration=0.06 dtout=0.01 refinement=10", FAILMODEL="twp", FAILSTEP=3),
    "bed_sediment-vos3p": dict(DIR="RANS3PSed/bed_sediment", SO="tank_so.py", STEPEXACT=1,
                               OPTS="duration=0.06 dtout=0.01 refinement=10", FAILMODEL="vos", FAILSTEP=3),
    "circular_damBreak-sw2dcv": dict(DIR="SWFlow", SO="--SWEs circular_damBreak.py",
                                     OPTS="sw_model=0 final_time=0.1 dt_output=0.1", FAILMODEL="sw", FAILAT=6),
    # a failure in the first step: preStep runs again with firstStep True (it asserted that boundaryIndex was unset)
    "circular_damBreak-sw2dcv-first-step": dict(DIR="SWFlow", SO="--SWEs circular_damBreak.py",
                                                OPTS="sw_model=0 final_time=0.1 dt_output=0.1", FAILMODEL="sw",
                                                FAILSTEP=1),
    "circular_damBreak-gn_sw2dcv-first-step": dict(DIR="SWFlow", SO="--SWEs circular_damBreak.py",
                                                   OPTS="sw_model=1 final_time=0.1 dt_output=0.1", FAILMODEL="GN",
                                                   FAILSTEP=1),
    "circular_damBreak-gn_sw2dcv": dict(DIR="SWFlow", SO="--SWEs circular_damBreak.py",
                                        OPTS="sw_model=1 final_time=0.1 dt_output=0.1", FAILMODEL="GN", FAILSTEP=4),
}


def _replay_options(options):
    """The case's options without the forced failure."""
    return {k: v for k, v in options.items() if k not in ("FAILMODEL", "FAILAT", "FAILSTEP", "NORESTORE")}


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_retried_step_is_the_step_taken_without_failing(tmp_path, case):
    options = CASES[case]
    forced, accepted = _run(tmp_path / "forced", **options)
    replay, replayed = _run(tmp_path / "replay", REPLAY=accepted, **_replay_options(options))
    assert int(open(os.path.join(str(tmp_path / "forced"), "retries.txt")).read()) >= 1, "the failure was not retried"
    # the replay takes the forced run's steps, the first included
    numpy.testing.assert_array_equal(numpy.loadtxt(replayed), numpy.loadtxt(accepted))
    assert _worst(forced, replay) < 1e-10
    # the failed attempt leaves no row in the beam deflection history (RANS2P_IB, a flexible beam)
    deflection = os.path.join(str(tmp_path / "forced"), "deflectionHistory.txt")
    if os.path.exists(deflection):
        numpy.testing.assert_array_equal(numpy.loadtxt(deflection),
                                         numpy.loadtxt(os.path.join(str(tmp_path / "replay"), "deflectionHistory.txt")))
        numpy.testing.assert_array_equal(numpy.loadtxt(deflection)[:, 0], numpy.loadtxt(accepted))
    # the failed attempt leaves no row in the histories RANS2P/RANS3PF write
    history = os.path.join(str(tmp_path / "forced"), "timeHistory.txt")
    if os.path.exists(history):
        times = numpy.loadtxt(history)
        numpy.testing.assert_array_equal(times, numpy.loadtxt(accepted))
        forces = numpy.loadtxt(os.path.join(str(tmp_path / "forced"), "forceHistory_p.txt"))
        assert forces.shape[0] % len(times) == 0
    # a boundary integral gauge writes one sample per accepted step, the replay's values (measured 2.4e-13)
    gauge = os.path.join(str(tmp_path / "forced"), "boundary_integrals.csv")
    if os.path.exists(gauge):
        rows = [line.split(",") for line in open(gauge).read().splitlines()[1:]]
        replayed = [line.split(",") for line in open(os.path.join(str(tmp_path / "replay"),
                                                                  "boundary_integrals.csv")).read().splitlines()[1:]]
        assert [r[:5] for r in rows] == [r[:5] for r in replayed]
        assert len(set(float(r[0]) for r in rows)) == len(numpy.atleast_1d(numpy.loadtxt(accepted)))
        values, values_replayed = (numpy.array([float(r[5]) for r in x]) for x in (rows, replayed))
        assert numpy.abs(values - values_replayed).max() <= 1e-10 * max(numpy.abs(values).max(), 1.0)


@pytest.mark.parametrize("case", ["fillingTank-clsvof", "damBreakLevelSet-vof"])
def test_without_the_restore_the_retry_differs(tmp_path, case):
    options = CASES[case]
    forced, accepted = _run(tmp_path / "forced", NORESTORE=1, **options)
    replay, _ = _run(tmp_path / "replay", REPLAY=accepted, **_replay_options(options))
    assert _worst(forced, replay) > 1e-5


def _fsi_options():
    """test/FSI floatingCylinder (moving mesh, Chrono body, added mass; stored mesh, fixed dt 0.01, to 0.11): the
    FSI tests' PETSc options."""
    with open(os.path.join(HERE, "FSI", "petsc.options.superlu_dist")) as f:
        petsc = f.read().replace("\n", " ")
    return dict(DIR="FSI", DECK="floatingCylinder.py", OPTS="", FT=0.1, PETSC_OPTIONS=petsc)


def _fsi_replay(tmp_path, failing_model, step, **forced_extra):
    options = dict(_fsi_options(), FAILMODEL=failing_model, FAILSTEP=step, **forced_extra)
    forced, accepted = _run(tmp_path / "forced", **options)
    assert int(open(os.path.join(str(tmp_path / "forced"), "retries.txt")).read()) >= 1, "the failure was not retried"
    replay, _ = _run(tmp_path / "replay", REPLAYDT=os.path.join(str(tmp_path / "forced"), "steps.txt"),
                     **_replay_options(options))
    return forced, replay


@pytest.mark.parametrize("model,step", [("rans2p", 5), ("mcorr", 5), ("rans2p", 1)])
def test_a_retried_moving_mesh_fsi_step_is_the_step_taken_without_failing(tmp_path, model, step):
    """A moving mesh keeps state outside the models' dofs: MoveMesh.postStep adds the displacement to the mesh nodes
    (MoveMesh.state()) and the flow models' postStep copies dV to dV_last (restored with the dofs). The Chrono system
    is not advanced during a retry (ProtChSystem.calculate runs after the accepted step). Measured, a failure in the
    5th step of rans2p / mcorr / the 1st step of rans2p, against the same dts replayed bit for bit, worst over all
    models' dofs: before 1.5e-1 / 1.9 (6.8e-1 with the nodes restored) / ...; after 0.0. Two runs of ~10 s each."""
    forced, replay = _fsi_replay(tmp_path, model, step)
    assert _worst(forced, replay) == 0.0


def test_without_the_restore_the_moving_mesh_retry_differs(tmp_path):
    forced, replay = _fsi_replay(tmp_path, "rans2p", 5, NORESTORE=1)
    # the mesh moved twice: the dofs' own coordinates differ as well
    assert numpy.abs(forced[:, :4] - replay[:, :4]).max() > 1e-5


# maxFailures binds per system step (C17/C14): SO_base.stepFailures was reset by every model step taken in the retried
# sequence, so a failing model that is not the first one never reached it
_CONTROLLERS = ("SO_base", "Sequential_MinFLCBDFModelStep", "Sequential_MinAdaptiveModelStep",
                "ISO_fixed_MinAdaptiveModelStep", "Sequential_MinAdaptiveModelStep_SS")


@pytest.mark.parametrize("name", _CONTROLLERS)
def test_step_failures_count_per_system_step(name):
    from unittest import mock
    from proteus import SplitOperator
    cls = getattr(SplitOperator, name)
    so = cls.__new__(cls)
    so.stepFailures, so.maxFailures, so.retry, so.its = 0, 4, True, 0
    so.t_system_last, so.exitModelStep = 0.0, {}
    so.choose_dt_system = lambda: None
    so.modelList = []
    first, second = mock.MagicMock(), mock.MagicMock()
    so.controllerList, so.failureType = [second], 'solver'
    for m in (first, second):
        m.stepController.t_model, m.stepController.t_model_last = 0.0, 0.0
        so.exitModelStep[m] = False
    retries = 0
    # the first model takes its step, the second fails, the sequence is retried
    while retries < 100:
        so.modelStepTaken(first, 1.0)
        so.sequenceStepTaken(first)
        if not so.retrySequence_modelStepFailure():
            break
        retries += 1
    assert retries == so.maxFailures - 1
    # an accepted sequence gives the next system step its own budget
    so.sequenceTaken()
    assert so.stepFailures == 0


def test_a_model_that_never_recovers_stops_the_run_after_maxFailures_retries(tmp_path):
    """VOF, the second of damBreakLevelSet's models, fails every solve from its 5th on: the run stops with exit 1 after
    maxSolverFailures - 1 = 9 retries."""
    os.makedirs(str(tmp_path), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", DECK="damBreakLevelSet.py", FAILMODEL="vof", FAILAT="5", FAILFROM="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    out = subprocess.run([sys.executable, HELPER], capture_output=True, text=True, timeout=1800, env=env, cwd=str(tmp_path))
    assert out.returncode == 1, out.stdout[-2000:] + out.stderr[-2000:]
    assert int(open(os.path.join(str(tmp_path), "retries.txt")).read()) == 9
