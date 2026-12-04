Long runs: checkpoints and hot start
====================================

A run archives *frames*, one per output time, and a hot start (``parun -H``) continues the archive from its last
frame. What a frame holds decides what the continuation can be.

What a frame carries
--------------------

* **The solution** (every frame): the dofs, and the fields the deck asks to archive. A hot start from a frame
  restarts from this solution as an initial condition: the history the time integrators, shock capturing and
  subgrid error keep from step to step is rebuilt from it, so the run differs slightly from the uninterrupted one
  (``--hotStartMode restart`` is that, by request). On another number of ranks or another partition the frame is
  read by node coordinates (a frame is in the writing run's global node numbering, which another partition does not
  share); a mesh that moved during the archived run is read through the numbering, so on the same partition only.
* **The solver state** (some frames): that history itself, written in place, one copy for the whole archive,
  stamped with the frame it belongs to. A hot start from the frame it is stamped with
  (``--hotStartMode continue``, the default) is the uninterrupted run bit for bit, on the same number of ranks and
  the same partition. On **another number of ranks or another partition of the same mesh** it moves the state to the
  new partition: each array is recorded with the kind of entity it has one row per (element quadrature point,
  exterior face, dof, or one global value), the elements are named by their vertex coordinates, and a rank takes the
  rows of its own elements from the ranks that wrote them. The continued run is then the uninterrupted run to what
  the new partition's solves allow (RANS2P with VOF, NCLS, RDLS and MCorr, 2 to 3 ranks and back, 1 to 2: 5e-14; a
  restart is 1e-2 to 5e-1 away), and, for an integrator that picks its steps from error estimates (FLCBDF), to the
  step-size noise that a different partition adds to those estimates. Every array is moved bit for bit but one: FLCBDF's
  predictor derivative (``ynprime``) is rebuilt by the first step from the history it carries, as every step does, and
  where a BLAS ``axpy`` with FMA (OpenBLAS's Haswell and Zen kernels) meets another vector layout it differs in the last
  bit (1 ulp, measured). A state that cannot be moved (a model's state
  with an array that fits none of those, or a mesh whose elements are not the archived ones) is refused with the
  array named, and the run restarts as before. For this the state also holds each rank's elements' keys and the
  dofs once more, in element order: 9% (RANS2P) to 24% (MCorr) more state on damBreakLevelSet (2D, 2 ranks, before
  the next sentence), and each model's dofs once, because the solution frame of another partition cannot be read
  back by this one (the frame holds the writing run's node numbering) and the moved dofs are the ones the archived
  step ended with. A state written before this reads as before, on the same partition only.
  It is some 20 times the size of one frame's solution (Torino S0H30 at 1,536 ranks: 34 GB, 19
  GB of it RANS2P's quadrature-point lags), so it is not written every frame.

The solver state is written

* with the final frame of the run;
* with a checkpoint frame (below);
* with every N-th frame, the initial one included, with ``--state-every N`` (``pro run --state-every N``,
  ``RunOptions.stateEvery``). The default, 0, is the two cases above. As the state is stored in place, only the
  latest write is in the archive: after a crash, ``parun -H -t <the time of that frame>`` continues exactly from
  it, and the run loses at most N frames.

What the state holds: ``--state-mode`` (``pro run --state-mode``, ``RunOptions.stateMode``)
-----------------------------------------------------------------------------------------

``full``, the default, writes every lagged array of the models. ``dofs`` leaves out the coupled fields at the
quadrature points that a hot start rebuilds exactly from the restored solution (``q|grad(u)``, ``q|velocity``,
``ebq|velocity``, the numerical flux's copy of the exterior values, and for most kernels ``q|u``, ``ebqe|u`` and
``q|m``), and keeps what it cannot rebuild: the dofs and the solver's unknowns, the time integration's history
(``m_last``, ``dtLast``), the shock capturing and subgrid error lags, VOF's mass-corrected values and the step
controllers'. Which fields a kernel leaves out is ``NumericalSolution._CoupledFields._REBUILT_BY_MODULE``: a kernel
is listed only where the state oracle (``test/test_state_oracle.py``) measured a hot start without them bitwise equal
to the uninterrupted run, so a kernel that is not listed writes everything. A hot start reads an archive of either
mode, on the same or another number of ranks.

A hot start from a frame that carries no state says so on the log and in one ``RuntimeWarning``: ``frame 4 carries
the solution only: the archive holds the solver state of step 6 only``.

Stopping a run before its wall time: ``--wall-limit``
-----------------------------------------------------

A batch job is killed when its wall time runs out, in the middle of a step or of an archive write.
``parun --wall-limit HH:MM:SS`` (also ``D-HH:MM:SS``; ``pro run --wall-limit``) makes the run stop by itself
instead, at a system step boundary, with room left to write a checkpoint:

* the budget counts from the start of parun (``import proteus`` included). ``--wall-limit scheduler`` reads the end
  of the SLURM or PBS job instead (``SLURM_JOB_END_TIME``, else ``squeue -o %L``; PBS: ``qstat -f``'s start time
  ``stime`` plus ``Resource_List.walltime``, not the walltime less ``resources_used.walltime``, which PBS refreshes
  only every so often and which put the end 12-17 s late on Carpenter), and a duration given inside a batch job is cut at the job's end. Leave slack for the job's own
  start and exit: ``--wall-limit 23:45:00`` in a 24 h job.
* at the end of each system step rank 0 decides whether the next step and a checkpoint still fit:
  ``now + margin > limit``, with ``margin`` = the longest system step so far (archive writes not counted) + the
  time one checkpoint takes to write (for each model, its longest frame and solver-state write so far, measured by
  the run itself). One scalar broadcast hands the answer to every rank, so all stop at the same step. Nothing relies
  on scheduler signals. The limit adds no write: until a solver-state write has been timed (the initial frame's and
  every N-th frame's with ``--state-every N``; the default writes it at the end only) the state's time is, in a
  leg continued with ``-H``, twice the time the hot start took to read it, and in the first leg the median frame
  time times the state's bytes over the dofs' bytes (the median, so that one stalled write does not set it; it
  was the longest frame, 18-77x too long at 1,536 ranks). The writes are on
  the log at ``-l2`` and above (``Archive: frame 11 of model mcorr at t=0.05 written in ... s,
  solver state in ... s``).
* the stop writes **one frame at that time, with the solver state**, closes the archives and exits with status
  **75** (``WallLimit.CHECKPOINT_EXIT_STATUS``, sysexits' ``EX_TEMPFAIL``). The frame is off the ``dt_output`` grid
  when the stop is mid-interval; that is the frame the next leg reads. The end-of-simulation work (``runAtEOS``) is
  not run, as the run is not over.
* it also writes **``<name>.checkpoint``** (``name`` is the case's name; the file is in the working directory) with
  ``t``, ``frame``, ``ranks`` and ``exit_status=75`` lines. Rank 0 writes it once every rank has closed its
  archive, and no rank exits before it is there. A run under ``--wall-limit`` removes a leftover one when it starts,
  so a leg that finishes leaves none. **Test this file, not only ``$?``:** under Cray's aprun (PALS) the ranks exit
  75 at slightly different times, the launcher takes the first as a failure, SIGTERMs the rest and returns **143**,
  though the checkpoint is complete (Carpenter, 1,536 ranks). Under SLURM's ``srun`` the status is the highest
  rank's, so 75 comes through unless ``--kill-on-bad-exit`` is set.
* the next leg is ``parun -H`` of the same case on the **same number of ranks and partition** (pin it as for any
  continue hot start). It continues from the checkpoint exactly: the steps, dofs and force and moment histories
  are those of the run that was never stopped (tested at 1 and 2 ranks, mid-interval and at an output time:
  ``test/test_timed_checkpoint.py``).

====== =========================================================================================
status meaning
====== =========================================================================================
0      the run reached its final time
1      the run failed (a system step failed after its retries, or a time went non-finite)
2      a usage error, a malformed ``--wall-limit`` among them (stops before anything runs)
75     stopped for the wall limit with a checkpoint: continue it with ``parun -H`` (a launcher may return another
       status, 143 under aprun: look for ``<name>.checkpoint``)
====== =========================================================================================

Not supported: PUMI mesh adaptivity (it has its own checkpoint frequency; the limit is dropped with a warning) and
runs with no archive (there is nothing to continue from; a warning says so).

Chaining the legs in a job script
---------------------------------

A SLURM script that runs a leg and, on exit 75, submits the next one (``rc`` is made 0 so that
``--dependency=afterok`` is satisfied; use ``qsub -W depend=afterok:$PBS_JOBID`` under PBS):

.. code-block:: bash

    #SBATCH --time=24:00:00
    HOT=""; [ -f flume.h5 ] && HOT="-H"
    srun parun $HOT --wall-limit 23:45:00 flume_so.py; rc=$?
    if [ $rc -eq 75 ]; then sbatch --dependency=afterok:$SLURM_JOB_ID "$0"; rc=0; fi; exit $rc

Under PBS with aprun the exit status is not dependable, so chain on the marker (``flume`` is the case's name;
remove the marker before the run so that a leftover from an earlier job is not mistaken for this one, and say
``--wall-limit scheduler`` or a duration inside the job's walltime):

.. code-block:: bash

    #PBS -l walltime=24:00:00
    rm -f flume.checkpoint
    HOT=""; [ -f flume.h5 ] && HOT="-H"
    aprun -n $NRANKS parun $HOT --wall-limit 23:45:00 flume_so.py; rc=$?
    if [ -f flume.checkpoint ]; then qsub -W depend=afterany:$PBS_JOBID "$0"; rc=0; fi; exit $rc

``afterany`` because the launcher's status may not be 0 (``afterok`` would hold the next job forever). The script
can read ``t`` and ``frame`` from the marker for its log. Not tested against a live PALS here: the status 143 and
the missing marker-less chain are from the Torino test of 2026-11-13, and the marker is the fix for them.
