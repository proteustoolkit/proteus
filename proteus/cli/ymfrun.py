"""Solve a YMF problem with Proteus, reproducibly: make for archives.

Run as ``pro run SPEC.ymf`` or as the script ``scripts/ymf_run``:

    ymf_run examples/poisson.ymf                     # every discretization
    ymf_run spec.ymf --discretization taylor_hood --cells 4 8 16
    ymf_run out/poisson.archive.ymf                  # fill in what is missing
    ymf_run out/poisson.archive.ymf --check          # rerun all, and compare

The input is a problem specification (monolithic, or composed with
``extends``, possibly of an archive) or an archive. Its archive -- one per
input, ``<outdir>/<stem>.archive.ymf`` -- is the input as realized,
followed by ``outputs``: one per discretization and mesh, keyed by a hash
of the part of the input that produced it (see ymf.closure). Each holds
the transformations that produced it (strong form -> ADR form -> Proteus's
discrete problem -> the weak form it solves -> solve), the L2 errors against
the exact solution, and
the approximation itself, its arrays in ``<stem>_<digest>.h5`` beside the
archive or, with ``--inline``, in the archive.

With ``--emit-pn`` it also writes each output's problem as the classic
Proteus files ``<stem>_<digest>_p.py``, ``_n.py`` and ``_so.py``: what
proteus.ADRProblem builds in memory, as readable Python that ``parun``
and ``pro run`` run, bitwise the same. That is how a spec reaches a
compute platform without ymf[symbolic]: emit there where sympy is,
run the files here.

Like make, it computes only the outputs the archive lacks. ``--cells`` and
``--levels`` override the discretizations' ``mesh``, and the archive
records the override. ``--check`` reruns the outputs already there too, and
compares each to its record: the ADR form, the weak form, the errors and every
array, bitwise.

The weak form is part of the closure (``discrete_to_weak``): every output
records the weak form Proteus solved -- Galerkin, weak Dirichlet, or
SUPG/PSPG with its tau, constants and terms -- derived by :mod:`proteus.cli.weak`,
the same entry ``pro weak`` writes for the spec, whether or not the input had
one. A weak form the input has is compared with it before anything runs, and a
disagreement stops the run. An archive without the record (one an earlier
version wrote) gets it added on the next run, with no solve; the archive does
not claim ``ymf_state: closed`` until every output has one. A match is noted under ``reproduced``. A difference is refused,
with the differences listed, unless ``--keep-different`` keeps the rerun
as a second output, ``<key>~2``.

Under ``mpiexec`` every rank solves its part of each output; rank 0 makes
the meshes of regions (:mod:`proteus.cli.ymfmesh`), reads what Proteus
wrote, writes the archive and reports, and the other ranks print nothing.
The archive records the number of ranks, and a rerun on another number is
not expected to be bitwise the same: its partition sums in another order.
Refused on more than one rank, before anything is solved: Proteus's serial
LU (``linear_solver: superlu``; ``direct`` picks MUMPS there, as does the default), and periodic
conditions other than in CG1 without advection (see
``ADRProblem.parallel_periodic``).

This is the front end, so it imports sympy through ymf.symbolic. Proteus
itself (proteus.ADRProblem) never does: it is handed plain data.
"""
import os

# Bitwise reproducibility needs a fixed order of floating-point operations.
# Threaded BLAS (inside MUMPS, say) sums in a different order on each run,
# so the threads are pinned to one before anything numeric is loaded --
# unless the caller set them, in which case the record says so.
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "MKL_NUM_THREADS")
for _variable in THREADS:
    os.environ.setdefault(_variable, "1")

import argparse
import datetime
import math
import platform
import subprocess
import sys


def element_spaces(problem, finite_element):
    """Map the spec's finite_element block onto scalar components.

    ``fields`` applies to every unknown; in a velocity-pressure system,
    ``velocity`` applies to the vector unknown and ``pressure`` to the
    scalar one.
    """
    unknowns = problem["unknowns"]
    spaces = {}
    if "fields" in finite_element:
        fe = finite_element["fields"]
        for comps in unknowns.values():
            for c in comps:
                spaces[c] = [fe["family"], int(fe["order"])]
    for key, vector in (("velocity", True), ("pressure", False)):
        if key in finite_element:
            fe = finite_element[key]
            for name, comps in unknowns.items():
                if (len(comps) > 1) == vector:
                    for c in comps:
                        spaces[c] = [fe["family"], int(fe["order"])]
    missing = [c for comps in unknowns.values() for c in comps if c not in spaces]
    if missing:
        raise SystemExit("finite_element gives no space for %s" % ", ".join(missing))
    return spaces


def time_stepping(discretization, problem):
    """None for a steady solve, else {"dt", "outputs"} (of a realized entry)."""
    block = discretization.get("discretization") or {}
    if "time_integration" not in block:
        return None
    if block["time_integration"] != "backward_euler":
        raise SystemExit("time integration %r is not wired up yet (backward_euler is)"
                         % block["time_integration"])
    if not problem.get("time"):
        raise SystemExit("%s steps in time, but the problem's domain gives no time "
                         "interval (', t ∈ (t0, t1]')" % discretization["name"])
    return {"dt": float(block["dt"]), "outputs": int(block.get("outputs", 1))}


def stabilization_of(doc, discretization):
    weak = {w["label"]: w for w in doc["model"].get("weak_forms", [])}.get(
        str(discretization.get("from_weak_form")), {})
    return (weak.get("stabilization_method") or "none").strip().lower()


def stabilization_words(doc, discretization):
    """The ``metric`` (``reference`` | ``equilateral``) and ``tau`` (``metric`` | ``element_size``) a spec states for the
    stabilization of one discretization, as the keyword arguments of ``ADRProblem.run``/``emit_pn``/``weak.derive``:
    ``{}`` when it states neither, so an unstated word changes nothing (the solver's own default, bitwise). They are read
    from the ``stabilization`` block of the weak form the entry solves, else of the entry itself; a word stated in both
    with two values, or one that is not a word of Proteus (``SubgridError.METRICS``, ``ADRProblem.TAUS``), is a ValueError
    that names it."""
    from ymf import closure
    from proteus.ADRProblem import TAUS
    from proteus.SubgridError import METRICS
    name = discretization.get("name", "?")
    weak = closure.used_weak_form(doc, discretization) or {}
    allowed = {"metric": METRICS, "tau": TAUS}
    words = {}
    for where, block in (("weak form %s" % weak.get("label", "?"), weak.get("stabilization")),
                         ("%s" % name, discretization.get("stabilization"))):
        if not isinstance(block, dict):
            continue                      # a bare method word, or none: no words to read
        for key, choices in allowed.items():
            if key not in block:
                continue
            word = str(block[key])
            if word not in choices:
                raise ValueError("%s: stabilization.%s %r is not one of %s" % (where, key, word, ", ".join(choices)))
            if words.get(key, word) != word:
                raise ValueError("%s states stabilization.%s %s, and the weak form %s: %s"
                                 % (name, key, word, weak.get("label", "?"), words[key]))
            words[key] = word
    return words


def weak_record(doc, problem, entry, env=None):
    """``(record, disagreements)``: the weak form Proteus solves for one discretization, as ``discrete_to_weak``
    holds it (without ``by``), and what the input's own weak form for it states that differs (empty if it states
    none, or agrees)."""
    from ymf import closure
    from . import weak
    derived = weak.derive(doc, problem, stabilization_of(doc, entry), **stabilization_words(doc, entry))
    given = closure.used_weak_form(doc, entry)
    record = {"weak_form": derived}
    if given is not None:
        record["input_weak_form"] = str(given["label"])
    return record, weak.agreement(derived, given)


def weak_step(record, env):
    """The ``discrete_to_weak`` transformation of an output."""
    return dict({"by": "proteus.cli.weak %s" % env["proteus"]}, **record)


def software():
    """Versions of everything the result depends on."""
    import numpy
    import sympy
    import ymf
    import proteus
    def commit(module):
        here = os.path.dirname(os.path.abspath(module.__file__))
        try:
            return subprocess.run(["git", "-C", here, "describe", "--always", "--dirty"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None      # an installed package, not a checkout
    return {"ymf": ymf.__version__, "ymf_git": commit(ymf),
            "proteus": proteus.__version__, "proteus_git": commit(proteus),
            "sympy": sympy.__version__, "numpy": numpy.__version__,
            "python": platform.python_version(), "platform": platform.platform(),
            # .get: the pin above runs once, at import; a variable removed after that
            # (a test's monkeypatch undoing its own setenv, say) is recorded as unset
            "threads": {v: os.environ.get(v) for v in THREADS}, "ranks": _ranks()}


def _ranks():
    from proteus import Comm
    return Comm.comm.size() if Comm.comm is not None else 1


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def shown(path):
    """A path as printed: relative to the working directory when it is inside it, else absolute."""
    full = os.path.abspath(path)
    try:
        relative = os.path.relpath(full)
    except ValueError:            # another drive (Windows)
        return full
    return full if relative == os.pardir or relative.startswith(os.pardir + os.sep) else relative


# --- one output ----------------------------------------------------------------


def cells_along_x(cells):
    """The cells along the first axis, for a row of the convergence table, and a single count for the solver that
    takes one (``cells: {x: 80, y: 40}`` is a box of unequal sides, which only the deck machinery meshes per axis)."""
    from ymf.discretizations import cells_per_axis
    return cells_per_axis(cells)[0] if isinstance(cells, dict) else int(cells)


def one_count(cells, where):
    """One count for every axis, as ADRProblem's box takes; a map of unequal counts is refused by name."""
    from ymf.discretizations import cells_per_axis
    if not isinstance(cells, dict):
        return int(cells)
    counts = cells_per_axis(cells)
    if len(set(counts)) != 1:
        raise ValueError("%s: cells %s are unequal per axis; this solver meshes a box with one count for every "
                         "axis (a split discretization on SWFlow's structured mesh takes one per axis)"
                         % (where, ", ".join("%s %d" % (a, c) for a, c in zip("xyz", counts))))
    return counts[0]


def run_arguments(doc, problem, name, realization):
    """ADRProblem.run's arguments for one discretization on one realization."""
    from ymf import closure
    entry = closure.realize(next(d for d in doc["solution_paths"]["discretizations"]
                                 if d["name"] == name), realization)
    spaces = element_spaces(problem, entry.get("finite_element") or {})
    solver = entry.get("solver") or {}
    return {"spaces": {c: tuple(s) for c, s in spaces.items()},
            # a box by cells per side, any other region by h (element size)
            "cells": one_count(realization["cells"], name) if "cells" in realization else None,
            "h": float(realization["h"]) if "h" in realization else None,
            "time": time_stepping(entry, problem),
            "stabilization": stabilization_of(doc, entry),
            "levels": int(realization.get("levels", 1)),
            "tolerance": solver.get("nonlinear_atol", solver.get("tolerance")),
            "max_iterations": solver.get("max_iterations"),
            "linear_solver": solver.get("linear_solver"),
            "petsc_options": solver.get("petsc_options"),
            # the degree the spec states for the element and facet rules; absent, 2k + 2
            "quadrature": (entry.get("quadrature") or {}).get("degree"),
            # the metric and tau words the spec states (none stated: none passed, the solver's defaults)
            **stabilization_words(doc, entry)}


def emit(doc, problem, name, realization, outdir, files, key, archive, base=None):
    """Write the p, n and so files of one output; return their paths. A file domain's relative path is
    taken from ``base``, the spec's directory, as :func:`solve` takes it."""
    from proteus import ADRProblem
    return ADRProblem.emit_pn(
        with_paths_from(problem, base or os.getcwd()), name=files, directory=outdir,
        header="Output %s of %s." % (key, os.path.basename(archive)),
        **run_arguments(doc, problem, name, realization))


def with_paths_from(problem, base):
    """The problem with a file domain's relative path taken from ``base``,
    the spec's directory. Only the solve sees it: the archive keeps the path
    as the spec wrote it."""
    region = problem["domain"].get("region")
    if not region or region.get("kind") != "file" or os.path.isabs(region["path"]):
        return problem
    region = dict(region, path=os.path.join(base, region["path"]))
    return dict(problem, domain=dict(problem["domain"], region=region))


class WallLimitStop(Exception):
    """A run stopped at a step boundary for ``--wall-limit``, with a checkpoint in its ``<files>.h5``: the archive
    keeps the outputs that finished, and ``--hot-start`` continues this one (exit status
    :data:`proteus.WallLimit.CHECKPOINT_EXIT_STATUS`, as ``pro run MODEL.py`` exits)."""

    def __init__(self, files):
        super().__init__(files)
        self.files = files


def add_run_control_arguments(parser):
    """The options of ``pro run MODEL.py`` that control one run, with the same names and meanings (``proteus.cli.run``):
    :func:`run_options` makes them the :class:`proteus.runtime.RunOptions` of every output the run solves."""
    g = parser.add_argument_group(
        "run control", "the options of pro run MODEL.py, for each output this run solves; a discretization's run: "
                       "block states the same (hot_start, hot_start_mode, hot_start_time, state, wall_limit, "
                       "petsc_file), and what the command line gives wins")
    g.add_argument("-H", "--hot-start", action="store_true", default=None,
                   help="continue the outputs the archive lacks from the <files>.h5 an earlier run of them left "
                        "(a run stopped by --wall-limit); an output not in the archive and with no such file "
                        "is an error")
    g.add_argument("--hot-start-mode", choices=("continue", "restart"), default=None,
                   help="continue: resume the archived numerical state exactly (the settings of the archived run; "
                        "otherwise it stops and names what differs); restart: continue the solution only and "
                        "rebuild the history from it")
    g.add_argument("-t", "--hot-start-time", type=float, default=None, metavar="T",
                   help="time to restart from (default: the last archived)")
    g.add_argument("--state-every", type=int, default=0, metavar="N",
                   help="write the solver state a continue hot start needs with every N-th archived frame; 0 (the "
                        "default): at the final step and at a checkpoint only")
    g.add_argument("--state-mode", choices=("full", "dofs"), default="full",
                   help="full: the solver state holds every lagged array of the models; dofs: it leaves out the "
                        "coupled fields that a continue hot start rebuilds from the restored solution")
    g.add_argument("--wall-limit", default=None, metavar="HH:MM:SS",
                   help="stop at a step boundary with room for a checkpoint before this much wall time has passed "
                        "(or 'scheduler': the SLURM or PBS job's end): the output is left out of the archive, and "
                        "the run exits with status 75 so a job script can continue with --hot-start")
    g.add_argument("--archive-mode", choices=["without-a-net", "split", "kitchen-sink", "ymf-only"],
                   help="what Proteus's archive writes (see pro run --help)")
    g.add_argument("--archive-driver", choices=["mpio", "serial", "per-rank"],
                   help="how the .h5 is written (see pro run --help)")
    g.add_argument("--archive-document", choices=["global", "per-rank"],
                   help="with per-rank files, where the grids are described (see pro run --help)")
    g.add_argument("-P", "--petsc", metavar="'-OPTION VALUE ...'",
                   help="PETSc options; these override --petsc-file")
    g.add_argument("-O", "--petsc-file", metavar="FILE",
                   help="file of PETSc options ('#' starts a comment); a split discretization's own "
                        "petsc_options, if it states any, are applied after it")


def run_words(args, entry, base):
    """What controls the run of one discretization's outputs: the command line's options, and the entry's ``run`` block
    where the command line gives none (hot_start, hot_start_mode, hot_start_time, wall_limit, petsc_file, state). A
    relative path (``state``, ``petsc_file``) is taken from ``base``, the spec's directory. Two PETSc options files, one
    from the command line and a different one from the spec, are refused: one of them would have to win after PETSc
    has started with the other."""
    run = entry.get("run") or {}

    def path(word):
        return run[word] if os.path.isabs(run[word]) else os.path.join(base, run[word])

    words = {
        "hot_start": bool(args.hot_start) if args.hot_start is not None else bool(run.get("hot_start")),
        "hot_start_mode": args.hot_start_mode or run.get("hot_start_mode") or "continue",
        "hot_start_time": (args.hot_start_time if args.hot_start_time is not None
                           else float(run["hot_start_time"]) if run.get("hot_start_time") is not None
                           else float("inf")),
        "wall_limit": args.wall_limit or run.get("wall_limit"),
        "state": path("state") if run.get("state") else None,
        "petsc_file": args.petsc_file,
    }
    if run.get("petsc_file"):
        stated = path("petsc_file")
        if args.petsc_file and os.path.abspath(args.petsc_file) != os.path.abspath(stated):
            raise SystemExit("%s: run.petsc_file %s, and --petsc-file %s: state one" % (
                entry.get("name", "?"), run["petsc_file"], args.petsc_file))
        words["petsc_file"] = args.petsc_file or stated
        words["petsc_file_from_spec"] = not args.petsc_file
    if words["hot_start"] and getattr(args, "check", False):
        raise SystemExit("%s: --check reruns outputs the archive has; a hot start continues the ones it lacks"
                         % entry.get("name", "?"))
    return words


def run_options(args, outdir, words):
    """The :class:`proteus.runtime.RunOptions` of the outputs one discretization solves, from ``words``
    (:func:`run_words`) and the command line's state and archive options."""
    from proteus import runtime
    from .run import _WALL_START
    opts = runtime.RunOptions(
        dataDir=outdir, archiveMode=args.archive_mode, archiveDriver=args.archive_driver,
        archiveDocument=args.archive_document, hotStart=words["hot_start"], hotStartMode=words["hot_start_mode"],
        stateEvery=args.state_every, stateMode=args.state_mode, wallLimit=words["wall_limit"],
        hotStartTime=words["hot_start_time"])
    opts.wallStart = _WALL_START          # not an option: when pro started, which the wall limit counts from
    return opts


def hot_start_missing(words, outdir, files):
    """An error message if the run continues ``files`` and its archive is not there, else None."""
    if words["hot_start"] and not os.path.isfile(os.path.join(outdir, files + ".h5")):
        return ("--hot-start: no %s.h5 in %s to continue (it holds the checkpoint of an earlier run of this output "
                "that stopped for --wall-limit%s)" % (files, shown(outdir), "; or give run.state" if not words["state"]
                                                      else ""))
    return None


def place_state(words, outdir, files, comm, outputs_to_solve):
    """``run.state``: the archive a hot start continues, placed where the run reads it, ``<outdir>/<files>.h5`` (a copy,
    as the run appends to it; an archive already there is the run's own and is left). One archive is one output's: a
    discretization that solves several outputs cannot be told which this is."""
    if not words["hot_start"] or not words["state"]:
        return
    target = os.path.join(outdir, files + ".h5")
    if os.path.isfile(target):
        return
    if outputs_to_solve != 1:
        raise SystemExit("run.state names one archive, and this discretization solves %d outputs: restrict the run "
                         "to one (--cells, --discretization), or drop run.state and continue each from its own "
                         "<files>.h5" % outputs_to_solve)
    if not os.path.isfile(words["state"]):
        raise SystemExit("run.state: no such file: %s" % words["state"])
    if comm.isMaster():
        import shutil
        shutil.copyfile(words["state"], target)
    comm.barrier()


def apply_petsc_file(path):
    """A PETSc options file given after PETSc has started (``run.petsc_file``): its options go into PETSc's options
    database as ``--petsc-file`` would have put them, a name with no value as a flag."""
    from petsc4py import PETSc
    from proteus import runtime
    words = runtime.petsc_argv(None, path)[1:]
    database = PETSc.Options()
    i = 0
    while i < len(words):
        name, value = words[i], ""
        i += 1
        if i < len(words) and (not words[i].startswith("-") or words[i][1:2].isdigit()):
            value = words[i]
            i += 1
        database.setValue(name, value)


def adr_run_blockers(entry):
    """What an entry solved as one ADR system cannot apply of ``run``, ``step_control`` and ``solver``, by name (empty if
    nothing): the words only the dispatch's time stepping, archive or partition read."""
    name = entry["name"]
    run, step, solver = (entry.get(k) or {} for k in ("run", "step_control", "solver"))
    out = ["%s: %s; a single ADR system has no %s" % (name, word, what) for word, what in (
        ("step_control.dt_init" if step.get("dt_init") is not None else None, "first step (its step is discretization.dt)"),
        ("step_control.dt_fixed" if step.get("dt_fixed") is not None else None, "step controller (its step is discretization.dt)"),
        ("run.archive_all_steps" if run.get("archive_all_steps") is not None else None, "frame per system step"),
        ("run.partition_type" if run.get("partition_type") is not None else None, "partitioning choice (the "
                                                                                    "solver partitions by node)"),
        ("solver.nonlinear_rtol" if solver.get("nonlinear_rtol") is not None else None, "relative tolerance to set"))
        if word]
    if solver.get("tolerance") is not None and solver.get("nonlinear_atol") is not None and \
            float(solver["tolerance"]) != float(solver["nonlinear_atol"]):
        out.append("%s: solver.tolerance %s and solver.nonlinear_atol %s are both Newton's absolute residual tolerance; "
                   "state one" % (name, solver["tolerance"], solver["nonlinear_atol"]))
    return out


def solve(doc, problem, name, realization, outdir, files, inline, env, mesh=None,
          base=None, weak=None, opts=None, words=None):
    """Run one discretization on one realization; return its output record.

    ``mesh`` is the prefix of a region's mesh files, already made
    (:mod:`proteus.cli.ymfmesh`); None meshes as part of the solve.

    ``files`` names what Proteus writes (``<files>.h5``); the .ymf it writes
    beside it is dropped, since the archive holds the record. ``weak`` is the
    weak form it solves (:func:`weak_record`), recorded beside the discrete problem. ``opts`` are the run's
    :class:`proteus.runtime.RunOptions` (:func:`run_options`: hot start, state, wall limit, archive) and ``words`` what
    :func:`run_words` read; a run that stops for the wall limit raises :class:`WallLimitStop` and records nothing.
    """
    from proteus import ADRProblem, Profiling, runtime
    from ymf.archive import inline_domain, read_ymf
    from ymf import closure
    comm = runtime.start()     # one log for the whole run, in the working directory
    Profiling.logLevel = 1
    Profiling.verbose = False
    kwargs = run_arguments(doc, problem, name, realization)
    stabilization = kwargs["stabilization"]
    opts = opts or runtime.RunOptions(dataDir=outdir)
    if (words or {}).get("petsc_file_from_spec"):
        apply_petsc_file(words["petsc_file"])        # (the command line's file is in PETSc since it started)
    cwd = os.getcwd()
    os.chdir(outdir)
    try:
        ns, _, errors = ADRProblem.run(with_paths_from(problem, base or cwd), name=files,
                                       opts=opts, mesh=mesh, **kwargs)
    finally:
        os.chdir(cwd)
    if getattr(ns, "wallLimitStop", False):
        raise WallLimitStop(files)
    solved = problem
    if stabilization == "supg/pspg":          # run() solved it pressure first
        velocity, pressure = ADRProblem.velocity_pressure(problem)
        solved = ADRProblem.reorder(problem, [pressure] + velocity)
    discrete = dict(ADRProblem.describe(solved, ns.nList[0], ns.modelList[0].levelModelList[-1]),
                    stabilization=stabilization)

    # The record Proteus wrote beside its .h5, on rank 0 once every rank
    # has finished writing: rank 0 reads it, and every rank gets the output.
    comm.barrier()
    if not comm.isMaster():
        return _bcast(comm, None)
    domain, _ = read_ymf(os.path.join(outdir, files + ".ymf"))
    os.remove(os.path.join(outdir, files + ".ymf"))
    if inline:
        domain = inline_domain(domain, outdir)
        os.remove(os.path.join(outdir, files + ".h5"))
    return _bcast(comm, {
        "input": {"sha256": closure.input_digest(doc, name, realization)},
        "realization": realization,
        "transformations": {
            "strong_to_adr": {"by": "ymf.symbolic %s" % env["ymf"], "adr": problem},
            "adr_to_discrete": dict({"by": "proteus.ADRProblem %s" % env["proteus"]},
                                    **discrete),
            "discrete_to_weak": weak_step(weak, env),
            "solve": {"by": env, "created": now()},
        },
        "storage": "inline" if inline else files + ".h5",
        "verification": dict({"l2_errors": errors}, **(
            {"modulo_constants": list(problem["up_to_constant"])}
            if problem.get("up_to_constant") else {})),
        "approximation": domain,
    })


def differences(recorded, rerun, outdir):
    """What differs between two records of one output (empty if nothing)."""
    import numpy
    from ymf.archive import domain_arrays
    out = []
    for step, what in (("strong_to_adr", "the ADR form"), ("discrete_to_weak", "the weak form"),
                       ("dispatch", "the dispatch")):
        a = recorded["transformations"].get(step)
        b = rerun["transformations"].get(step)
        if step == "discrete_to_weak" and a is None:
            continue              # an archive from before the record: --check adds it, see add_weak_form
        a, b = [{k: v for k, v in (x or {}).items() if k != "by"} for x in (a, b)]
        if a != b:
            out.append("%s differs" % what)
    a = (recorded.get("verification") or {}).get("l2_errors") or {}
    b = (rerun.get("verification") or {}).get("l2_errors") or {}
    for n in sorted(set(a) | set(b)):
        if a.get(n) != b.get(n):
            out.append("L2(%s): recorded %r, rerun %r" % (n, a.get(n), b.get(n)))
    arrays = [domain_arrays(recorded["approximation"], outdir),
              domain_arrays(rerun["approximation"], outdir)]
    if set(arrays[0]) != set(arrays[1]):
        out.append("different fields: %s" % sorted(set(arrays[0]) ^ set(arrays[1])))
    for where in sorted(set(arrays[0]) & set(arrays[1])):
        x, y = arrays[0][where], arrays[1][where]
        if x.dtype != y.dtype or x.shape != y.shape:
            out.append("%s: %s%s, rerun %s%s" % (where, x.dtype, x.shape, y.dtype, y.shape))
        elif not numpy.array_equal(x, y):
            diff = numpy.abs(x.astype(float) - y.astype(float))
            out.append("%s: %d of %d values differ, by up to %.3e"
                       % (where, int((diff > 0).sum()), diff.size, float(diff.max())))
    ranks = [r["transformations"]["solve"]["by"].get("ranks", 1) for r in (recorded, rerun)]
    if out and ranks[0] != ranks[1]:
        # another partition sums in another order: equal to rounding, not bitwise
        out.append("recorded on %d rank%s, rerun on %d: a different partition is not "
                   "expected to reproduce bitwise" % (ranks[0], "" if ranks[0] == 1 else "s",
                                                      ranks[1]))
    return out


def add_weak_form(output, record, env):
    """Give an output of an ADR form, or of a dispatch, that predates the record its ``discrete_to_weak`` (derived
    from the input, or from the dispatch, so no solve is needed); True if it was added."""
    steps = output["transformations"]
    if ("adr_to_discrete" not in steps and "dispatch" not in steps) or "discrete_to_weak" in steps:
        return False
    steps["discrete_to_weak"] = weak_step(record, env)
    if "dispatch" in steps:
        steps["discrete_to_weak"]["by"] = "proteus.DispatchWeak %s" % env["proteus"]
    return True


def discard(output, outdir):
    """Remove the file of an output that is not being kept."""
    if output["storage"] != "inline":
        os.remove(os.path.join(outdir, output["storage"]))


# --- the archive -------------------------------------------------------------------


def fixes_mesh(doc):
    """Whether the spec's domain is a mesh, or a file of one, so that its
    discretizations give only levels (ymf.discretizations.mesh_from_domain)."""
    try:
        from ymf.discretizations import mesh_from_domain
    except ImportError:                   # a ymf before file domains
        return False
    return mesh_from_domain(doc["model"]["strong_form"].get("domain"))


def override(doc, names, field, values, flag):
    """Set ``mesh.<field>`` of the named discretizations, as a recorded override."""
    value = values if len(values) > 1 else values[0]
    for d in doc["solution_paths"]["discretizations"]:
        if d["name"] not in names:
            continue
        mesh = d.setdefault("mesh", {})
        if field == "levels" and not ("cells" in mesh or "h" in mesh) and not fixes_mesh(doc):
            del d["mesh"]
            continue                       # no mesh to refine; reported later
        if mesh.get(field) == value:
            continue
        doc.setdefault("composition", {}).setdefault("overrides", []).append({
            "path": "solution_paths.discretizations[%s].mesh.%s" % (d["name"], field),
            "was": mesh.get(field), "now": value, "set_by": flag})
        mesh[field] = value


def report(problem, rows):
    """The convergence table of one discretization."""
    names = list(problem["exact"])
    unstructured = any("h" in realization for _, realization, _, _ in rows)
    fixed = not any("h" in r or "cells" in r for _, r, _, _ in rows)   # a mesh file
    print(("      h  " if unstructured else " levels  " if fixed else "  cells  ") + "".join("  L2(%s)%s  rate  " % (
        n, "*" if n in (problem.get("up_to_constant") or []) else " ") for n in names)
          + "  output" + ("   (* modulo constants)" if problem.get("up_to_constant") else ""))
    previous = None
    for key, realization, output, status in rows:
        refinements = 2 ** (int(realization.get("levels", 1)) - 1)
        # the finest mesh's size, relative: 1/cells for a box, h otherwise
        if "h" in realization:
            size = float(realization["h"]) / refinements
            row = "  %5.3g  " % size
        elif "cells" not in realization:
            # the file's own mesh, refined: sizes relative to it
            size = 1.0 / refinements
            row = "  %5d  " % int(realization.get("levels", 1))
        else:
            finest = cells_along_x(realization["cells"]) * refinements
            size = 1.0 / finest
            row = "  %5d  " % finest
        errors = output["verification"]["l2_errors"]
        for n in names:
            rate = ""
            if (previous and previous[1].get(n, 0) > 0 and errors[n] > 0
                    and previous[0] != size):
                rate = "%5.2f" % (math.log(previous[1][n] / errors[n])
                                  / math.log(previous[0] / size))
            row += "  %.3e %5s  " % (errors[n], rate)
        print(row + "  " + key.split("/")[-1] + "  " + status, flush=True)
        previous = (size, errors)


def dispatches_to(found):
    """``flow RANS2P, vof VOF, ...``: what a dispatched discretization runs."""
    return ", ".join("%s %s" % (m.subproblem, m.module.rpartition(".")[2]) for m in found)


def split_blockers(doc, entry):
    """Why a discretization split into sub-problems cannot run (empty if it
    can): what ymf says it lacks, then what the dispatch (proteus.Dispatch)
    refuses, then a family nothing realizes yet (proteus.DispatchRun)."""
    from ymf.discretizations import missing
    from ymf.symbolic import SymbolicError
    from ymf.symbolic.split import split_problem
    from proteus.Dispatch import DispatchError, dispatch
    from proteus.DispatchRun import precheck
    name = entry["name"]
    head = "%s: split into sub-problems (%s)" % (
        name, ", ".join(s.get("name", "?") for s in entry["subproblems"]))
    try:
        found = dispatch(doc, name)
    except DispatchError as e:
        return ["%s, and the dispatch refuses it: %s" % (head, e)]
    try:
        precheck(doc, found, split_problem(doc, name))
        split_weak_record(found)
    except (DispatchError, SymbolicError) as e:
        # what the run would be refused on, said before anything runs
        return ["%s. It dispatches to %s, and cannot run: %s" % (head, dispatches_to(found), e)]
    lacking = missing(entry, doc["model"]["strong_form"].get("domain"))
    if lacking:
        return ["%s is missing %s: %s" % (name, m.what, m.hint) for m in lacking]
    mesh = entry.get("mesh") or {}
    if any(int(v) != 1 for v in _listed(mesh.get("levels", 1))):
        # the deck machinery meshes the region once: by cells per side (SWFlow's structured mesh) or with triangle
        # at element size h (DispatchRun decides which the family takes)
        return ["%s: a split discretization is meshed once (mesh: {h: ...} or {cells: ...}, no levels); "
                "this one gives %s" % (name, ", ".join("%s %s" % kv for kv in sorted(mesh.items())))]
    return []


def _listed(value):
    return value if isinstance(value, list) else [value]


def split_weak_record(found):
    """The weak form each sub-problem of a dispatched discretization solves (proteus.DispatchWeak), as
    ``discrete_to_weak`` holds it (without ``by``); a ValueError is a DispatchError: a blend of taus, or a module the
    weak-form table lacks, is refused before anything runs."""
    from proteus import DispatchWeak
    from proteus.Dispatch import DispatchError
    try:
        return {"weak_forms": DispatchWeak.weak_forms(found)}
    except ValueError as e:
        raise DispatchError(str(e)) from None


def solve_split(doc, name, realization, outdir, files, env, opts=None, words=None):
    """Run one split discretization on one realization from its dispatch,
    through the deck machinery (proteus.DispatchRun); return its output
    record: the dispatch and what the realization took from where, and the
    approximation Proteus wrote. ``opts`` and ``words``: see :func:`solve`; a PETSc options file (the command
    line's or the spec's) makes the realizer keep the options it has for a model's prefix."""
    from proteus import DispatchRun, Profiling, runtime
    from proteus.Dispatch import dispatch
    from ymf.archive import read_ymf
    from ymf import closure
    from ymf.symbolic.split import split_problem
    comm = runtime.start()
    Profiling.logLevel = 1
    Profiling.verbose = False
    found = dispatch(doc, name)
    split = split_problem(doc, name)
    weak = split_weak_record(found)
    opts = opts or runtime.RunOptions(dataDir=outdir)
    cwd = os.getcwd()
    os.chdir(outdir)
    try:
        with DispatchRun.petsc_options_restored():
            if (words or {}).get("petsc_file_from_spec"):
                apply_petsc_file(words["petsc_file"])
            realized = DispatchRun.realize(doc, found, split, realization, files, outdir,
                                           comm.size(), petsc_file=bool((words or {}).get("petsc_file")))
            ns = DispatchRun.run(realized, files, opts)
    finally:
        os.chdir(cwd)
    if getattr(ns, "wallLimitStop", False):
        raise WallLimitStop(files)
    comm.barrier()
    if not comm.isMaster():
        return _bcast(comm, None)
    domain, _ = read_ymf(os.path.join(outdir, files + ".ymf"))
    os.remove(os.path.join(outdir, files + ".ymf"))
    return _bcast(comm, {
        "input": {"sha256": closure.input_digest(doc, name, realization)},
        "realization": realization,
        "transformations": {
            "dispatch": dict({"by": "proteus.Dispatch %s" % env["proteus"]},
                             **_plain(found.as_dict())),
            "realize": dict({"by": "proteus.DispatchRun %s" % env["proteus"]},
                            **_plain(realized.record)),
            "discrete_to_weak": dict({"by": "proteus.DispatchWeak %s" % env["proteus"]}, **_plain(weak)),
            "solve": {"by": env, "created": now()},
        },
        "storage": files + ".h5",
        "approximation": domain,
    })


def _plain(value):
    """``value`` with string keys and lists for tuples, as the archive writes it."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def blockers(doc, problem, entry, stale_ok=False):
    """Why one discretization cannot close in this run: what ymf says it
    lacks (with ymf's hints), then what Proteus cannot run. Empty if it can.
    A weak form the input has that differs from the one Proteus solves is a
    reason too, unless ``stale_ok`` (``--stale-ok``: the caller knows the
    generated weak form is out of date, and the archive records the one solved).
    """
    from ymf.discretizations import missing
    from proteus.ADRProblem import (STABILIZATIONS, linear_solver_choice, parallel_periodic,
                                    weak_dirichlet)
    name = entry["name"]
    domain = doc["model"]["strong_form"].get("domain")
    try:
        try:
            lacking = missing(entry, domain)   # what a mesh needs depends on it
        except TypeError:                      # a ymf before file domains
            lacking = missing(entry)
    except ValueError as e:                    # an unknown method
        return [str(e)]
    if lacking:
        return ["%s is missing %s: %s" % (name, m.what, m.hint) for m in lacking]
    if entry.get("method", "mesh") != "mesh":
        return ["%s: Proteus solves method mesh only, and this branch's method is %s"
                % (name, entry["method"])]
    if entry.get("subproblems"):
        # solving the whole model as one system would run a different
        # discretization under this branch's name: the dispatch runs it
        return split_blockers(doc, entry)
    unapplied = adr_run_blockers(entry)
    if unapplied:
        return unapplied
    method = stabilization_of(doc, entry)
    if method not in STABILIZATIONS:
        # running it without would solve a different weak form under this
        # branch's name
        return ["%s: its weak form needs %s stabilization, which Proteus does not "
                "wire up yet (have %s)" % (name, method, ", ".join(STABILIZATIONS))]
    from proteus.Dispatch import advecting_velocity_blocker
    stated = advecting_velocity_blocker(entry)
    if stated:
        return stated
    spaces = element_spaces(problem, entry.get("finite_element") or {})
    solver = entry.get("solver") or {}
    try:
        linear_solver_choice(problem, spaces, solver.get("linear_solver"),
                             solver.get("petsc_options"))
        parallel_periodic(problem, spaces)
        weak_dirichlet(problem, spaces)
    except ValueError as e:
        # running it with another solver would not be what it asks for
        return ["%s: %s" % (name, e)]
    # the weak form Proteus will solve, and the input's own, where it has one: they must agree
    from ymf.symbolic import SymbolicError
    try:
        _, disagreements = weak_record(doc, problem, entry)
    except (ValueError, SymbolicError) as e:
        return ["%s: the weak form it solves cannot be derived: %s" % (name, e)]
    return [] if stale_ok else ["%s: %s" % (name, d) for d in disagreements]


def main(argv=None, prog="ymf_run", mesh_only=False):
    """Run the YMF runner; ``prog`` names it in help and in the archive's
    record of command-line overrides. ``mesh_only`` (``pro msh SPEC.ymf``)
    brings the meshes the run needs up to date, and solves nothing."""
    from . import parser_kwargs
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0],
                                     **parser_kwargs())
    parser.add_argument("input", help="a spec .ymf, or an archive")
    parser.add_argument("--discretization", action="append",
                        help="run only this one (by name; repeatable)")
    parser.add_argument("--cells", type=int, nargs="+",
                        help="override mesh.cells: cells per side of each coarsest mesh")
    parser.add_argument("--h", type=float, nargs="+",
                        help="override mesh.h: element size of each coarsest unstructured "
                             "mesh (a region that is not a box)")
    parser.add_argument("--levels", type=int, nargs="+",
                        help="override mesh.levels: refine uniformly levels-1 times and "
                             "solve on the finest (Proteus nLevels)")
    parser.add_argument("--inline", action="store_true",
                        help="write new outputs' arrays into the archive itself, no .h5")
    parser.add_argument("--outdir",
                        help="where the archive goes (default: beside an archive input, "
                             "else the current directory)")
    parser.add_argument("--check", action="store_true",
                        help="rerun the outputs already in the archive too, and compare")
    parser.add_argument("--keep-different", action="store_true",
                        help="with --check: keep a differing rerun as <key>~N")
    parser.add_argument("--emit-pn", action="store_true",
                        help="also write each output's problem as Proteus p, n and so files, "
                             "<stem>_<digest>_{p,n,so}.py, which parun runs")
    parser.add_argument("--prune", action="store_true",
                        help="drop outputs of an earlier version of the input from the "
                             "archive (their files are left in place)")
    parser.add_argument("--ignore", action="store_true",
                        help="run the discretizations that can close and leave out the "
                             "rest; without it, a run that cannot close stops before "
                             "computing anything")
    parser.add_argument("--stale-ok", action="store_true",
                        help="run even though a generated file in the spec's chain (a "
                             ".weak.ymf or .discrete.ymf) is stale: its input changed since "
                             "it was written")
    parser.add_argument("--no-mesh", action="store_true",
                        help="stop with an error, before solving anything, when the mesh "
                             "of a region (not a box) is missing or out of date, instead "
                             "of making it on rank 0; pro msh SPEC.ymf makes it")
    parser.add_argument("--force", action="store_true",
                        help="remake the meshes of regions even if they are up to date")
    add_run_control_arguments(parser)
    args = parser.parse_args(argv)
    if not os.path.isfile(args.input):
        parser.error("%s: no such file" % (args.input,))
    if args.hot_start and args.check:
        parser.error("--hot-start continues outputs the archive lacks; it does not combine with --check")
    # MPI starts only now: --help and argument errors are answered without it
    from proteus import runtime
    runtime.init(args.petsc, args.petsc_file)      # PETSc's options (-P, -O); started once, here
    comm = runtime.start()
    hcurl = None if mesh_only else _hcurl_spec(args.input)
    if hcurl is not None:
        from . import hcurlrun
        return hcurlrun.main(args, comm, hcurl)
    if comm.isMaster():
        return _run(args, prog, mesh_only, comm)
    return _quietly(lambda: _run(args, prog, mesh_only, comm))


def _hcurl_spec(path):
    """The loaded spec if it has an H(curl) (N1curl) discretization, which :mod:`proteus.cli.hcurlrun` solves;
    else None. Only "this input is not a spec ymf can load" (an archive, say: the general path reads it, or says why
    not) answers None for the load; an error in :mod:`proteus.HcurlProblem` or in reading a spec that does load
    propagates."""
    from ymf.schema import load_ymf
    try:
        doc = load_ymf(path)
    except Exception:
        return None
    from proteus import HcurlProblem
    return doc if HcurlProblem.has_hcurl(doc) else None


def _quietly(run):
    """``run()`` on a rank other than 0, which computes alongside rank 0 but
    prints nothing: rank 0 reports. A failure still says where it was."""
    import contextlib
    import traceback
    with open(os.devnull, "w") as devnull:
        try:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                return run()
        except SystemExit as exc:              # rank 0 says why
            raise SystemExit(exc.code if isinstance(exc.code, int) else 1)
        except BaseException:
            traceback.print_exc(file=sys.__stderr__)
            raise


def _bcast(comm, value):
    """Rank 0's ``value`` on every rank."""
    return value if comm.size() == 1 else comm.comm.tompi4py().bcast(value, root=0)


def _run(args, prog, mesh_only, comm):
    """The runner, on every rank (:func:`_run_outputs`); a run that stops for ``--wall-limit`` writes the archive of
    what finished and exits with status 75, as ``pro run MODEL.py`` does."""
    progress = {}
    try:
        return _run_outputs(args, prog, mesh_only, comm, progress)
    except WallLimitStop as stop:
        from proteus import WallLimit
        print("\n%s: stopped for the wall limit in %s; continue with --hot-start (exit status %d)"
              % (prog, stop.files, WallLimit.CHECKPOINT_EXIT_STATUS), flush=True)
        if progress:
            _finish(args, comm, stopped=True, **progress)
        return WallLimit.CHECKPOINT_EXIT_STATUS


def _run_outputs(args, prog, mesh_only, comm, progress):
    """The runner, on every rank. What reads or writes files, and every
    decision made from them, is rank 0's, and broadcast. ``progress`` is filled with what :func:`_finish` needs, as
    soon as the run has it, for a run that stops half-way."""
    root = comm.isMaster()

    from ymf import closure
    from ymf.cli import archive2xmf
    from ymf.archive import is_archive_text
    from ymf.symbolic import SymbolicError, adr_problem

    with open(args.input, encoding="utf-8") as f:
        input_is_archive = is_archive_text(f.read())
    if not input_is_archive and not args.stale_ok:
        # A file pro weak or pro dis wrote from an input that has changed
        # since describes the old input: running it would solve that.
        from .chain import stale
        found = stale(args.input)
        if found:
            print("%s: refusing to run: a generated file in its chain is stale"
                  % (prog,), file=sys.stderr)
            for info in found:
                g = info["generated"]
                print("  %s: %s" % (os.path.relpath(info["file"]),
                                    "; ".join(g.get("reasons") or [g.get("error", "")])),
                      file=sys.stderr)
                if g.get("regenerate"):
                    print("    regenerate it: %s" % (g["regenerate"],), file=sys.stderr)
            print("or run it as it is with --stale-ok", file=sys.stderr)
            return 2
    stem = closure.archive_stem(args.input)
    if args.outdir:
        outdir = os.path.abspath(args.outdir)
    elif input_is_archive:
        outdir = os.path.dirname(os.path.abspath(args.input))
    else:
        outdir = os.getcwd()
    os.makedirs(outdir, exist_ok=True)
    archive = os.path.join(outdir, stem + ".archive.ymf")

    # Outputs come from the input (an archive, or what it extends) and from
    # the archive of an earlier run of this input. A runner brings an
    # archive up to date, so it loads one whose declared ymf_state its
    # content no longer reaches (an edited input, stale outputs), and the
    # archive it writes records the state it does reach.
    doc, outputs, dropped = closure.load(args.input, check_state=False)
    doc = closure.plain(doc)
    for key, why in dropped.items():
        print("not inherited: %s (%s)" % (key, why))
    if os.path.abspath(args.input) != archive and os.path.exists(archive):
        _, existing, _ = closure.load(archive, check_state=False)
        for key, output in existing.items():
            outputs.setdefault(key, output)

    names = [d["name"] for d in doc["solution_paths"]["discretizations"]]
    selected = args.discretization or names
    unknown = sorted(set(selected) - set(names))
    if unknown:
        raise SystemExit("no discretization named %s (have %s)"
                         % (", ".join(unknown), ", ".join(names)))
    flags = "".join(" --discretization " + n for n in args.discretization or [])
    for field in ("cells", "h", "levels"):
        values = getattr(args, field)
        if values:
            override(doc, selected, field, values, "%s%s --%s %s"
                     % (prog, flags, field, " ".join(map(str, values))))

    outputs, stale = closure.partition(doc, outputs)
    if stale:
        print("%s holds outputs of an earlier version of the input:" % shown(archive))
        for key, why in stale.items():
            print("  %s: %s" % (key, why))
        if not args.prune:
            raise SystemExit("refusing to drop them: rerun with --prune, or use another --outdir")

    # A split discretization is not one ADR system, and a model that only a
    # split can solve (two-phase level-set flow) is not one either: it runs
    # from its dispatch (proteus.Dispatch, proteus.DispatchRun), checked
    # before the model is classified as one system, and before anything runs.
    split = [d for d in doc["solution_paths"]["discretizations"]
             if d["name"] in selected and d.get("subproblems")]
    others = [n for n in selected if n not in [d["name"] for d in split]]
    blocked = [(d["name"], split_blockers(doc, d)) for d in split]
    blocked = [(name, reasons) for name, reasons in blocked if reasons]
    if blocked and not args.ignore:
        print("\n%s: %s cannot run, so nothing was run:" % (
            prog, "this discretization" if len(blocked) == 1 else
            "%d discretizations" % len(blocked)), file=sys.stderr)
        for name, reasons in blocked:
            for reason in reasons:
                print("  " + reason, file=sys.stderr)
        print("Give what is missing, choose the branches with --discretization, or "
              "rerun with --ignore to run the ones that can.", file=sys.stderr)
        return 2
    for name, reasons in blocked:
        print("\n%s -- left out (--ignore): %s" % (name, "; ".join(reasons)))
    split = [d for d in split if d["name"] not in dict(blocked)]

    print("%s: %s" % (shown(args.input), doc["model"]["name"]))
    env = software()
    planned = list(closure.planned_outputs(doc))
    new, refused = [], []
    progress.update(archive=archive, doc=doc, outputs=outputs, new=new, refused=refused, outdir=outdir)
    if split and mesh_only:
        print("\n%s: a split discretization meshes as part of its solve: %s"
              % (prog, ", ".join(d["name"] for d in split)))
        split = []
    for entry in split:
        _run_split(args, doc, entry, planned, outputs, new, refused, outdir, stem, env, comm)
    if mesh_only and not others:
        return 0                  # pro msh stops after meshing, whatever the kind: no archive, no state report
    if not others:
        return _finish(args, comm, **progress)

    try:
        problem = adr_problem(doc)
    except SymbolicError as e:
        # a word one ADR system does not run (``only``, ``trace``, a vector's normal or tangential part): said as
        # every other refusal is, before anything runs, not as a traceback
        print("\n%s: %s cannot close, so nothing was run:\n  %s: %s" % (
            prog, "this discretization" if len(others) == 1 else "these discretizations", ", ".join(others), e),
            file=sys.stderr)
        print("Choose the branches with --discretization that can run.", file=sys.stderr)
        return 2
    print("unknowns: %s" % ", ".join("%s (%s)" % (n, ", ".join(c))
                                    for n, c in problem["unknowns"].items()))
    selected = others

    # Every selected branch is checked before anything is computed: what
    # ymf says it lacks (ymf.discretizations), and what Proteus can run.
    runnable, blocked = [], []
    for name in selected:
        entry = next(d for d in doc["solution_paths"]["discretizations"] if d["name"] == name)
        reasons = blockers(doc, problem, entry, stale_ok=args.stale_ok)
        if reasons:
            blocked.append((name, reasons))
        else:
            runnable.append((name, entry, [(k, r) for k, n, r in planned if n == name]))
    if blocked and not args.ignore:
        print("\n%s: %s cannot close, so nothing was run:" % (
            prog, "this discretization" if len(blocked) == 1 else
            "%d discretizations" % len(blocked)), file=sys.stderr)
        for name, reasons in blocked:
            for reason in reasons:
                print("  " + reason, file=sys.stderr)
        print("Give what is missing, choose the branches with --discretization, or "
              "rerun with --ignore to run the ones that can close.", file=sys.stderr)
        return 2
    for name, reasons in blocked:
        print("\n%s -- left out (--ignore): %s" % (name, "; ".join(reasons)))

    # What will be solved, and the meshes it is solved on: those of regions
    # are brought up to date first, on rank 0, before anything is computed
    # (see proteus.cli.ymfmesh). A box is meshed in memory by each solve.
    from . import command, ymfmesh
    todo = [(name, key, realization) for name, _, mine in runnable
            for key, realization in mine if args.check or key not in outputs]
    meshes = ymfmesh.needed(doc, problem, todo, outdir, stem)
    mesh_of = {}
    if meshes:
        from proteus import runtime
        comm = runtime.start()
        if mesh_only and comm.size() > 1:
            if comm.isMaster():
                print("%s: meshing is serial; run it on one process, not under mpiexec"
                      % (prog,), file=sys.stderr)
            return 2
        # the same outputs, so the same meshes: what selects them carries over
        remedy = "%s %s%s%s%s%s" % (
            command("msh"), args.input, flags,
            " --h " + " ".join(map(str, args.h)) if args.h else "",
            " --outdir " + args.outdir if args.outdir else "",
            " --check" if args.check else "")
        print()
        error = ymfmesh.bring_up_to_date(meshes, comm, no_mesh=args.no_mesh and not mesh_only,
                                         force=args.force, remedy=remedy)
        if error:
            sys.stdout.flush()
            print("\n%s: %s" % (prog, error), file=sys.stderr)
            return 2
        mesh_of = {key: prefix for prefix, m in meshes.items() for key in m["outputs"]}
    if mesh_only:
        if not meshes:
            print("\n%s: nothing to mesh: %s" % (prog, "every output to compute is on a box, "
                                                 "meshed in memory" if todo else
                                                 "every output is in the archive (--check "
                                                 "meshes for them too)"))
        return 0

    for name, entry, mine in runnable:
        method = stabilization_of(doc, entry)
        weak, differing = weak_record(doc, problem, entry)
        for d in differing if args.stale_ok else ():
            print("note (--stale-ok): %s: %s" % (name, d))
        spaces = element_spaces(problem, entry.get("finite_element") or {})
        print("\n%s -- %s%s" % (name, ", ".join("%s %s%d" % (c, f, o)
                                                for c, (f, o) in spaces.items()),
                                "" if method == "none" else ", " + method))
        rows = []
        words = run_words(args, entry, os.path.dirname(os.path.abspath(args.input)))
        opts = run_options(args, outdir, words)
        for key, realization in mine:
            if key in outputs and not args.check:
                status = "in the archive"
                if add_weak_form(outputs[key], weak, env):
                    status += ", weak form added"
                rows.append((key, realization, outputs[key], status))
                continue
            n = 1
            while ("%s~%d" % (key, n) if n > 1 else key) in outputs:
                n += 1
            slot = "%s~%d" % (key, n) if n > 1 else key
            files = closure.file_stem(stem, slot)
            place_state(words, outdir, files, comm, len([1 for k, _ in mine if args.check or k not in outputs]))
            error = hot_start_missing(words, outdir, files)
            if error:
                raise SystemExit(error)
            output = solve(doc, problem, name, realization, outdir, files, args.inline, env,
                           mesh=mesh_of.get(key),
                           base=os.path.dirname(os.path.abspath(args.input)), weak=weak, opts=opts, words=words)
            if key not in outputs:
                outputs[key] = output
                new.append(key)
                rows.append((key, realization, output, "new"))
                continue
            found = _bcast(comm, differences(outputs[key], output, outdir) if root else None)
            if not found:
                if root:
                    discard(output, outdir)
                outputs[key].setdefault("reproduced", []).append(
                    {"created": output["transformations"]["solve"]["created"], "by": env})
                add_weak_form(outputs[key], weak, env)
                rows.append((key, realization, outputs[key], "reproduced, bitwise"))
            elif args.keep_different:
                outputs[slot] = output
                new.append(slot)
                rows.append((slot, realization, output, "DIFFERENT, kept"))
            else:
                if root:
                    discard(output, outdir)
                refused.append((key, found))
                rows.append((key, realization, outputs[key], "DIFFERENT, refused"))
        report(problem, rows)
        if args.emit_pn and root:
            for key, realization, _, status in rows:
                if "refused" in status:
                    continue
                paths = emit(doc, problem, name, realization, outdir,
                             closure.file_stem(stem, key), key, archive,
                             base=os.path.dirname(os.path.abspath(args.input)))
                print("  %s: %s" % (key.split("/")[-1], ", ".join(map(os.path.basename, paths))))

    return _finish(args, comm, **progress)


def _run_split(args, doc, entry, planned, outputs, new, refused, outdir, stem, env, comm):
    """Run the outputs of one split discretization the archive lacks (with
    --check, all of them, compared bitwise with their records), and report."""
    from ymf import closure
    from proteus.Dispatch import dispatch
    name = entry["name"]
    found = dispatch(doc, name)
    print("\n%s -- split, dispatched to %s" % (name, dispatches_to(found)))
    weak = split_weak_record(found)
    words = run_words(args, entry, os.path.dirname(os.path.abspath(args.input)))
    opts = run_options(args, outdir, words)
    mine = [(k, r) for k, n, r in planned if n == name]
    for key, realization in mine:
        mesh = ", ".join("%s %s" % (k, v) for k, v in realization.items())
        if key in outputs and not args.check:
            print("  %s  %s  in the archive%s" % (mesh, key.split("/")[-1],
                                                 ", weak form added" if add_weak_form(outputs[key], weak, env)
                                                 else ""))
            continue
        n = 1
        while ("%s~%d" % (key, n) if n > 1 else key) in outputs:
            n += 1
        slot = "%s~%d" % (key, n) if n > 1 else key
        files = closure.file_stem(stem, slot)
        place_state(words, outdir, files, comm, len([1 for k, _ in mine if args.check or k not in outputs]))
        error = hot_start_missing(words, outdir, files)
        if error:
            raise SystemExit(error)
        output = solve_split(doc, name, realization, outdir, files, env, opts=opts, words=words)
        if key not in outputs:
            outputs[key] = output
            new.append(key)
            status = "new"
        else:
            found = _bcast(comm, differences(outputs[key], output, outdir)
                           if comm.isMaster() else None)
            if not found:
                if comm.isMaster():
                    discard(output, outdir)
                outputs[key].setdefault("reproduced", []).append(
                    {"created": output["transformations"]["solve"]["created"], "by": env})
                add_weak_form(outputs[key], weak, env)
                status = "reproduced, bitwise"
            elif args.keep_different:
                outputs[slot] = output
                new.append(slot)
                status = "DIFFERENT, kept"
            else:
                if comm.isMaster():
                    discard(output, outdir)
                refused.append((key, found))
                status = "DIFFERENT, refused"
        print("  %s  %s  %s" % (mesh, (slot if status == "DIFFERENT, kept" else key).split("/")[-1],
                                status), flush=True)


def _finish(args, comm, archive, doc, outputs, new, refused, outdir, stopped=False):
    """Write the archive (rank 0) and report its state; the exit code. ``stopped``: the run stopped for the wall limit,
    which the caller reports and exits for."""
    from ymf import closure
    from ymf.cli import archive2xmf
    if comm.isMaster():
        # records the weak form of every ADR-form output, so the archive may claim closed (ymf >= 0.3.6)
        closure.write(archive, doc, outputs, weak_forms=True)
        if new:
            archive2xmf(archive, outdir, new)
    comm.barrier()
    from ymf.state import reached
    state, why = reached(dict(doc, outputs=outputs), weak_forms=True)
    print("\nwrote %s: %d outputs, %d new; ymf_state: %s" % (shown(archive), len(outputs),
                                                            len(new), state))
    if stopped:
        return 1
    if refused:
        print("\nNOT REPRODUCED (--keep-different keeps a differing rerun):")
        for key, found in refused:
            print("  %s\n    %s" % (key, "\n    ".join(found)))
        return 1
    if args.check:
        print("every rerun reproduced its record: same ADR form or dispatch, same weak "
              "form, same errors, every array bitwise identical")
    # 0 only when every run succeeded and the archive is closed. Which
    # non-zero code means what is still to be defined (PROTEUS_2.0_TASK_LIST).
    if state != "closed":
        print("not closed: " + why)
        return 1
    return 0

