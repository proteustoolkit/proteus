"""``--state-mode dofs`` (C1 round 3): the solver state leaves out the coupled fields a hot start rebuilds.

The state of a model is dominated by the arrays at the quadrature points that other models read from it
(NumericalSolution._CoupledFields: ``q|grad(u)``, ``q|velocity``, ``ebq|velocity``, the numerical flux's copy of the
exterior values, and for most kernels ``q|u``, ``ebqe|u`` and ``q|m``). ``stateMode`` ``dofs`` writes only those a hot
start cannot rebuild (the table ``_CoupledFields._REBUILT_BY_MODULE``, per kernel, from what the state oracle measured on
damBreakLevelSet and bed_sediment). What this file shows, on those two decks:

* the state in the file is smaller (damBreakLevelSet 1 rank: the records, by model, in the table of the commit message);
* a hot start from it continues bit for bit what a hot start from the full state continues: on the same number of ranks,
  and on another (C14 round 3's M1: the state is moved to the new partition), because the rebuilt arrays are the ones
  the first step refreshes before it reads them (the oracle: test_state_oracle.py::test_a_dofs_state_...);
* the frames' references resolve (the integrity check of check_archive) and an archive written in either mode is read
  by a run in the other.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy
import pytest

h5py = pytest.importorskip("h5py")

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "step_retry_mpi.py")


def _mpiexec():
    for name in ("mpiexec", "mpirun"):
        path = shutil.which(name)
        if path:
            return path
    return None


MPIEXEC = _mpiexec()
needs_mpi = pytest.mark.skipif(MPIEXEC is None, reason="no mpiexec")

DAMBREAK = dict(DECK="damBreakLevelSet.py", OPTS="he=0.1", DTOUT=0.02)
BED = dict(DIR="RANS3PSed/bed_sediment", SO="tank_so.py", OPTS="duration=0.06 dtout=0.01 refinement=10", STEPEXACT=1)


def _go(cwd, ranks, deck, **extra):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", FI_PROVIDER="tcp", PYTHONHASHSEED="1",
               PETSC_OPTIONS="-mat_partitioning_type current",
               PYTHONPATH=os.pathsep.join([p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]))
    env.update({k: str(v) for k, v in deck.items()})
    env.update({k: str(v) for k, v in extra.items()})
    cmd = [sys.executable, HELPER]
    if ranks > 1:
        cmd = [MPIEXEC, "-n", str(ranks)] + cmd
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800, cwd=str(cwd))
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2500:]
    return done


def _dofs(cwd, ranks):
    rows = {}
    for rank in range(ranks):
        name = "u.csv" if ranks == 1 else "u%d.csv" % rank
        for row in numpy.loadtxt(os.path.join(str(cwd), name), delimiter=",", skiprows=1, ndmin=2):
            rows.setdefault(tuple(row[:4]), row[4])
    keys = sorted(rows)
    return keys, numpy.array([rows[k] for k in keys])


def _log(cwd):
    """What the run logged (proteus's own log files in ``cwd``: the hot start's M1 line is there, not on stdout)."""
    import glob
    return "".join(open(f, errors="replace").read() for f in sorted(glob.glob(os.path.join(str(cwd), "*.log"))))


def _h5(cwd, ranks=1):
    (name,) = [n for n in os.listdir(str(cwd)) if n.endswith(".h5")]
    return os.path.join(str(cwd), name)


def state_bytes(path):
    """Bytes of the solver state's records of every model in the archive ``path``, and by owner: from the
    records' index (rank, start, nbytes, then each key's offset, ndim and shape), no array read."""
    f = h5py.File(path, "r")
    total, owners = 0, {}
    for model in f["solver_state"]:
        group = f["solver_state/%s" % model]
        meta = json.loads(bytes(group["records.keys"][...]).decode())
        index = group["records.index"][...]
        keys, nk = meta["keys"], len(meta["keys"])
        maxnd = (index.shape[1] - 3) // nk - 2
        for r in range(index.shape[0]):
            for j, key in enumerate(keys):
                c = 3 + j * (2 + maxnd)
                nd = index[r, c + 1]
                n = (int(numpy.prod(index[r, c + 2:c + 2 + nd])) if nd else 1) * numpy.dtype(meta["dtypes"][j]).itemsize
                total += n
                owners[key.split("/")[0]] = owners.get(key.split("/")[0], 0) + n
    return total, owners


def _check_references(cwd):
    """check_archive's integrity check on the frames (the mode does not touch them): every data item of every grid
    names a dataset that exists, with the dimensions it declares."""
    from ymf.archive import load_array
    from proteus import Archiver
    (name,) = [n[:-4] for n in os.listdir(str(cwd)) if n.endswith(".ymf")]
    domain = Archiver.readArchiveDomain(name, str(cwd))
    count = 0
    for collection in Archiver.archive_collections(domain):
        for step in collection["data"]:
            for grid in step.get("spatial_collection", [step]):
                for owner in [grid["topology"], grid["geometry"]] + grid.get("attributes", []):
                    item = owner["data_item"]
                    array = load_array(item, str(cwd))
                    assert array.size == numpy.prod(item["dimensions"]), item["data"]
                    count += 1
    return count


def test_dofs_state_is_smaller_and_the_frames_are_whole(tmp_path):
    _go(tmp_path / "full", 1, DAMBREAK, STOPAT=0.04, STATEMODE="full")
    _go(tmp_path / "dofs", 1, DAMBREAK, STOPAT=0.04, STATEMODE="dofs")
    full, by_full = state_bytes(_h5(tmp_path / "full"))
    dofs, by_dofs = state_bytes(_h5(tmp_path / "dofs"))
    # measured (macOS arm64, 1 rank, he = 0.1): 381 kB -> 171 kB, the coupled fields 230 -> 20 kB
    assert dofs < 0.6 * full, (full, dofs)
    assert by_dofs["coupledFields"] < 0.2 * by_full["coupledFields"], (by_full, by_dofs)
    for owner in by_full:
        if owner not in ("coupledFields", "m1"):                      # m1: the spaces of the items, one fewer
            assert by_dofs.get(owner) == by_full[owner], owner       # nothing else is left out
    assert _check_references(tmp_path / "full") == _check_references(tmp_path / "dofs") > 0


def _continued(tmp_path, deck, old_ranks, new_ranks, stop, final, state_mode, hot_mode="full"):
    """The archive of a run stopped at ``stop`` (written in ``state_mode``), hot started on ``new_ranks`` to ``final``:
    its dofs."""
    name = "stop_%d_%s" % (old_ranks, state_mode)
    if not (tmp_path / name).exists():
        _go(tmp_path / name, old_ranks, deck, STOPAT=stop, STATEMODE=state_mode)
    cont = tmp_path / ("cont_%d_%d_%s_%s" % (old_ranks, new_ranks, state_mode, hot_mode))
    shutil.copytree(str(tmp_path / name), str(cont))
    done = _go(cont, new_ranks, deck, STOPAT=final, HOTSTART=stop, STATEMODE=hot_mode)
    log = _log(cont)
    assert "no solver state to restore" not in log + done.stdout + done.stderr
    return _dofs(cont, new_ranks), log


def _bitwise(a, b):
    (ka, va), (kb, vb) = a, b
    assert ka == kb
    assert numpy.array_equal(va, vb), numpy.abs(va - vb).max()


#: What two runs of the same case on N ranks differ by, with nothing changed between them. PETSc's reductions (VecMDot's
#: gemv in GMRES/CGS) sum in an order that follows the malloc alignment of the run, so the last bit of a dof moves from
#: one run to the next on a 3-rank continuation (1 and 2 ranks, and 2 -> 2, are bitwise run to run). Measured on
#: ceds-model (x86_64, damBreakLevelSet 2 -> 3 ranks, pressures of 5e3, 17 sets of four runs, up to 12 sets concurrent): a full-state hot start
#: against a rerun of itself 0 to 2.5e-12 absolute; a dofs-state one against the full-state one 0 to 2.6e-12, with the dofs
#: run EQUAL to one of two full runs in most pairs (the dofs state does not move the result by more than the run moves
#: itself). OPENBLAS_CORETYPE=Haswell, SkylakeX or Zen does not remove it (full against full up to 9.1e-13, 1.2e-12,
#: 2.5e-12). CI's three Linux legs: 1.2e-12, 5.7e-14, 1.4e-12. All of it is 2e-16 to 5e-16 of the model's largest dof. The
#: dofs state is exact where the run is deterministic (the oracle, and 1 rank, are bitwise), so on 3 ranks it is asked to
#: be as close as the noise allows, 1e-11 of the model's largest dof per model: 4 orders above it and many below what a
#: missing piece of state does (a restart: 1e-2 to 1).
RANKS_RTOL = 1.0e-11


def _same_to_rounding(a, b):
    (ka, va), (kb, vb) = a, b
    assert ka == kb
    models = numpy.array([k[0] for k in ka])
    for m in numpy.unique(models):
        scale = numpy.abs(va[models == m]).max() + 1e-300
        worst = numpy.abs(va[models == m] - vb[models == m]).max() / scale
        assert worst <= RANKS_RTOL, (m, worst)


def test_a_hot_start_from_the_dofs_state_is_the_one_from_the_full_state_on_the_same_ranks(tmp_path):
    full, _ = _continued(tmp_path, DAMBREAK, 1, 1, 0.04, 0.1, "full")
    dofs, _ = _continued(tmp_path, DAMBREAK, 1, 1, 0.04, 0.1, "dofs")
    _bitwise(full, dofs)
    # and either archive is read by a run in the other mode (the mode only chooses what is written)
    crossed, _ = _continued(tmp_path, DAMBREAK, 1, 1, 0.04, 0.1, "dofs", hot_mode="dofs")
    _bitwise(full, crossed)
    # the uninterrupted run is the one both continue (test_hotstart_levelset.py: bitwise)
    _go(tmp_path / "uninterrupted", 1, DAMBREAK, STOPAT=0.1)
    _bitwise(_dofs(tmp_path / "uninterrupted", 1), dofs)


@needs_mpi
def test_a_hot_start_from_the_dofs_state_is_the_one_from_the_full_state_on_another_number_of_ranks(tmp_path):
    """damBreakLevelSet archived on 1 rank (and on 2), continued on 2 (and on 3, and on 2 again)."""
    for old, new in ((1, 2), (2, 3), (2, 2)):
        (full, _), (dofs, log) = [_continued(tmp_path, DAMBREAK, old, new, 0.04, 0.1, mode) for mode in ("full", "dofs")]
        _same_to_rounding(full, dofs)
        if old != new:
            assert "continue, M1" in log, (old, new)


@needs_mpi
def test_a_sediment_hot_start_from_the_dofs_state_is_the_one_from_the_full_state(tmp_path):
    """bed_sediment (RANS3PSed, RANS3PF, the pressure-increment projection, VOS, level sets): 1 -> 1 and 1 -> 2 ranks."""
    for old, new in ((1, 1), (1, 2)):
        (full, _), (dofs, log) = [_continued(tmp_path, BED, old, new, 0.021, 0.051, mode) for mode in ("full", "dofs")]
        (_bitwise if old == new == 1 else _same_to_rounding)(full, dofs)
        if old != new:
            assert "continue, M1" in log
    full_bytes, _ = state_bytes(_h5(tmp_path / "stop_1_full"))
    dofs_bytes, _ = state_bytes(_h5(tmp_path / "stop_1_dofs"))
    assert dofs_bytes < 0.75 * full_bytes, (full_bytes, dofs_bytes)


# --- the level-set family (C1 close-out (c)) -----------------------------------------------------------------------------

def _keys(path, model):
    """The keys of the records of ``model``'s solver state."""
    group = h5py.File(path, "r")["solver_state/%s" % model]
    return json.loads(bytes(group["records.keys"][...]).decode())["keys"]


def _model_bytes(path):
    out = {}
    f = h5py.File(path, "r")
    for model in f["solver_state"]:
        group = f["solver_state/%s" % model]
        meta = json.loads(bytes(group["records.keys"][...]).decode())
        index = group["records.index"][...]
        nk = len(meta["keys"])
        maxnd = (index.shape[1] - 3) // nk - 2
        total = 0
        for r in range(index.shape[0]):
            for j in range(nk):
                c = 3 + j * (2 + maxnd)
                nd = index[r, c + 1]
                total += (int(numpy.prod(index[r, c + 2:c + 2 + nd])) if nd else 1) * numpy.dtype(meta["dtypes"][j]).itemsize
        out[model] = total
    return out


def test_dofs_mode_serves_vof_ncls_rdls_and_mcorr(tmp_path):
    """``--state-mode dofs`` is reachable for the level-set family, in the sense the table of the module states (what a hot
    start rebuilds): NCLS, RDLS and MCorr leave out the coupled fields their next step refreshes, VOF keeps its values
    (``q|u``, ``ebqe|u``, ``q|m``: MCorr's postStep writes the mass-corrected value into them, which no residual at the
    archived dofs rebuilds: 3.6e-2 off, C1 round 3). Every one of the four writes less (damBreakLevelSet, 1 rank, he = 0.1,
    t = 0.04, macOS arm64: mcorr 32,930 -> 14,975 B, ncls 51,123 -> 26,499, rdls 39,628 -> 15,004, vof 51,121 -> 38,814;
    2 ranks: 53,604 -> 26,430, 81,254 -> 43,078, 64,664 -> 26,488, 81,250 -> 62,172), and the hot start from it is the
    one from the full state (the tests above: 1 -> 1 bitwise, 1 -> 2, 2 -> 3, 2 -> 2 to rounding)."""
    _go(tmp_path / "full", 1, DAMBREAK, STOPAT=0.04, STATEMODE="full")
    _go(tmp_path / "dofs", 1, DAMBREAK, STOPAT=0.04, STATEMODE="dofs")
    full, dofs = _model_bytes(_h5(tmp_path / "full")), _model_bytes(_h5(tmp_path / "dofs"))
    models = {m: [x for x in full if x.startswith(m)] for m in ("vof", "ncls", "rdls", "mcorr")}
    assert all(len(v) == 1 for v in models.values()), full
    for name, (model,) in models.items():
        assert dofs[model] < full[model], (model, full[model], dofs[model])
    values = {m: [k for k in _keys(_h5(tmp_path / "dofs"), m) if k.startswith("coupledFields/") and
                  any(v in k for v in ("q|u|", "ebqe|u|", "q|m|"))] for m in (x[0] for x in models.values())}
    assert values[models["vof"][0]], "VOF's mass-corrected values are state"
    for name in ("ncls", "rdls", "mcorr"):
        assert not values[models[name][0]], (name, values[models[name][0]])


def test_a_kernel_the_mode_has_no_table_entry_for_writes_all_of_its_state_and_says_so():
    from proteus.NumericalSolution import _CoupledFields
    listed = type("L", (), {"coefficients": type("C", (), {"__module__": "proteus.kernels.NCLS"})()})()
    unlisted = type("L", (), {"coefficients": type("C", (), {"__module__": "proteus.kernels.Richards"})()})()
    assert _CoupledFields(None, listed).rebuilt()
    assert _CoupledFields(None, unlisted).rebuilt() == ()
