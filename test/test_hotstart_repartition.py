"""C14 mode M1: a hot start (continue) on another number of ranks moves the archived solver state to the new
partition (proteus/StateRepartition.py) instead of falling back to a restart.

Three layers:

* the data movement alone, on a synthetic 1D mesh (no MPI, no stepping): every kind of array (element rows,
  exterior-face rows, dofs through the element-local layout), the owners' rows win over ghost copies, a cut face
  keeps what it was given, an array that fits no space is refused naming it;
* the data movement on a real run (vortex2D, the hot start harness): the state a 1 -> 2 and a 2 -> 3 rank hot start
  puts back is, array for array, the one the old partition wrote (bitwise), for FLCBDF on the level set and the
  volume of fluid (43 and 39 arrays);
* the continued run: FLCBDF (stop at step 6, continue to 10) and BackwardEuler on another number of ranks follow
  the trajectory of the run they continue (the old partition's uninterrupted run) to the partition's floor, and a
  restart on the new partition does not.

What "to the floor" means. FLCBDF's step sizes and orders are chosen from error estimates that carry the linear and
nonlinear solves' round-off, so two uninterrupted runs on different numbers of ranks have different step sequences
from the first step (cold, 1 rank vs 2, relative L2 of u: 3.9e-7 after step 1, 8.6e-4 after 3, 1.6e-2 after 5; the
step sizes agree for the first six sub-steps and then differ by 1%). A hot start that moves the state exactly can
only be as close to the old partition's run as the new partition's solves allow, and the closeness is measured at
the first step after the restart. Measured here (macOS arm64, step 7, relative L2 of u / vof against the old
partition's uninterrupted run; the restart fallback this replaces in brackets):
  FLCBDF 2 -> 3 ranks 9.1e-5 / 2.9e-4 (5.3e-1 / 1.16);  2 -> 1 5.6e-5 / 1.0e-4;  1 -> 2 3.6e-3 / 4.4e-2 (6.4e-1 / 1.19)
  BackwardEuler_cfl 2 -> 1 ranks 1.0e-6 / 1.3e-6, 2 -> 3 1.6e-6 / 1.0e-5 (restart 1.3 / 1.1)
  VBDF2 1 -> 2 ranks 6.8e-7 / 6.7e-6 (vs the serial run)
Serial to serial stays bitwise and 2 -> 2 ranks stays 4e-14 (test_hotstart_parallel_state.py).
"""
import glob
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy
import pytest

from proteus import StateRepartition as SR

h5py = pytest.importorskip("h5py")

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "hotstart_measure")
DUMP = os.path.join(HERE, "state_repartition_dump.py")


# ---------------------------------------------------------------------------------------------------------------
# the data movement alone: a 1D mesh of six elements, cut between ranks 0 and 1 with one layer of overlap
# ---------------------------------------------------------------------------------------------------------------
def _piece(elements, owned, cut_nodes):
    """A subdomain of the 1D mesh [0, 6] whose elements are the global ones in ``elements`` (the owned ones first):
    nodes at 0.5 * i + 0.25 * i * i (not uniform, so no two elements share coordinates), the faces are the nodes."""
    nodes_global = sorted({n for e in elements for n in (e, e + 1)})
    local = {n: i for i, n in enumerate(nodes_global)}
    x = numpy.array([[0.5 * n + 0.25 * n * n, 0.0, 0.0] for n in nodes_global])
    en = numpy.array([[local[e], local[e + 1]] for e in elements], dtype='int32')
    # a face is a node; it is exterior to the piece when one element of the piece holds it
    count = {}
    for e in elements:
        for n in (e, e + 1):
            count[n] = count.get(n, 0) + 1
    exterior = [local[n] for n in nodes_global if count[n] == 1]
    eb_elem = numpy.full((len(nodes_global), 2), -1, dtype='int32')
    eb_loc = numpy.full((len(nodes_global), 2), -1, dtype='int32')
    for i, e in enumerate(elements):
        for k, n in enumerate((e, e + 1)):
            if count[n] == 1:
                eb_elem[local[n], 0], eb_loc[local[n], 0] = i, k
    flags = numpy.zeros(len(nodes_global), dtype='int32')
    for n in cut_nodes:
        flags[local[n]] = -1
    mesh = SimpleNamespace(
        nElements_global=len(elements), nElements_owned=owned, nodeArray=x, elementNodesArray=en,
        exteriorElementBoundariesArray=numpy.array(exterior, dtype='int32'),
        nExteriorElementBoundaries_global=len(exterior), elementBoundaryElementsArray=eb_elem,
        elementBoundaryLocalElementBoundariesArray=eb_loc, elementBoundaryMaterialTypes=flags)
    u = SimpleNamespace(dof=numpy.zeros(len(nodes_global)), femSpace=SimpleNamespace(dofMap=SimpleNamespace(l2g=en)))
    return SimpleNamespace(mesh=mesh, u=[u], coefficients=SimpleNamespace(nc=1)), nodes_global


def _fill(lm, elements, nodes_global):
    """Values that are a function of the global entity: q per (element, quadrature point), ebqe per (element, face),
    the dofs per node."""
    q = numpy.array([[100.0 * e + 1, 100.0 * e + 2] for e in elements])
    mesh = lm.mesh
    eb = mesh.exteriorElementBoundariesArray[:mesh.nExteriorElementBoundaries_global]
    ebqe = numpy.array([[100.0 * elements[mesh.elementBoundaryElementsArray[f, 0]]
                         + mesh.elementBoundaryLocalElementBoundariesArray[f, 0] + 0.5] for f in eb])
    lm.u[0].dof[:] = [7.0 * n for n in nodes_global]
    return {"q": q, "ebqe": ebqe, "dofs": lm.u[0].dof.copy(), "step": numpy.array([3.0, 5.0])}


def _records(lm, state):
    spaces, layouts = SR.classify(lm, [("owner", state)], lambda owner: {"step": "S"})
    items = dict(("owner/a." + k, v) for k, v in state.items())
    items.update(layouts)
    items.update(dict(SR.header(lm, spaces)))
    return spaces, items


def test_the_state_of_two_ranks_moves_to_one_and_every_row_is_the_owners():
    elements0, elements1 = [0, 1, 2, 3], [3, 4, 5, 2]          # owned first, one ghost layer
    old = []
    for elements, owned, cut in ((elements0, 3, [4]), (elements1, 3, [2])):
        lm, nodes = _piece(elements, owned, cut)
        state = _fill(lm, elements, nodes)
        if elements is elements1:
            state["q"][3] = 1e9             # element 2 is a ghost here and this copy is stale: the owner's row must win
        spaces, items = _records(lm, state)
        old.append(items)
    assert spaces == {"owner/a.q": "E", "owner/a.ebqe": "X", "owner/a.dofs": "D0", "owner/a.step": "S"}
    new, nodes = _piece(list(range(6)), 6, [])
    expected = _fill(new, list(range(6)), nodes)
    expected_spaces, _ = _records(new, expected)
    assert expected_spaces == spaces
    moved = SR.redistribute(new, 2, lambda r, keys: {k: old[r][k] for k in keys}, spaces, None,
                            SR.input_elements(new))
    numpy.testing.assert_array_equal(moved["owner/a.q"], expected["q"])           # the stale ghost row was not used
    numpy.testing.assert_array_equal(moved["owner/a.dofs"], expected["dofs"])
    numpy.testing.assert_array_equal(moved["owner/a.ebqe"], expected["ebqe"])


def test_an_old_rank_whose_box_does_not_meet_this_rank_is_not_read_and_an_old_archive_reads_all():
    """The archive carries the box of each rank's nodes: a rank reads the headers of the old ranks whose box meets its
    own only (at 144 old ranks the headers of all of them were 51 s of a 390 s start-up), and an archive written
    without the boxes reads them all and moves the same rows."""
    old = []
    for elements, owned, cut in (([0, 1, 2, 3], 3, [4]), ([3, 4, 5, 2], 3, [2])):
        lm, nodes = _piece(elements, owned, cut)
        spaces, items = _records(lm, _fill(lm, elements, nodes))
        old.append(items)
    new, nodes = _piece([0], 1, [1])                     # nodes 0 and 1: old rank 1 holds nodes 2 to 6
    expected = _fill(new, [0], nodes)

    boxes = numpy.stack([SR.bounds(_piece(e, o, c)[0]) for e, o, c in (([0, 1, 2, 3], 3, [4]), ([3, 4, 5, 2], 3, [2]))])

    def move(boxes):
        stats = {}
        moved = SR.redistribute(new, 2, lambda r, keys: {k: old[r][k] for k in keys}, spaces, None,
                                SR.input_elements(new), stats, boxes)
        return moved, stats

    moved, stats = move(boxes)
    assert stats["headers"] == 1 and stats["overlapping"] == 1, stats
    numpy.testing.assert_array_equal(moved["owner/a.q"], expected["q"])
    numpy.testing.assert_array_equal(moved["owner/a.dofs"], expected["dofs"])
    numpy.testing.assert_array_equal(moved["owner/a.ebqe"][:1], expected["ebqe"][:1])   # the other face is the cut one
    # the archive of a run before the boxes: none, every header is read
    moved_all, stats_all = move(None)
    assert stats_all["headers"] == 2 and stats_all["overlapping"] == 1, stats_all
    for key in moved:
        numpy.testing.assert_array_equal(moved[key], moved_all[key])


def _random_bits(rng, *shape):
    """Finite doubles with random bit patterns (random sign, exponent and mantissa): values that no arithmetic path
    returns unchanged, so a copy and a recomputation cannot be mistaken for each other."""
    bits = rng.integers(0, 2 ** 64, size=shape, dtype=numpy.uint64)
    exponent = rng.integers(1, 2047, size=shape, dtype=numpy.uint64)
    return ((bits & numpy.uint64(0x800FFFFFFFFFFFFF)) | (exponent << numpy.uint64(52))).view('d')


def test_the_mover_copies_bytes_whatever_the_bit_pattern():
    """A row the mover takes from its owner is the owner's bytes. Random bit patterns (not values that round-trip
    through some arithmetic) for every kind of array, the ghosts' copies different from the owners' (and random as
    well), 2 ranks to 1 and 1 to 2: the moved arrays are byte-identical to the owners'."""
    rng = numpy.random.default_rng(20261204)
    elem = {e: _random_bits(rng, 2) for e in range(6)}              # q: two values per element
    face = {(e, k): _random_bits(rng, 1) for e in range(6) for k in range(2)}
    node = {n: _random_bits(rng, 1)[0] for n in range(7)}

    def fill(lm, elements, nodes_global, stale=()):
        mesh = lm.mesh
        q = numpy.array([elem[e] for e in elements])
        for i, e in enumerate(elements):
            if e in stale:                  # this rank's copy of an element it does not own: not the owner's bytes
                q[i] = _random_bits(rng, 2)
        eb = mesh.exteriorElementBoundariesArray[:mesh.nExteriorElementBoundaries_global]
        ebqe = numpy.array([face[(elements[mesh.elementBoundaryElementsArray[f, 0]],
                                  mesh.elementBoundaryLocalElementBoundariesArray[f, 0])] for f in eb])
        lm.u[0].dof[:] = [node[n] for n in nodes_global]
        return {"q": q, "ebqe": ebqe, "dofs": lm.u[0].dof.copy(), "step": numpy.array([3.0, 5.0])}

    def move(pieces, new_elements):
        old, spaces = [], None
        for elements, owned, cut, stale in pieces:
            lm, nodes = _piece(elements, owned, cut)
            spaces, items = _records(lm, fill(lm, elements, nodes, stale))
            old.append(items)
        new, nodes = _piece(new_elements, len(new_elements), [])
        moved = SR.redistribute(new, len(old), lambda r, keys: {k: old[r][k] for k in keys}, spaces, None,
                                SR.input_elements(new))
        expected = fill(new, new_elements, nodes)
        return moved, expected

    # 2 -> 1: elements 2 and 3 are in both pieces (a ghost copy in each), element 2 is owned by rank 0, 3 by rank 1
    moved, expected = move([([0, 1, 2, 3], 3, [4], (3,)), ([3, 4, 5, 2], 3, [2], (2,))], list(range(6)))
    for key in ("q", "dofs", "ebqe"):
        assert moved["owner/a." + key].tobytes() == expected[key].tobytes(), key
    # 1 -> 2: rank 0 owns 0..2 and holds 3 as a ghost, rank 1 owns 3, 4, 5 and holds 2 (the face the cut makes is not read)
    whole, nodes = _piece(list(range(6)), 6, [])
    spaces, items = _records(whole, fill(whole, list(range(6)), nodes))
    for elements, cut in (([0, 1, 2, 3], [4]), ([3, 4, 5, 2], [2])):
        new, nodes = _piece(elements, 3, cut)
        moved = SR.redistribute(new, 1, lambda r, keys: {k: items[k] for k in keys}, spaces, None,
                                SR.input_elements(new))
        expected = fill(new, elements, nodes)
        cut_rows = SR._cut_faces(new)
        for key in ("q", "dofs"):
            assert moved["owner/a." + key].tobytes() == expected[key].tobytes(), (elements, key)
        assert moved["owner/a.ebqe"][~cut_rows].tobytes() == expected["ebqe"][~cut_rows].tobytes()


def test_the_state_of_one_rank_moves_to_two_and_a_cut_face_keeps_what_it_was_given():
    lm, nodes = _piece(list(range(6)), 6, [])
    state = _fill(lm, list(range(6)), nodes)
    spaces, items = _records(lm, state)
    for elements, owned, cut in (([0, 1, 2, 3], 3, [4]), ([3, 4, 5, 2], 3, [2])):
        new, nodes = _piece(elements, owned, cut)
        moved = SR.redistribute(new, 1, lambda r, keys: {k: items[k] for k in keys}, spaces, None,
                                SR.input_elements(new))
        expected = _fill(new, elements, nodes)
        numpy.testing.assert_array_equal(moved["owner/a.q"], expected["q"])
        numpy.testing.assert_array_equal(moved["owner/a.dofs"], expected["dofs"])
        # the face the partition cut is an interior face of the old partition: no row, zero (not read there)
        cut_rows = SR._cut_faces(new)
        assert cut_rows.sum() == 1
        numpy.testing.assert_array_equal(moved["owner/a.ebqe"][~cut_rows], expected["ebqe"][~cut_rows])
        assert (moved["owner/a.ebqe"][cut_rows] == 0).all()


def test_a_history_of_dof_vectors_moves_along_its_dof_axis():
    """TADR's carried masses: one row per carried time, the dofs on the second axis (declared ``D0#1``)."""
    lm, nodes = _piece(list(range(6)), 6, [])
    hist = numpy.array([[7.0 * n + t for n in nodes] for t in (0.0, 0.5, 1.0)])      # (3, nDOF)
    spaces, layouts = SR.classify(lm, [("owner", {"carried_M": hist, "carried_t": numpy.array([0.0, 0.5, 1.0])})],
                                  lambda owner: {"carried_M": "D0#1", "carried_t": "S"})
    assert spaces == {"owner/a.carried_M": "D0#1", "owner/a.carried_t": "S"}
    items = {"owner/a.carried_M": hist}
    items.update(layouts)
    items.update(dict(SR.header(lm, spaces)))
    assert layouts["m1/owner/a.carried_M"].shape == (6, 3, 2)                            # elements, times, local dofs
    for elements, owned, cut in (([0, 1, 2, 3], 3, [4]), ([3, 4, 5, 2], 3, [2])):
        new, nodes_new = _piece(elements, owned, cut)
        moved = SR.redistribute(new, 1, lambda r, keys: {k: items[k] for k in keys}, spaces, None,
                                SR.input_elements(new))
        numpy.testing.assert_array_equal(
            moved["owner/a.carried_M"], numpy.array([[7.0 * n + t for n in nodes_new] for t in (0.0, 0.5, 1.0)]))
    with pytest.raises(SR.Ineligible, match="along axis 1"):
        SR.classify(lm, [("owner", {"x": numpy.zeros((3, 5))})], lambda owner: {"x": "D0#1"})


def test_a_mesh_that_is_not_the_archived_one_is_refused_naming_what_is_missing():
    lm, nodes = _piece([0, 1, 2], 3, [])
    state = _fill(lm, [0, 1, 2], nodes)
    spaces, items = _records(lm, state)
    new, _ = _piece([0, 1, 2, 3], 4, [])               # element 3 is in no old rank
    with pytest.raises(SR.Ineligible, match="1 of this rank's 4 elements are in no old rank"):
        SR.redistribute(new, 1, lambda r, keys: {k: items[k] for k in keys}, spaces, None, SR.input_elements(new))


def test_an_array_that_fits_no_space_makes_the_model_ineligible_and_names_it():
    lm, nodes = _piece(list(range(6)), 6, [])
    with pytest.raises(SR.Ineligible, match=r"owner/a\.history: an array of shape \(5,\)"):
        SR.classify(lm, [("owner", {"history": numpy.zeros(5), "q": numpy.zeros((6, 2))})], lambda owner: {})
    # declared, it is fine; a wrong declaration is refused too
    spaces, _ = SR.classify(lm, [("owner", {"history": numpy.zeros(5)})], lambda owner: {"history": "S"})
    assert spaces == {"owner/a.history": "S"}
    with pytest.raises(SR.Ineligible, match="declared one row per element"):
        SR.classify(lm, [("owner", {"history": numpy.zeros(5)})], lambda owner: {"history": "E"})


def test_an_array_that_fits_two_spaces_is_ineligible_until_the_owner_says():
    lm, nodes = _piece(list(range(6)), 6, [])            # 6 elements and 6 ... dofs are 7: make dofs 6 by hand
    lm.u[0].dof = numpy.zeros(6)
    with pytest.raises(SR.Ineligible):
        SR.classify(lm, [("owner", {"x": numpy.zeros((6, 2))})], lambda owner: {})
    spaces, _ = SR.classify(lm, [("owner", {"x": numpy.zeros((6, 2))})], lambda owner: {"x": "E"})
    assert spaces["owner/a.x"] == "E"


def test_coordinates_key_the_elements_whatever_their_numbering():
    a, _ = _piece([0, 1, 2, 3], 3, [4])
    b, _ = _piece([3, 4, 5, 2], 3, [2])
    ka, kb = SR.input_elements(a), SR.input_elements(b)
    assert len(set(ka) & set(kb)) == 2 and len(set(ka)) == 4          # elements 2 and 3 are in both


class _FakeIntegrator(object):
    """The part of an FLCBDF_lite wrapper FLCBDF.state/set_state touch: a packed state of 82 scalars (neq at 17)
    and 12 vectors of n values."""

    def __init__(self, n, neq, seed):
        rng = numpy.random.RandomState(seed)
        self.packed = rng.rand(82 + 12 * n)
        self.packed[17] = neq
        self.received = None

    def state(self):
        return self.packed.copy()

    def set_state(self, packed):
        self.received = numpy.array(packed)


def _fake_flcbdf():
    from proteus import TimeIntegration
    ti = object.__new__(TimeIntegration.FLCBDF)
    ti.tLast, ti.dt, ti.t = 0.5, 0.01, 0.51
    ti.flcbdf = {0: _FakeIntegrator(12, 1234, 1), ("u", 0): _FakeIntegrator(5, 77, 2)}
    return ti


def test_flcbdf_state_is_split_into_scalars_and_vectors_and_declares_where_they_live():
    ti = _fake_flcbdf()
    st = ti.state()
    assert sorted(k for k in st if k.startswith("flcbdf_m0")) == sorted(["flcbdf_m0_s"] + ["flcbdf_m0_v%d" % i for i in range(12)])
    assert st["flcbdf_m0_s"].shape == (82,) and st["flcbdf_m0_v3"].shape == (12,) and st["flcbdf_u0_v11"].shape == (5,)
    assert st["flcbdf_m0_s"][17] == 0.0           # neq depends on the partition and nothing reads it: not carried
    spaces = ti.state_spaces()
    assert set(spaces) == set(k for k in st if k.startswith("flcbdf_"))
    assert spaces["flcbdf_m0_s"] == "S" and spaces["flcbdf_u0_s"] == "S"
    assert all(spaces["flcbdf_m0_v%d" % i] == "Qflat" and spaces["flcbdf_u0_v%d" % i] == "D0" for i in range(12))


def test_flcbdf_set_state_reads_the_split_state_and_the_old_packed_one():
    ti = _fake_flcbdf()
    original = {k: f.packed.copy() for k, f in ti.flcbdf.items()}
    st = ti.state()
    for f in ti.flcbdf.values():                  # another partition: the live neq is its own
        f.packed[17] += 1
    ti.set_state(st)
    for k, f in ti.flcbdf.items():
        expected = original[k].copy()
        expected[17] = f.packed[17]
        numpy.testing.assert_array_equal(f.received, expected)
    # an archive written before the split: one packed array per integrator
    old = {"tLast": 0.5, "dt": 0.01, "flcbdf_m0": original[0], "flcbdf_u0": original[("u", 0)]}
    for f in ti.flcbdf.values():
        f.received = None
    ti.set_state(old)
    for k, f in ti.flcbdf.items():
        expected = original[k].copy()
        expected[17] = f.packed[17]
        numpy.testing.assert_array_equal(f.received, expected)
    assert ti.tLast == 0.5 and ti.dt == 0.01


# ---------------------------------------------------------------------------------------------------------------
# on real runs: vortex2D under the hot start harness
# ---------------------------------------------------------------------------------------------------------------
def _find_mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _find_mpiexec()
needs_mpi = pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")


def _flcbdf_built():
    try:
        from proteus import flcbdfWrappers  # noqa: F401
        return True
    except ImportError:
        return False


needs_flcbdf = pytest.mark.skipif(not _flcbdf_built(), reason="needs the experimental flcbdfWrappers extension")


def _run(out, ranks, ti, order, mode, n=None, endn=None, dump=None, **extra):
    os.makedirs(str(out), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", FI_PROVIDER="tcp",
               PYTHONPATH=os.pathsep.join([HARNESS] + [p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]))
    if ranks > 1:
        env["HS_PARALLEL"] = "1"            # the PETSc linear solvers of the n files in parallel (a serial run keeps LU)
    if endn is not None:
        env["HS_ENDN"] = str(endn)
    env.update({k: str(v) for k, v in extra.items()})
    cmd = [sys.executable] + ([DUMP] if dump else []) + [os.path.join(HARNESS, "run_case.py"), str(out), ti, order, mode]
    if mode != "full":
        cmd.append(str(n))
    if dump:
        env["STATE_DUMP"], env["STATE_DUMP_PREFIX"] = dump
    if ranks > 1:
        cmd = [MPIEXEC, "-n", str(ranks)] + cmd
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-2500:]
    return done


def _fields(path, step, fields=("u", "vof")):
    """The fields of a step with the nodes sorted by their coordinates: runs on different numbers of ranks number
    the nodes differently, and every step carries its own mesh datasets."""
    with h5py.File(path, "r") as f:
        x = numpy.array(f["nodesSpatial_Domain%d" % step])
        order = numpy.lexsort((x[:, 2], x[:, 1], x[:, 0]))
        return [numpy.array(f["%s_t%d" % (name, step)])[order] for name in fields]


def _difference(a, b, step):
    return [numpy.linalg.norm(x - y) / numpy.linalg.norm(x) for x, y in zip(_fields(a, step), _fields(b, step))]


def _log(path):
    with open(os.path.join(str(path), "proteus_default.log")) as f:
        return f.read()


def _excess_over_predictor_rounding(olds, key, space, rows, diff):
    """The largest amount by which ``diff`` (new ynprime against the old owner's) exceeds 16 eps sum_i |gamma_i phi_i|
    over the rows (0.0 when none does): the rounding error of FLCBDF's predictor sum, from the old integrator's
    own gamma, k and phi history (``flcbdf_<k>_s``: k at 18, gamma_0..5 at 76..81; phi_i is vector i)."""
    name = key.split("||")[0]
    prefix = name[:-len("_v8")]
    scalars = olds[0][prefix + "_s||S"]
    k = int(scalars[18])
    gamma = scalars[76:82]
    scale = numpy.zeros(diff.shape)
    for i in range(1, k + 1):
        phi = numpy.array([olds[r][prefix + "_v%d||%s" % (i, space)][j] for r, j in rows]).astype(float)
        scale += numpy.abs(gamma[i] * phi)
    return float(max((diff - 16 * numpy.finfo(float).eps * scale).max(), 0.0))


def _compare_dumps(directory, model):
    """Every array the new ranks put back, against the old ranks' (the owner's row of each element, through the
    element keys): ``(number of arrays compared, {name: largest difference})`` for the arrays that are not
    bitwise equal. Faces the partition cut are not compared. ``detail`` names, for the worst row of each such array,
    the new rank and row, the old owner's row, every other old copy (ghosts) of that element, and the values.

    One array is not compared bitwise: an FLCBDF integrator's ``ynprime`` (``flcbdf_*_v8``), which is not carried but
    derived. The mover and ``set_state`` copy it exactly (the hot start's first ``set_dt``, ``_SystemStep.set_state``,
    then overwrites it): ``FLCBDF_lite::setDT`` runs ``step()`` and so ``predictor()``, which rebuilds ``ynprime`` =
    sum over i = 1..k of gamma_i * phi_i with BLAS ``axpy``, as the uninterrupted run does at the start of every
    step. On another partition the vectors have another length and layout, and an AVX2 ``axpy`` (OpenBLAS Haswell
    and Zen kernels, the GitHub runners' CPUs; ``OPENBLAS_CORETYPE=Haswell`` reproduces it anywhere) rounds an
    element with an FMA in its vector body and without one in its scalar tail: the last row of a rank differed
    by 1 ulp (3.5e-18 at 2e-2). It is compared to the rounding error of that sum, 16 eps * sum |gamma_i phi_i|."""
    olds = [numpy.load(f) for f in sorted(glob.glob(os.path.join(directory, "old_%s_r*.npz" % model)))]
    where, face = {}, {}
    for r, old in enumerate(olds):
        owned = int(old["nOwned"][0])
        for i, k in enumerate(old["elements"]):
            if int(k) not in where or i < owned:
                where[int(k)] = (r, i)
        ox, nowned = old["xkeys"], old["xkeys"][:, 2]
        for i, k in enumerate(ox[:, 0] * 16 + ox[:, 1]):
            if int(k) not in face or nowned[i]:
                face[int(k)] = (r, i)
    items, bad, detail = 0, {}, {}
    copies = {}
    for r, old in enumerate(olds):
        for i, k in enumerate(old["elements"]):
            copies.setdefault(int(k), []).append((r, i))
    for path in sorted(glob.glob(os.path.join(directory, "new_%s_r*.npz" % model))):
        new = numpy.load(path)
        rows = [where[int(k)] for k in new["elements"]]
        nx = new["xkeys"]
        faces = [(face.get(int(k)), c) for k, c in zip(nx[:, 0] * 16 + nx[:, 1], new["cut"])]
        keep = [i for i, (f, c) in enumerate(faces) if f is not None and not c]
        for key in olds[0].files:
            if "||" not in key:
                continue
            _, space = key.split("||")
            b = new[key]
            def old_rows(selected):
                return numpy.array([olds[r][key][i] for r, i in selected])
            if space == "X":
                d = numpy.abs(old_rows([faces[i][0] for i in keep]).astype(float) - b[keep].astype(float)).max() if keep else 0.0
            elif space == "S":
                a = olds[0][key]
                d = numpy.abs(a.astype(float) - b.astype(float)).max() if a.shape == b.shape else numpy.inf
            else:
                diff = numpy.abs(old_rows(rows).astype(float) - b.astype(float)) if b.size else numpy.zeros(1)
                d = diff.max()
                if d != 0 and key.split("/a.")[-1].endswith("_v8||%s" % space) and "flcbdf" in key:
                    d = _excess_over_predictor_rounding(olds, key, space, rows, diff)
                if d != 0 and float(d) > bad.get(key, 0.0):
                    row = int(numpy.unravel_index(diff.argmax(), diff.shape)[0])
                    k = int(new["elements"][row])
                    detail[key] = {"new": (os.path.basename(path), row), "owner": rows[row], "old copies": [
                        (r, i, i < int(olds[r]["nOwned"][0]), olds[r][key][i].tolist()) for r, i in copies[k]],
                        "new value": b[row].tolist()}
            items += 1
            if d != 0:
                bad[key] = max(bad.get(key, 0.0), float(d))
    return items, bad, detail


@needs_mpi
@needs_flcbdf
@pytest.mark.parametrize("ranks", [(1, 2), (2, 3)], ids=["1to2", "2to3"])
def test_every_array_of_the_state_moves_bitwise(tmp_path, ranks):
    old_ranks, new_ranks = ranks
    out = tmp_path / "run"
    _run(out, old_ranks, "flcbdf", "2", "stop", 6, dump=("write", str(tmp_path / "old")))
    _run(out, new_ranks, "flcbdf", "2", "hot", 6, endn=7, dump=("read", str(tmp_path / "new")))
    log = _log(out)
    assert "continue, M1" in log and "no solver state to restore" not in log
    models = sorted(os.path.basename(f)[len("old_"):-len("_r0.npz")] for f in glob.glob(str(tmp_path / "old_*_r0.npz")))
    assert len(models) == 4
    total = 0
    for model in models:
        items, bad, detail = _compare_dumps(str(tmp_path), model)
        assert not bad, (model, bad, detail)
        total += items
    assert total > 80


def _trajectory_case(tmp_path, ti, order, old_ranks, new_ranks, end=8):
    """Stop on old_ranks at step 6, continue to ``end`` on new_ranks, restart on new_ranks; the uninterrupted run
    on old_ranks. Returns the two hot directories and the file name."""
    _run(tmp_path / "full", old_ranks, ti, order, "full", endn=end)
    _run(tmp_path / "stop", old_ranks, ti, order, "stop", 6)
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "continue"))
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "restart"))
    _run(tmp_path / "continue", new_ranks, ti, order, "hot", 6, endn=end)
    _run(tmp_path / "restart", new_ranks, ti, order, "hot", 6, endn=end, HS_HOTMODE="restart")
    name = [f for f in os.listdir(str(tmp_path / "full")) if f.startswith("hs_") and f.endswith(".h5")][0]
    return name


@needs_mpi
@needs_flcbdf
def test_flcbdf_continues_on_three_ranks_what_two_ranks_began(tmp_path):
    name = _trajectory_case(tmp_path, "flcbdf", "2", 2, 3)
    log = _log(tmp_path / "continue")
    assert "continue, M1" in log and "no solver state to restore" not in log
    full, cont, rest = (str(tmp_path / d / name) for d in ("full", "continue", "restart"))
    u, vof = _difference(full, cont, 7)
    assert u < 1e-3 and vof < 3e-3, (u, vof)                      # measured 9.1e-5 / 2.9e-4
    ru, rvof = _difference(full, rest, 7)
    assert ru > 1e-2 and rvof > 1e-1, (ru, rvof)                  # restart: 3.2e-2 / 3.2e-1 (5.3e-1 / 1.16 read through the wrong numbering)
    # the step is the same step: the first sub-step after the restart has the step size of the run it continues
    assert u * 100 < ru and vof * 100 < rvof


@needs_mpi
def test_backward_euler_continues_on_one_rank_what_two_ranks_began(tmp_path):
    name = _trajectory_case(tmp_path, "be", "1", 2, 1)
    log = _log(tmp_path / "continue")
    assert "continue, M1" in log and "no solver state to restore" not in log
    full, cont, rest = (str(tmp_path / d / name) for d in ("full", "continue", "restart"))
    u, vof = _difference(full, cont, 7)
    assert u < 1e-4 and vof < 1e-4, (u, vof)                      # measured 1.0e-6 / 1.3e-6
    ru, rvof = _difference(full, rest, 7)
    assert ru > 1e-3 and rvof > 1e-2, (ru, rvof)                  # restart: 1.9e-3 / 2.1e-2 (1.3 / 1.1 read through the wrong numbering)
    assert u * 100 < ru and vof * 100 < rvof


@needs_mpi
def test_vbdf_continues_on_two_ranks_what_one_rank_began(tmp_path):
    """VBDF's step sizes are an array of global scalars (declared ``S`` in state_spaces), its histories are element
    quadrature arrays."""
    name = _trajectory_case(tmp_path, "vbdf", "2", 1, 2)
    log = _log(tmp_path / "continue")
    assert "continue, M1" in log and "no solver state to restore" not in log
    full, cont = str(tmp_path / "full" / name), str(tmp_path / "continue" / name)
    u, vof = _difference(full, cont, 7)
    assert u < 1e-4 and vof < 1e-3, (u, vof)                      # measured 6.8e-7 / 6.7e-6


# ---------------------------------------------------------------------------------------------------------------
# a deck with the pressure-increment projection, a sediment model stepping before the fluid, particles' arrays
# ---------------------------------------------------------------------------------------------------------------
STEP_RETRY = os.path.join(HERE, "step_retry_mpi.py")


def _deck(cwd, ranks, extra):
    os.makedirs(str(cwd), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", FI_PROVIDER="tcp", DIR="RANS3PSed/bed_sediment", SO="tank_so.py",
               OPTS="duration=0.06 dtout=0.01 refinement=10", STEPEXACT="1",
               PYTHONPATH=os.pathsep.join([p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]))
    env.update({k: str(v) for k, v in extra.items()})
    cmd = [sys.executable, STEP_RETRY]
    if ranks > 1:
        cmd = [MPIEXEC, "-n", str(ranks)] + cmd
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800, cwd=str(cwd))
    if done.returncode != 0:
        # the first lines that say why (a solver failure and its retry come long before the abort the tail shows)
        marks = ("failed", "Retrying", "retry", "diverge", "Traceback")
        first = [l for l in (done.stdout + done.stderr).splitlines() if any(m in l for m in marks)][:25]
        assert False, "\n".join(first) + "\n...\n" + done.stdout[-1500:] + done.stderr[-2500:]
    return done


def _dofs(cwd, ranks):
    rows = {}
    for rank in range(ranks):
        name = "u.csv" if ranks == 1 else "u%d.csv" % rank
        for row in numpy.loadtxt(os.path.join(str(cwd), name), delimiter=",", skiprows=1, ndmin=2):
            rows.setdefault(tuple(row[:4]), row[4])
    keys = sorted(rows)
    return keys, numpy.array([rows[k] for k in keys])


def _per_model(a, b):
    (ka, va), (kb, vb) = a, b
    assert ka == kb
    models = numpy.array([k[0] for k in ka])
    return {int(m): numpy.abs(va[models == m] - vb[models == m]).max() / (numpy.abs(va[models == m]).max() + 1e-300)
            for m in numpy.unique(models)}


@needs_mpi
def test_bed_sediment_continues_on_two_ranks_what_one_rank_began_to_the_partitions_floor(tmp_path):
    """RANS3PSed stepping before RANS3PF with the pressure-increment projection, VOS and the level set models
    (test/RANS3PSed/bed_sediment, the oracle deck; 12 dof groups). Archived on 1 rank at t = 0.021, continued on 2.

    The uninterrupted runs on 1 and on 2 ranks differ by the partition's own floor (5e-4 and 2.5e-4 on RANS3PF's
    velocities, 2e-2 to 1.4e-1 on the sediment's pressure increment and velocity: the solves, not the state; the
    floor itself moves by 20% from one machine to another). The continued run is at most that far from the 1-rank
    run, model by model (ceds-model: 0.0 to 1.0 times the floor; CI's Linux runner: 1.8 times on the sediment's
    pressure increment, its macOS runner 3.1 times, where the two partitions' noise differs), and 2 -> 2 ranks is bitwise (0.0); a restart is
    1e-3 to 3.7 away and the dofs of a scrambled frame were 0.98 away on the first model."""
    _deck(tmp_path / "full1", 1, {"STOPAT": 0.051})
    _deck(tmp_path / "full2", 2, {"STOPAT": 0.051})
    _deck(tmp_path / "stop", 1, {"STOPAT": 0.021})
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "continue"))
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "restart"))
    cont = _deck(tmp_path / "continue", 2, {"STOPAT": 0.051, "HOTSTART": 0.021})
    _deck(tmp_path / "restart", 2, {"STOPAT": 0.051, "HOTSTART": 0.021, "HOTSTARTMODE": "restart"})
    shutil.copytree(str(tmp_path / "stop"), str(tmp_path / "restart1"))
    _deck(tmp_path / "restart1", 1, {"STOPAT": 0.051, "HOTSTART": 0.021, "HOTSTARTMODE": "restart"})
    assert "RuntimeWarning: hot start (continue)" not in cont.stderr, cont.stderr[-3000:]
    full1, full2 = _dofs(tmp_path / "full1", 1), _dofs(tmp_path / "full2", 2)
    floor = _per_model(full1, full2)
    moved = _per_model(full1, _dofs(tmp_path / "continue", 2))
    restarted = _per_model(full1, _dofs(tmp_path / "restart", 2))
    assert max(floor.values()) > 1e-2                                   # the floor is real on this deck
    # Three dof groups are last-bit noise amplified by the deck: the conservative level set correction (key 400) and
    # the sediment's pressure increment and velocity (500, 501). The floor of those is not a number but a draw:
    # between partitions of one machine (ceds-model, same code, uninterrupted runs against the 1-rank run) key 500 is
    # 2.6e-2 on 2 ranks, 7.4e-2 on 6, 2.1e-1 on 4, 2.3e-1 on 3; key 400 is 1.7e-2 to 3.7e-2; key 501 is 0.14 to 0.19.
    # Between machines it moves with the last bit: the 2-rank floor on key 500 was 2.2e-2 and 2.9e-2 on CI's Linux
    # runner (two runs of the same code) and 8.0e-3 on its macOS runner. The continued run does not follow the
    # draw: 2.59e-2 on ceds-model, 2.50e-2 on macOS, 3.9e-2 and 0.114 on the Linux runner, i.e. 1.0, 1.0, 1.6 and
    # 3.9 times max(floor, 2.5e-2), where 2.5e-2 is the 2-rank noise of the deck. So these groups are named (a floor
    # drawn below 1e-2 does not make a group quiet), and the bound is 5 times that larger number: key 500 on the
    # Linux runner forces at least 4 (3.9 measured), 5 leaves 1.3x on it and 5x on the other draws. The other groups
    # stay at 3 times the floor drawn.
    # Margin to the defect the test is for, measured on ceds-model (the restart from the same frame, which reads the
    # solution and not the history, is the continued run's wrong answer): 0.36 on key 400 (bound 0.125: 2.9x), 0.96
    # on key 500 (0.129: 7.4x); key 501 does not discriminate (restart 0.42 under a bound of 0.70, as its floor is
    # 0.14), the quiet groups carry the check there (key 0: restart 2.5e-2 against a bound of 2.2e-8, the scrambled
    # frame 0.98), and the last assertion below is unchanged.
    noisy = (400, 500, 501)
    bound = lambda m: (5 * max(floor[m], 2.5e-2) if m in noisy or floor[m] > 1e-2 else 3 * floor[m]) + 1e-12
    for m in floor:
        assert moved[m] <= bound(m), (m, moved[m], floor[m])
    # a restart on 2 ranks from the 1-rank frame starts from the frame's solution, on the right nodes: it is the
    # restart on 1 rank to the partition's floor (the frame was read through the new partition's numbering, onto
    # the wrong nodes, until C14 round 3: 0.98 on model 0, and an SSP stage assert on some platforms)
    restart_floor = _per_model(_dofs(tmp_path / "restart1", 1), _dofs(tmp_path / "restart", 2))
    for m in floor:
        assert restart_floor[m] <= bound(m), (m, restart_floor[m], floor[m])   # ceds-model: 0.0-1.3x
    assert max(restarted.values()) > 1.0 and sum(restarted[m] > 10 * moved[m] for m in moved) >= 6, (moved, restarted)
