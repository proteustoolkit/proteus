"""Hot start onto another partition (C14 mode M1): the solver state of an archive, re-keyed by element.

The solver state (``solver_state/<model>``, NumericalSolution.archiveSolverState) is written per rank: arrays at the
rank's own element quadrature points, exterior-face quadrature points and dofs, ghosts and overlap included. A rank of
another partition cannot read them as they are. What does not depend on the partition is the element itself: the
partitioner keeps each element's vertices and their order, so a quadrature point, a local face and a local dof are the
same one on every partition once the element is named by something partition independent. That name is a hash of the
element's vertex coordinates (``input_elements``); the input mesh's element index would do where the partitioner
publishes it, but it does not for a grid generated in pieces or an element partition.
This module gives the state that key:

* every array of the state has a *space*: ``S`` (a scalar or a vector of global scalars: the same on every rank), ``E``
  (one row per element: quadrature, element-face and per-element arrays), ``Qflat`` (``E`` with the rows flattened,
  FLCBDF's vectors), ``X`` (one row per exterior face), ``D<ci>`` (the dofs of component ci) and ``U`` (the solver's free
  unknowns). An owner declares them (``state_spaces()``) or the space is inferred from the array's leading dimension
  against this level model's own sizes; an array that fits no space, or two, makes the whole model ineligible and the hot
  start falls back to ``restart`` for it, naming the array (all or nothing, as the same-partition read already is).
* the dofs are written once more in element-local layout (``m1/<item>``: ``dof[l2g]``), which is a layout keyed by element.
* the header, per rank: ``m1/elementInput`` (the key of each local element, owned first), ``m1/nOwned``,
  ``m1/exteriorKeys`` (element key, local face, owned) and ``m1/spaces`` (the space of each item, as JSON).
* the box of each rank's nodes (``bounds``: ``[[min x, y, z], [max x, y, z]]``) in a records dataset of its own that
  a rank reads whole in one read: a hot start reads the headers of the old ranks whose box meets its own only (an
  archive without the boxes reads them all).

Reading, a rank takes the rows of its elements (and faces) from every old rank, preferring the old owner's row (so that
every copy is the owner's value, as after a ghost update); scalars come from old rank 0 and were checked equal across the
old ranks when written. A face the partition cut (flag -1) is exterior to one partition and interior to another, so it
keeps what it was given when no old rank has it as an exterior face.
"""
import json
import time

import numpy

#: keys of the header items and the prefix of the dofs' element-local layout, in a model's records
HEADER = ("m1/elementInput", "m1/nOwned", "m1/exteriorKeys", "m1/spaces")
LAYOUT_PREFIX = "m1/"


class Ineligible(Exception):
    """The state of a model cannot be moved to another partition; ``str`` says which array and why."""


def _mesh(lm):
    return lm.mesh


_MASK = numpy.uint64(0xFFFFFFFFFFFFFFFF)


def _mix(h, column):
    """One splitmix64 round folding a uint64 column into the running hash (wraps modulo 2**64)."""
    with numpy.errstate(over="ignore"):
        x = (h ^ column) + numpy.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> numpy.uint64(30))) * numpy.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> numpy.uint64(27))) * numpy.uint64(0x94D049BB133111EB)
        return x ^ (x >> numpy.uint64(31))


def input_elements(lm):
    """A key for each of this rank's elements (all of them, overlap included; the owned elements first) that is the
    same on every partition of the mesh: a hash of the element's vertex coordinates in the element's own vertex
    order.

    Not the input mesh's element index: a regular grid generated in pieces (``MeshTools.cartesianSubdomain``) and
    an element partition number the global mesh in an order that is not published, so ``_localInputNumbering`` says
    "identity" for them and an input index would name another element on another rank count (measured: vortex2D,
    1 rank vs 2). The coordinates and the vertex order are what the partitioner keeps, and what a quadrature
    point, a local face and a local dof are defined by. -0.0 and 0.0 hash alike. Raises Ineligible when two
    elements of this rank have the same key (a degenerate mesh)."""
    mesh = _mesh(lm)
    nodes = numpy.ascontiguousarray(numpy.asarray(mesh.nodeArray, dtype='d') + 0.0)
    en = numpy.asarray(mesh.elementNodesArray)
    h = numpy.full(mesh.nElements_global, 0x1234567, dtype=numpy.uint64)
    bits = nodes.view(numpy.uint64)
    for vertex in range(en.shape[1]):
        for axis in range(nodes.shape[1]):
            h = _mix(h, bits[en[:, vertex], axis])
    keys = (h >> numpy.uint64(5)).astype('int64')      # 59 bits: a face code (key * 16 + face) stays in int64
    if len(numpy.unique(keys)) != len(keys):
        raise Ineligible("two elements of this rank have the same vertex coordinates")
    return keys


def exterior_keys(lm, elements_input):
    """(nExterior, 3) int64: the input element of each exterior face, its local face number and whether the element is
    owned by this rank."""
    mesh = _mesh(lm)
    eb = numpy.asarray(mesh.exteriorElementBoundariesArray[:mesh.nExteriorElementBoundaries_global])
    e = numpy.asarray(mesh.elementBoundaryElementsArray)[eb, 0]
    f = numpy.asarray(mesh.elementBoundaryLocalElementBoundariesArray)[eb, 0]
    owned = (e < mesh.nElements_owned).astype('int64')
    return numpy.stack([elements_input[e], f.astype('int64'), owned], axis=1)


def _cut_faces(lm):
    """Which of this rank's exterior faces the partition cut (boundary flag -1, rank interface)."""
    mesh = _mesh(lm)
    eb = numpy.asarray(mesh.exteriorElementBoundariesArray[:mesh.nExteriorElementBoundaries_global])
    return numpy.asarray(mesh.elementBoundaryMaterialTypes)[eb] == -1


def _face_codes(keys):
    return keys[:, 0] * 16 + keys[:, 1]   # keys are 59 bits: this wraps nowhere


def _dof_spaces(lm):
    return [(ci, lm.u[ci].dof.shape[0], numpy.asarray(lm.u[ci].femSpace.dofMap.l2g)) for ci in range(lm.coefficients.nc)]


def infer(lm, key, value):
    """The space of an array of an owner's state, from its leading dimension, or None."""
    mesh = _mesh(lm)
    if value.ndim == 0:
        return "S"
    found = set()
    n = value.shape[0]
    if n == mesh.nElements_global:
        found.add("E")
    if n == mesh.nExteriorElementBoundaries_global and value.ndim >= 2 and (mesh.nExteriorElementBoundaries_global > 0
                                                                          or n == 0):
        found.add("X")
    dofs = [(ci, l2g) for ci, nd, l2g in _dof_spaces(lm) if nd == n]
    if dofs:
        if all(numpy.array_equal(dofs[0][1], l2g) for _, l2g in dofs[1:]):
            found.add("D%d" % dofs[0][0])
        else:
            found.add("D?")
    return found.pop() if len(found) == 1 and "D?" not in found else None


def _ci_axis(space):
    """(component, axis of the dofs) of a ``D<ci>`` or ``D<ci>#<axis>`` space: the axis is 0 unless the array is a
    history of dof vectors (``D0#1``: the dofs of component 0 along axis 1)."""
    head, _, axis = space[1:].partition("#")
    return int(head), int(axis or 0)


def _layout(lm, space, value):
    """The array in a layout keyed by element (axis 0: the elements; the dofs of an element along the axis the
    dofs were on, for ``D``), or None for the spaces that need none."""
    if space.startswith("D"):
        ci, axis = _ci_axis(space)
        l2g = numpy.asarray(lm.u[ci].femSpace.dofMap.l2g)
        return numpy.moveaxis(numpy.take(value, l2g, axis=axis), axis, 0)
    return None


def _from_layout(lm, space, rows):
    """The inverse of ``_layout``: the dof array of component ``ci`` from its rows by element."""
    ci, axis = _ci_axis(space)
    l2g = numpy.asarray(lm.u[ci].femSpace.dofMap.l2g)
    rows = numpy.moveaxis(rows, 0, axis)
    shape = rows.shape[:axis] + (lm.u[ci].dof.shape[0],) + rows.shape[axis + 2:]
    dof = numpy.zeros(shape, dtype=rows.dtype)
    dof[(slice(None),) * axis + (l2g,)] = rows
    return dof


def classify(lm, states, hints_of):
    """({item key: space}, {item key: layout array}) for the states of a model's owners, or raises Ineligible.

    ``states`` is a list of ``(owner, state dict)``; ``hints_of(owner)`` the owner's declared spaces."""
    spaces, layouts = {}, {}
    nE = _mesh(lm).nElements_global
    for owner, st in states:
        hints = hints_of(owner) or {}
        for key, value in st.items():
            if not isinstance(value, numpy.ndarray):
                spaces["%s/s.%s" % (owner, key)] = "S"
                continue
            item = "%s/a.%s" % (owner, key)
            space = hints.get(key) or infer(lm, key, value)
            if space is None:
                raise Ineligible("%s: an array of shape %s that is not one row per element, per exterior face or per dof "
                                 "(or is more than one of these)" % (item, tuple(value.shape)))
            spaces[item] = space
            if space == "E" and value.shape[0] != nE:
                raise Ineligible("%s: declared one row per element, shape %s (%d elements)" % (item, tuple(value.shape), nE))
            if space == "X" and value.shape[0] != _mesh(lm).nExteriorElementBoundaries_global:
                raise Ineligible("%s: declared one row per exterior face, shape %s" % (item, tuple(value.shape)))
            if space == "U":
                dofs = _unknowns_to_dofs(lm, value)
                layouts[LAYOUT_PREFIX + item] = numpy.concatenate([d[numpy.asarray(l2g)] for d, (_, _, l2g)
                                                                    in zip(dofs, _dof_spaces(lm))], axis=1)
            elif space == "Qflat":
                if value.size % nE:
                    raise Ineligible("%s: %d values are not a whole number of rows per element" % (item, value.size))
            elif space.startswith("D"):
                ci, axis = _ci_axis(space)
                if value.ndim <= axis or value.shape[axis] != lm.u[ci].dof.shape[0]:
                    raise Ineligible("%s: declared dofs of component %s along axis %d, shape %s"
                                     % (item, ci, axis, tuple(value.shape)))
                layouts[LAYOUT_PREFIX + item] = _layout(lm, space, value)
    return spaces, layouts


def scalars_agree(spaces, states, comm):
    """Whether every rank holds the same scalars and ``S`` arrays (collective): the global ones are the same by
    construction, and a state that is not cannot be moved."""
    from mpi4py import MPI
    values = []
    for owner, st in states:
        for key, value in st.items():
            item = "%s/a.%s" % (owner, key) if isinstance(value, numpy.ndarray) else "%s/s.%s" % (owner, key)
            if spaces.get(item) == "S":
                values.append(numpy.asarray(value, dtype='d').ravel())
    flat = numpy.concatenate(values) if values else numpy.zeros(0)
    lo, hi = flat.copy(), flat.copy()
    comm.Allreduce(MPI.IN_PLACE, lo, op=MPI.MIN)
    comm.Allreduce(MPI.IN_PLACE, hi, op=MPI.MAX)
    return bool(numpy.all((lo == hi) | (numpy.isnan(lo) & numpy.isnan(hi))))


def _unknowns_to_dofs(lm, free):
    from proteus import cfemIntegrals
    out = []
    for ci in range(lm.coefficients.nc):
        dof = numpy.zeros(lm.u[ci].dof.shape, dtype=free.dtype)
        dc = lm.dirichletConditions[ci]
        cfemIntegrals.copyBetweenFreeUnknownsAndGlobalUnknowns(1, lm.offset[ci], lm.stride[ci],
                                                               dc.global2freeGlobal_global_dofs,
                                                               dc.global2freeGlobal_free_dofs, free, dof)
        out.append(dof)
    return out


def _dofs_to_unknowns(lm, dofs, template):
    from proteus import cfemIntegrals
    free = numpy.zeros(template.shape, dtype=template.dtype)
    for ci in range(lm.coefficients.nc):
        dc = lm.dirichletConditions[ci]
        cfemIntegrals.copyBetweenFreeUnknownsAndGlobalUnknowns(0, lm.offset[ci], lm.stride[ci],
                                                               dc.global2freeGlobal_global_dofs,
                                                               dc.global2freeGlobal_free_dofs, free, dofs[ci])
    return free


def header(lm, spaces):
    """The header items of this rank (see the module docstring)."""
    elements = input_elements(lm)
    return [("m1/elementInput", elements),
            ("m1/nOwned", numpy.array([_mesh(lm).nElements_owned], dtype='int64')),
            ("m1/exteriorKeys", exterior_keys(lm, elements)),
            ("m1/spaces", numpy.frombuffer(json.dumps(spaces, sort_keys=True).encode(), dtype='uint8'))]


def bounds(lm):
    """(2, 3) float64: the lower and upper corner of the box that holds this rank's nodes (overlap included)."""
    nodes = numpy.asarray(_mesh(lm).nodeArray, dtype='d').reshape(-1, 3)
    if not len(nodes):
        return numpy.array([[numpy.inf] * 3, [-numpy.inf] * 3])
    return numpy.stack([nodes.min(axis=0), nodes.max(axis=0)])


def refusal_item(reason):
    return ("m1/spaces", numpy.frombuffer(json.dumps({"refused": reason}).encode(), dtype='uint8'))


class _Rows(object):
    """The new rank's side of the assignment of old rows to new rows: rows keyed by element or by exterior face."""

    def __init__(self, keys):
        self.keys = numpy.asarray(keys)
        self.order = numpy.argsort(self.keys, kind="stable")
        self.sorted = self.keys[self.order]
        self.got = numpy.zeros(len(self.keys), dtype=bool)
        self.owner = numpy.zeros(len(self.keys), dtype=bool)

    def match(self, old_keys, old_owned):
        """(old rows, new rows, assign mask): which old rows name a row of this rank, and whether to write them (an old
        ghost row only when no row has been written yet, an owner's row always)."""
        pos = numpy.searchsorted(self.sorted, old_keys)
        pos[pos >= len(self.sorted)] = max(len(self.sorted) - 1, 0)
        hit = (len(self.sorted) > 0) & (self.sorted[pos] == old_keys) if len(self.sorted) else numpy.zeros(len(old_keys), bool)
        old = numpy.flatnonzero(hit)
        new = self.order[pos[old]]
        write = old_owned[old] | ~self.owner[new]
        return old, new, write


def redistribute(lm, n_old, read, spaces, free_template, elements_new, stats=None, boxes=None):
    """The state of this rank, ``{item key: array}`` for every item of ``spaces`` except the scalars (which are
    the same everywhere: the caller reads them from one old rank).

    ``read(r, keys)`` gives ``{key: array}`` of old rank ``r``'s records for those keys (``n_old`` ranks wrote them).
    The headers of every old rank are read, the arrays only of the old ranks that hold an element or a face of this
    rank. Raises Ineligible when an element of this rank is in no old rank (another mesh or numbering).

    ``boxes`` is the ``(n_old, 2, 3)`` array of the old ranks' boxes (``bounds``), or None for an archive written
    without them: the header of an old rank whose box does not meet this rank's is not read (a shared element's
    vertices are in both boxes), where None reads every header.

    ``stats``, a dict, receives what the read cost on this rank: ``headers`` (old ranks whose header was read),
    ``overlapping`` (old ranks whose arrays were read), ``t_headers`` and ``t_arrays`` (seconds in ``read``)."""
    stats = {} if stats is None else stats
    stats.update(headers=0, overlapping=0, t_headers=0.0, t_arrays=0.0)
    mesh = _mesh(lm)
    nE = mesh.nElements_global
    erows = _Rows(elements_new)
    keys_new = exterior_keys(lm, elements_new)
    xrows = _Rows(_face_codes(keys_new))
    out = {}
    layout_out = {}
    header = [k for k in HEADER if k != "m1/spaces"]
    moved = [(item, space) for item, space in spaces.items() if space != "S"]
    mine = bounds(lm)
    for r in range(n_old):
        if boxes is not None and (numpy.any(boxes[r, 1] < mine[0]) or numpy.any(boxes[r, 0] > mine[1])):
            continue
        t0 = time.time()
        old = read(r, header)
        stats["t_headers"] += time.time() - t0
        stats["headers"] += 1
        old_in = numpy.asarray(old["m1/elementInput"])
        n_owned = int(numpy.asarray(old["m1/nOwned"]).ravel()[0])
        old_owned = numpy.arange(len(old_in)) < n_owned
        xk = numpy.asarray(old["m1/exteriorKeys"]).reshape(-1, 3)
        e_old, e_new, e_write = erows.match(old_in, old_owned)
        if len(xk):
            x_old, x_new, x_write = xrows.match(_face_codes(xk), xk[:, 2].astype(bool))
        else:
            x_old = x_new = numpy.zeros(0, dtype='int64')
            x_write = numpy.zeros(0, dtype=bool)
        if not len(e_old) and not len(x_old):
            continue
        wanted = [(LAYOUT_PREFIX + item if (space.startswith("D") or space == "U") else item, item, space)
                  for item, space in moved]
        t0 = time.time()
        rows = read(r, [w[0] for w in wanted])
        stats["t_arrays"] += time.time() - t0
        stats["overlapping"] += 1
        for key, item, space in wanted:
            value = numpy.asarray(rows[key])
            target = layout_out if (space.startswith("D") or space == "U") else out
            if space in ("E", "Qflat", "U") or space.startswith("D"):
                if space == "Qflat":
                    value = value.reshape(len(old_in), -1)
                if item not in target:
                    target[item] = numpy.zeros((nE,) + value.shape[1:], dtype=value.dtype)
                target[item][e_new[e_write]] = value[e_old[e_write]]
            elif space == "X":
                if item not in target:
                    target[item] = numpy.zeros((len(xrows.keys),) + value.shape[1:], dtype=value.dtype)
                target[item][x_new[x_write]] = value[x_old[x_write]]
        # owner flags only after every item of this old rank was written with the old ones'
        erows.got[e_new] = True
        erows.owner[e_new[old_owned[e_old]]] = True
        if len(x_old):
            xrows.got[x_new] = True
            xrows.owner[x_new[xk[x_old, 2].astype(bool)]] = True
    if not erows.got.all():
        raise Ineligible("%d of this rank's %d elements are in no old rank (another mesh or numbering)"
                         % (int((~erows.got).sum()), nE))
    #a face the partition cut (flag -1) is exterior to this rank only: an old partition that did not cut it has no
    #exterior record there, and only its ghost element's residual reads the value, so it keeps what it was given
    cut = _cut_faces(lm)
    if not (xrows.got | cut).all():
        miss = ~(xrows.got | cut)
        mesh = _mesh(lm)
        eb = numpy.asarray(mesh.exteriorElementBoundariesArray[:mesh.nExteriorElementBoundaries_global])[miss]
        raise Ineligible("%d of this rank's %d boundary faces are in no old rank (another mesh or numbering); "
                         "their flags %s" % (int(miss.sum()), len(xrows.got),
                                             sorted(set(numpy.asarray(mesh.elementBoundaryMaterialTypes)[eb].tolist()))))
    # the dofs and the unknowns from their element-local layout
    for item, rows in layout_out.items():
        space = spaces[item]
        if space == "U":
            dofs, start = [], 0
            for ci, nd, l2g in _dof_spaces(lm):
                width = l2g.shape[1]
                dof = numpy.zeros((nd,) + rows.shape[2:], dtype=rows.dtype)
                dof[l2g] = rows[:, start:start + width]
                dofs.append(dof)
                start += width
            out[item] = _dofs_to_unknowns(lm, dofs, free_template)
        else:
            out[item] = _from_layout(lm, space, rows)
    for item, space in spaces.items():
        if space == "Qflat":
            out[item] = out[item].reshape(-1)
    return out
