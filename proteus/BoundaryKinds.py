"""
How a boundary condition is imposed, per face: ``strong``, ``weak`` or ``none`` (C12).

Until now the choice was made per numerical-flux class (``NF_base.useWeakDirichletConditions``,
``useStrongDirichletConstraints``) and per model (``forceStrongConditions``): every Dirichlet face of a
problem was imposed the same way. A face can now say how it is imposed:

* ``strong`` -- the degrees of freedom on the face are set to the data (their rows are replaced by
  ``u = g``, or eliminated by a flux class that eliminates them). The numerical flux adds **no** weak term
  on the face: a strong face never also gets the Nitsche terms (that would impose the condition twice).
* ``weak`` -- the data enters the boundary flux (Nitsche, upwind inflow value); the degrees of freedom stay
  unknowns.
* ``none`` -- a declared open face: no value, no flux datum. The face carries what the flux class does for a
  face with no condition: the upwinded advective outflow, a natural (zero) diffusive flux. This is what
  ``fluxBoundaryConditions[ci] == 'outFlow'`` meant for every undeclared face of a component; ``none``
  says it for one face.

A boundary-condition setter ``getDirichletConditions(x, flag)`` returns ``None`` (no condition), or a function
``g(x, t)``. To give the face a kind, return the function through :func:`strong`, :func:`weak` or
:data:`OPEN`, and register the setter with :func:`declare`::

    from proteus import BoundaryKinds as bk

    def u_dirichlet(x, flag):
        if flag == left:
            return bk.strong(lambda x, t: 1.0)
        if flag == bottom:
            return bk.weak(lambda x, t: 0.0)
        if flag == outlet:
            return bk.OPEN

    dirichletConditions = {0: bk.declare(u_dirichlet)}

**Defaults, which keep every existing result.** A setter that is not declared behaves exactly as before: the
kind of each of its faces is the kind of the flux class (``weak`` under a weak class, ``strong`` under
``StrongDirichlet``). Inside a declared setter a bare ``g`` (no wrapper) gets the same default, so a Dirichlet
callable under a weak class stays weak. Only the faces that name a kind change.

Nothing here is read for an undeclared setter, and a model that does not implement per-face kinds refuses a declared
setter (``supportsBoundaryKinds``) instead of ignoring it.
"""

STRONG = 'strong'
WEAK = 'weak'
NONE = 'none'
KINDS = (STRONG, WEAK, NONE)


class _Imposed(object):
    """A boundary function ``g(x, t)`` together with how the face imposes it."""
    __slots__ = ('g', 'kind')

    def __init__(self, g, kind):
        if kind not in (STRONG, WEAK):
            raise ValueError("a boundary function is imposed 'strong' or 'weak', not %r" % (kind,))
        if not callable(g):
            raise TypeError("a boundary function must be callable: g(x, t); got %r" % (g,))
        self.g = g
        self.kind = kind

    def __call__(self, x, t):
        return self.g(x, t)

    def __repr__(self):
        return "BoundaryKinds.%s(%r)" % (self.kind, self.g)


class _Open(object):
    """The declared open face (kind ``none``). It has no value: calling it is an error, so a consumer that
    forgot to read the kind fails loudly instead of imposing 0."""
    kind = NONE
    __slots__ = ()

    def __call__(self, x, t):
        raise TypeError("a face declared 'none' (BoundaryKinds.OPEN) has no boundary value; a consumer of "
                        "boundary conditions must read BoundaryKinds.kind_of before calling the function")

    def __repr__(self):
        return "BoundaryKinds.OPEN"


OPEN = _Open()


def strong(g):
    """``g`` imposed strongly on the faces that return it."""
    return _Imposed(g, STRONG)


def weak(g):
    """``g`` imposed weakly (through the numerical flux) on the faces that return it."""
    return _Imposed(g, WEAK)


def kind_of(g, default):
    """The kind of what a setter returned: ``strong``/``weak``/``none``, or ``default`` for a bare function.
    ``g`` is not ``None`` (a setter that returned ``None`` has no condition on the face)."""
    return getattr(g, 'kind', default)


class KindedSetter(object):
    """A boundary-condition setter ``(x, flag) -> g | None`` whose faces may carry a kind (:func:`declare`)."""
    declaresBoundaryKinds = True

    def __init__(self, setter):
        if isinstance(setter, KindedSetter):
            setter = setter.setter
        self.setter = setter

    def __call__(self, *args):
        return self.setter(*args)

    def __repr__(self):
        return "BoundaryKinds.declare(%r)" % (self.setter,)


def declare(setter):
    """Mark ``setter`` as one whose faces may name their kind (see the module docstring). Idempotent."""
    return KindedSetter(setter)


def refuseForceStrongFlag(modelName, value):
    """The ``forceStrongConditions`` argument of a level-set model's ``Coefficients`` (VOF, VOF3P, CLSVOF) switched the
    force-strong path on, until that path was switched off in the model (its ``LevelModel`` set the attribute ``False``
    unconditionally): ``True`` was silently the weak run. A truthy value is refused now, with the way to the strong rows
    that works (a declared setter, :func:`declare` with :func:`strong` faces); ``False``/``0``/``None`` is what every
    deck that named it ever got, and still passes."""
    if value:
        raise ValueError("%s.Coefficients(forceStrongConditions=%r): the flag has had no effect (the weak run was taken) since the "
                         "force-strong path was switched off. Declare the strong faces in the boundary setter instead: "
                         "proteus.BoundaryKinds.declare(...) with BoundaryKinds.strong(g) on those faces (and BoundaryKinds.OPEN "
                         "or a bare function elsewhere)" % (modelName, value))


def declaresKinds(setter):
    """Whether ``setter`` was passed through :func:`declare`."""
    return bool(getattr(setter, 'declaresBoundaryKinds', False))


def split(gReturn):
    """The ``(g, gFlag)`` of a setter's return, as the code that reads setters has always done: a bare ``g`` is
    ``(g, 1)``; a ``(g, gFlag)`` tuple keeps its flag (``gFlag`` 2 marks the nonlinear/Darcy kinds)."""
    try:
        return gReturn[0], gReturn[1]
    except TypeError:
        return gReturn, 1


def kernelIsDOFBoundary(model, ci):
    """``isDOFBoundary`` of component ``ci`` for a kernel that has no force-strong flag: the weak faces AND the strong ones.

    A strong face has ``isDOFBoundary`` 0 in the flux class (it must not get the weak term in the flux's own arrays), but
    the kernel keeps imposing its datum in the boundary flux there (an upwinded inflow value, a Dirichlet value), as a
    model that forces its Dirichlet dofs always did: the rows of the dofs are replaced in python, so the weak terms of the
    face only reach rows that are replaced. A face declared open has neither. Without a strong point this is the flux
    class's own array (nothing changes for a problem that declares no kinds)."""
    nf = model.numericalFlux
    strong = getattr(nf, 'isStrongBoundary', {}).get(ci)
    if strong is None or not strong.any():
        return nf.isDOFBoundary[ci]
    import numpy
    cache = model.__dict__.setdefault('_kernelIsDOFBoundary', {})
    if ci not in cache or cache[ci].shape != strong.shape:
        cache[ci] = numpy.zeros(strong.shape, 'i')
    numpy.maximum(nf.isDOFBoundary[ci], strong, out=cache[ci])
    return cache[ci]


def handBackKernelFlips(model, ci, faces):
    """Give the flux class what the kernel flipped in ``isDOFBoundary`` of component ``ci`` on ``faces``.

    Richards' kernel decides a seepage face at every residual evaluation and records it by writing ``isDOFBoundary`` in place
    (1: the face has outflow and holds psi = 0, 0: it is closed); the Jacobian and the other readers of
    ``numericalFlux.isDOFBoundary`` use that array. With a declared strong face :func:`kernelIsDOFBoundary` hands the kernel a
    cached union (weak or strong), so the flip lands in the cache and the next evaluation of the union (the Jacobian's) starts
    again from the flux class's array: the Jacobian then differs from the residual's seepage state. This copies the cache back
    to the flux class's array on ``faces`` (a boolean per exterior face; a strong point keeps its 0 there: it holds its datum
    already). Without a cache (no strong face) the kernel wrote the flux class's own array, and nothing is done."""
    cache = model.__dict__.get('_kernelIsDOFBoundary', {}).get(ci)
    if cache is None:
        return
    import numpy
    nf = model.numericalFlux
    sel = numpy.broadcast_to(numpy.asarray(faces, bool)[:, None], cache.shape) & (nf.isStrongBoundary[ci] == 0)
    nf.isDOFBoundary[ci][sel] = cache[sel]


def strongRowsFromDeclared(model, setterDict, components, refuseLegacyFlag=None):
    """The rows a model with declared setters replaces: ``{cj: DOFBoundaryConditions}`` for the declared components of
    ``setterDict`` among ``components`` (collected from the faces that say ``strong`` only, decided by the declaration
    so that the parallel authority of a shared dof is collective), and ``{}`` when no setter is declared. A
    component that is not declared gets a weak (empty) one, as the kinds of the others say nothing about it.

    ``refuseLegacyFlag`` is the name of a legacy all-faces flag that is set (a string, for the message) or ``None``:
    a declared setter says per face which faces are strong, so the two together are refused."""
    from proteus.FemTools import DOFBoundaryConditions
    declared = {cj: declaresKinds(setterDict.get(cj)) for cj in components}
    if not any(declared.values()):
        return {}
    if refuseLegacyFlag:
        raise ValueError("%s makes every Dirichlet face strong; a setter that declares per-face kinds "
                         "(BoundaryKinds.declare) says which faces are strong itself: drop %s" % (refuseLegacyFlag, refuseLegacyFlag))
    rows = {}
    for cj in components:
        fs = model.u[cj].femSpace
        if declared[cj]:
            rows[cj] = DOFBoundaryConditions(fs, setterDict[cj], weakDirichletConditions=False, strongFacesOnly=True)
        else:
            rows[cj] = DOFBoundaryConditions(fs, None, weakDirichletConditions=True)
    return rows


def strongOnlyRows(model, setterDict, components, kernelName, weakKernel=False):
    """:func:`strongRowsFromDeclared` for a model whose kernel has no weak Dirichlet term at all (the shallow water
    kernels: edge based, they never read ``isDOFBoundary`` nor the boundary data, so a Dirichlet condition has only ever been
    imposed by replacing the rows of its dofs). ``None`` when no component's setter is declared (the model's legacy path
    stands: every Dirichlet face strong through ``forceStrongConditions``).

    A declared setter must declare every component (an undeclared one would silently lose its legacy strong faces), and none
    of its faces may be weak, a bare function included (the kernel would ignore it): say ``strong(g)`` or ``OPEN``. Both
    refusals are collective (the weak points are summed over the ranks), so a rank without a weak face does not go on
    to hang the others in a collective call.

    ``weakKernel=True`` (a kernel with a weak ghost-state flux, SW2DCV): the weak faces are not refused; only the declared
    strong faces give rows, and the kernel reads the weak ones from ``numericalFlux.isDOFBoundary``."""
    declared = {cj: declaresKinds(setterDict.get(cj)) for cj in components}
    if not any(declared.values()):
        return None
    if not all(declared.values()):
        raise ValueError("%s: component(s) %s declare per-face boundary kinds and %s do not; declare them all (an undeclared "
                         "component would lose its strong Dirichlet faces)" % (
                             kernelName, [cj for cj in components if declared[cj]], [cj for cj in components if not declared[cj]]))
    nf = getattr(model, 'numericalFlux', None)
    if nf is None:
        raise ValueError("%s: declared boundary kinds need a numerical flux (they are read from it)" % kernelName)
    from proteus import Comm
    import numpy
    if weakKernel:
        return strongRowsFromDeclared(model, setterDict, components)
    nWeak = Comm.get().globalSum(sum(int(numpy.count_nonzero(nf.isDOFBoundary[cj])) for cj in components))
    if nWeak:
        raise ValueError("%s has no weak Dirichlet term (its kernel never reads isDOFBoundary: a weak face would be ignored); "
                         "%d face points are weak, a bare function in a declared setter included: declare them "
                         "BoundaryKinds.strong(g) or BoundaryKinds.OPEN" % (kernelName, int(nWeak)))
    return strongRowsFromDeclared(model, setterDict, components)


def weakFaceNodes(model):
    """The nodes of the faces a declared setter marks ``weak``, per component, for a nodal kernel (P1: the dofs are the nodes).

    Returns ``(weak, gOf)``: ``weak[ci]`` a boolean per local node (on a weak face of component ``ci`` and not on a strong one:
    the rows of a strong face are replaced, whatever the other faces at the node say), ``gOf[ci]`` the datum ``g(x, t)`` by node.
    Read from the flux class (``isDOFBoundary`` is set by the weak faces only, ``DOFBoundaryConditionsDictList`` holds their
    functions); a node on two weak faces takes the function of the last. Owned nodes are right, ghosts are taken from their
    owners by the caller."""
    import numpy
    nf = model.numericalFlux
    nc = model.nc
    faces = model.mesh.exteriorElementBoundariesArray
    faceNodes = model.mesh.elementBoundaryNodesArray[faces]
    nNodes = model.u[0].dof.shape[0]
    weak = numpy.zeros((nc, nNodes), bool)
    gOf = [dict() for _ in range(nc)]
    for ci in range(nc):
        for ebNE in numpy.nonzero(nf.isDOFBoundary[ci].any(axis=1))[0]:
            k = int(numpy.nonzero(nf.isDOFBoundary[ci][ebNE])[0][0])
            g = nf.DOFBoundaryConditionsDictList[ci][(ebNE, k)]
            for n in faceNodes[ebNE]:
                weak[ci, n] = True
                gOf[ci][int(n)] = g
    strong = numpy.zeros(nNodes, bool)
    for rows in model.dirichletConditionsForceDOF.values():
        strong[list(rows.DOFBoundaryConditionsDict.keys())] = True
    weak[:, strong] = False
    return weak, gOf
