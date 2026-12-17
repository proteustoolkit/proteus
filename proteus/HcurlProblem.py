"""``curl curl u + u = f`` on a box with the lowest-order Nedelec space ``n0``, solved from a ymf spec (C0 round 35).

The route from a spec to :class:`proteus.HcurlBoundary.HcurlTangentialTrace`: ``pro run SPEC.ymf`` hands a spec with an
``N1curl`` order 0 discretization to :func:`run_spec` (through :mod:`proteus.cli.hcurlrun`). The spec states

* the unknown (``rank: 1``) and the equation ``curl(curl(u)) + u = f`` (the one equation this solver reads), with ``f``
  a vector formula in ``x, y, z`` among the coefficients;
* the domain, a box ``Ω = [0, a] × [0, b] (× [0, c])``, and the boundary condition on the unknown, a ymf dirichlet
  condition ``component: tangential``, ``imposed: strong | weak`` (weak: ``penalty``, ``form: symmetric``), whose
  ``formula`` is the vector ``g`` with the trace ``g x n`` imposed (:func:`proteus.HcurlBoundary.from_condition`);
* the exact solution (``solution_paths.analytical``, ``u = (...)``), against which the L2 errors of u and curl u are
  measured;
* the discretization: ``finite_element.fields: {family: N1curl, order: 0}``, ``mesh: {cells: [...]}``.

The unit of the mesh sizes is cells per side. The system is assembled on the owned elements of the partition (one layer of
overlap) and solved with PETSc (MUMPS), on any number of ranks; the boundary dofs and their values are the same on
every number of ranks.
"""
import re

import numpy as np

from . import FemTools, HcurlBoundary, MeshTools, Quadrature

_EQUATION = re.compile(r"^\s*curl\(\s*curl\(\s*(\w+)\s*\)\s*\)\s*\+\s*(\w+)\s*=\s*(\w+)\b")
_INTERVAL = re.compile(r"\[\s*([^,\]]+?)\s*,\s*([^\]]+?)\s*\]")


class HcurlSpecError(ValueError):
    """A spec this solver does not read, with what to change."""


def _sympy():
    import sympy
    return sympy


def _parse(text, symbols):
    sp = _sympy()
    text = text.replace("π", "pi").replace("^", "**")
    ns = {s.name: s for s in symbols}
    ns.update(pi=sp.pi, sin=sp.sin, cos=sp.cos, exp=sp.exp, sqrt=sp.sqrt, tan=sp.tan, sinh=sp.sinh, cosh=sp.cosh,
              tanh=sp.tanh, log=sp.log)
    return sp.sympify(text, locals=ns)


def _vector(text, symbols, nd, what):
    """A sympy tuple of nd components from '(a, b)' (or 'u = (a, b)')."""
    sp = _sympy()
    text = text.split("=", 1)[1] if "=" in text and text.strip().split("=")[0].strip().isidentifier() else text
    value = _parse(text.strip(), symbols)
    if not isinstance(value, (tuple, sp.Tuple, list)) or len(value) != nd:
        raise HcurlSpecError("%s must be a vector of %d components, written (a, b%s)" % (what, nd, ", c" if nd == 3 else ""))
    return list(value)


def _lambdify(components, symbols, nd):
    sp = _sympy()
    fn = sp.lambdify(symbols, components, "numpy")
    return lambda p: np.stack(np.broadcast_arrays(*fn(*[p[..., i] for i in range(nd)])), axis=-1)


class Problem(object):
    """What the spec says, as callables of points (..., 3)."""

    def __init__(self, doc):
        sp = _sympy()
        model = doc["model"]
        sf = model["strong_form"]
        names = [u["name"] if isinstance(u, dict) else u for u in sf["unknowns"]]
        found = [m for m in (_EQUATION.match(e) for e in sf["equations"]) if m]
        if len(sf["equations"]) != 1 or not found:
            raise HcurlSpecError("the H(curl) solver reads one equation, written 'curl(curl(u)) + u = f in Ω'; got %r"
                                 % (sf["equations"],))
        self.unknown, mass, self.source = found[0].group(1), found[0].group(2), found[0].group(3)
        if mass != self.unknown or names != [self.unknown]:
            raise HcurlSpecError("the equation is curl(curl(u)) + u = f for the one unknown u")
        box = [(float(sp.sympify(a.replace("π", "pi"))), float(sp.sympify(b.replace("π", "pi"))))
               for a, b in _INTERVAL.findall(sf["domain"])]
        if len(box) not in (2, 3) or any(lo != 0.0 for lo, _ in box):
            raise HcurlSpecError("the domain is a box [0, a] × [0, b] (× [0, c]); got %r" % (sf["domain"],))
        self.lengths = [hi for _, hi in box]
        self.nd = nd = len(box)
        symbols = sp.symbols("x y z")[:nd]
        coeff = sf.get("coefficients", {})
        if self.source not in coeff:
            raise HcurlSpecError("coefficient %s (the right-hand side) is not given" % self.source)
        f = coeff[self.source]
        f = f["formula"] if isinstance(f, dict) and "formula" in f else f
        self.f = _lambdify(_vector(str(f), symbols, nd, "the right-hand side " + self.source), symbols, nd)
        exact = [a for a in doc["solution_paths"].get("analytical", [])]
        if not exact:
            raise HcurlSpecError("the spec has no solution_paths.analytical: the errors are measured against it")
        u = _vector(exact[0]["solution"]["formula"].strip().splitlines()[0], symbols, nd, "the exact solution")
        self.u = _lambdify(u, symbols, nd)
        if nd == 2:
            c = sp.diff(u[1], symbols[0]) - sp.diff(u[0], symbols[1])
            cfn = sp.lambdify(symbols, c, "numpy")
            self.curl = lambda p: np.broadcast_to(cfn(p[..., 0], p[..., 1]), p.shape[:-1])
        else:
            x, y, z = symbols
            c = [sp.diff(u[2], y) - sp.diff(u[1], z), sp.diff(u[0], z) - sp.diff(u[2], x), sp.diff(u[1], x) - sp.diff(u[0], y)]
            self.curl = _lambdify(c, symbols, 3)
        self.conditions = []
        regions = {r["name"]: r.get("where", "") for r in sf.get("boundary_regions", [])}
        for bc in sf.get("boundary_conditions", []):
            if bc["variable"] != self.unknown:
                raise HcurlSpecError("a condition on %s: the only unknown is %s" % (bc["variable"], self.unknown))
            if regions.get(bc["region"], "").replace(" ", "") not in ("∂Ω", "dOmega"):
                raise HcurlSpecError("region %s: only the whole boundary (where: ∂Ω) is read for H(curl)" % bc["region"])
            cond = {k: v for k, v in bc.items() if k != "region"}
            if "formula" in cond:
                g = _lambdify(_vector(cond.pop("formula"), symbols, nd, "the boundary data"), symbols, nd)
            else:
                raise HcurlSpecError("a tangential condition gives the vector g as a formula")
            self.conditions.append((cond, g))
        if not self.conditions:
            raise HcurlSpecError("no boundary condition on %s" % self.unknown)


def discretizations(doc):
    """[(name, cells)] of the spec's N1curl order 0 discretizations."""
    out = []
    for d in doc["solution_paths"]["discretizations"]:
        fe = (d.get("finite_element") or {}).get("fields") or {}
        if fe.get("family") == "N1curl":
            if int(fe.get("order", 0)) != 0:
                raise HcurlSpecError("%s: N1curl of order %s: only order 0 is implemented here" % (d["name"], fe.get("order")))
            out.append((d["name"], [int(c) for c in (d.get("mesh") or {}).get("cells", [])]))
    return out


def has_hcurl(doc):
    return any((d.get("finite_element") or {}).get("fields", {}).get("family") == "N1curl"
               for d in doc.get("solution_paths", {}).get("discretizations", []))


def _mesh(problem, cells):
    n = cells + 1
    if problem.nd == 2:
        m = MeshTools.TriangularMesh()
        m.generateTriangularMeshFromRectangularGrid(n, n, *problem.lengths)
    else:
        m = MeshTools.TetrahedralMesh()
        m.generateTetrahedralMeshFromRectangularGrid(n, n, n, *problem.lengths)
    m.partitionMesh(nLayersOfOverlap=1)
    return m


def _element_system(space, f, nd):
    """curl curl + mass element matrices and the element load vectors of f."""
    quad = Quadrature.SimplexGaussQuadrature(nd, 6)
    xi = np.array([q[:nd] for q in quad.points])
    w = np.array(quad.weights)
    J = space.elementJacobians()
    detJ = np.abs(np.linalg.det(J))
    phi = space.getVectorBasisValues(xi)
    curls = space.getBasisCurls()
    X = np.asarray(space.mesh.nodeArray)
    en = np.asarray(space.mesh.elementNodesArray)
    pts = np.zeros((J.shape[0], len(xi), 3))
    pts[..., :nd] = X[en[:, 0]][:, None, :nd] + np.einsum("eIi,qi->eqI", J, xi)
    M = np.einsum("q,e,eqid,eqjd->eij", w, detJ, phi, phi)
    K = (np.einsum("e,ei,ej->eij", detJ * w.sum(), curls, curls) if nd == 2
         else np.einsum("e,eik,ejk->eij", detJ * w.sum(), curls, curls))
    b = np.einsum("q,e,eqid,eqd->ei", w, detJ, phi, f(pts)[..., :nd])
    return K + M, b, xi, w, detJ, pts


def solve(problem, cells, comm=None):
    """Solve on ``cells`` cells per side: returns a record (errors, dof counts, the boundary dofs)."""
    from petsc4py import PETSc
    from mpi4py import MPI
    mesh = _mesh(problem, cells)
    sub, nd = mesh.subdomainMesh, problem.nd
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, "n0")
    dm = space.dofMap
    rank = PETSc.COMM_WORLD.getRank()
    nOwned, N = dm.nDOF_subdomain_owned, dm.nDOF_all_processes
    elemOff = np.asarray(mesh.elementOffsets_subdomain_owned)
    nOwnedElements = int(elemOff[rank + 1] - elemOff[rank])
    s2g = np.asarray(dm.subdomain2global)
    Ae, be, xi, w, detJ, pts = _element_system(space, problem.f, nd)
    A = PETSc.Mat().create(comm=PETSc.COMM_WORLD)
    A.setSizes(((nOwned, N), (nOwned, N)))
    A.setType("aij")
    A.setPreallocationNNZ((dm.max_dof_neighbors, dm.max_dof_neighbors))
    A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    A.setUp()
    b = A.createVecRight()
    gl = s2g[dm.l2g].astype(PETSc.IntType)
    for e in range(nOwnedElements):
        A.setValues(gl[e], gl[e], Ae[e], addv=PETSc.InsertMode.ADD_VALUES)
        b.setValues(gl[e], be[e], addv=PETSc.InsertMode.ADD_VALUES)
    strong = {}
    record = {"conditions": []}
    for condition, g in problem.conditions:
        bc, options = HcurlBoundary.from_condition(space, condition, owned_elements=nOwnedElements)
        record["conditions"].append(dict(options, type="tangential_trace", n_dofs=int(len(bc.dofs))))
        if options["imposed"] == "strong":
            strong.update(zip(bc.dofs.tolist(), bc.values(g).tolist()))
        else:
            B, bn = bc.nitsche(g, penalty=options["penalty"])
            B = B.tocsr()
            for r in np.unique(np.repeat(np.arange(B.shape[0]), np.diff(B.indptr))):
                cols = B.indices[B.indptr[r]:B.indptr[r + 1]]
                A.setValues([int(s2g[r])], s2g[cols].astype(PETSc.IntType), B.data[B.indptr[r]:B.indptr[r + 1]],
                            addv=PETSc.InsertMode.ADD_VALUES)
            nz = np.nonzero(bn)[0]
            b.setValues(s2g[nz].astype(PETSc.IntType), bn[nz], addv=PETSc.InsertMode.ADD_VALUES)
    A.assemble()
    b.assemble()
    xv = A.createVecLeft()
    xv.set(0.0)
    mine = sorted(d for d in strong if d < nOwned)
    if mine:
        xv.setValues(s2g[mine].astype(PETSc.IntType), [strong[d] for d in mine], addv=PETSc.InsertMode.INSERT_VALUES)
    xv.assemble()
    rows = s2g[mine].astype(PETSc.IntType) if mine else np.zeros(0, dtype=PETSc.IntType)
    A.zeroRowsColumns(rows, 1.0, xv, b)
    ksp = PETSc.KSP().create(PETSc.COMM_WORLD)
    ksp.setOperators(A)
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("lu")
    pc.setFactorSolverType("mumps" if PETSc.COMM_WORLD.getSize() > 1 else "petsc")
    ksp.solve(b, xv)
    sc, seq = PETSc.Scatter.toAll(xv)
    sc.scatter(xv, seq, addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
    xl = seq.getArray().copy()[s2g]
    uh = space.evaluate(xl, xi)
    ch = space.curl(xl)
    eu = np.einsum("q,e,eqd->e", w, detJ, (uh - problem.u(pts)[..., :nd]) ** 2)
    if nd == 2:
        ec = np.einsum("q,e,eq->e", w, detJ, (ch[:, None] - problem.curl(pts)) ** 2)
    else:
        ec = np.einsum("q,e,eqk->e", w, detJ, (ch[:, None, :] - problem.curl(pts)) ** 2)
    eu = MPI.COMM_WORLD.allreduce(float(eu[:nOwnedElements].sum()))
    ec = MPI.COMM_WORLD.allreduce(float(ec[:nOwnedElements].sum()))
    # the trace dofs of the whole boundary as (global dof, value), gathered from the owners
    trace = {int(s2g[d]): float(v) for d, v in strong.items() if d < nOwned}
    gathered = {}
    for part in MPI.COMM_WORLD.allgather(trace):
        gathered.update(part)
    record.update(cells=cells, n_dofs=int(N), l2_error_u=eu ** 0.5, l2_error_curl_u=ec ** 0.5,
                  ranks=int(PETSc.COMM_WORLD.getSize()),
                  owned_elements_per_rank=[int(c) for c in MPI.COMM_WORLD.allgather(nOwnedElements)], boundary_dofs={str(k): gathered[k] for k in sorted(gathered)})
    if not gathered:       # a weak condition: the boundary dofs are the solution's own trace
        from . import HcurlBoundary as HB
        bc = HB.HcurlTangentialTrace(space, owned_elements=nOwnedElements)
        own = {int(s2g[d]): float(xl[d]) for d in bc.dofs if d < nOwned}
        for part in MPI.COMM_WORLD.allgather(own):
            gathered.update(part)
        record["boundary_dofs"] = {str(k): gathered[k] for k in sorted(gathered)}
        record["boundary_dofs_are"] = "the solution's trace dofs"
    A.destroy()
    b.destroy()
    xv.destroy()
    ksp.destroy()
    return record


def rates(records):
    out = []
    for a, b in zip(records[:-1], records[1:]):
        r = np.log(b["cells"] / a["cells"])
        out.append({"cells": [a["cells"], b["cells"]],
                    "rate_u": float(np.log(a["l2_error_u"] / b["l2_error_u"]) / r),
                    "rate_curl_u": float(np.log(a["l2_error_curl_u"] / b["l2_error_curl_u"]) / r)})
    return out


def run_spec(doc, cells=None):
    """{discretization name: {"outputs": [records], "rates": [...], "weak_form": ...}} for every N1curl discretization
   ."""
    problem = Problem(doc)
    result = {}
    for name, meshes in discretizations(doc):
        sizes = cells or meshes
        if not sizes:
            raise HcurlSpecError("%s: no mesh.cells" % name)
        records = [solve(problem, c) for c in sizes]
        result[name] = {"outputs": records, "rates": rates(records),
                        "weak_form": weak_form(problem, doc, name)}
    return result


def weak_form(problem, doc, name):
    """The weak form solved for discretization ``name``, in the shape of ``proteus.cli.weak.weak_form`` (the
    ``discrete_to_weak`` record of ``pro run``'s other outputs): H(curl) trial and test space, the bilinear and linear
    lines, the boundary terms of each condition (strong elimination, or the symmetric Nitsche terms of
    :meth:`proteus.HcurlBoundary.HcurlTangentialTrace.nitsche`), and ``input_weak_form`` when the spec names the
    ``from_weak_form`` it used."""
    from ymf import closure
    u = problem.unknown
    bilinear = ["a(%s,v) = ∫Ω curl %s · curl v + %s · v dx" % (u, u, u)]
    linear = ["l(v) = ∫Ω %s · v dx" % problem.source]
    texts = []
    for condition, _ in problem.conditions:
        options = HcurlBoundary.check_condition(condition)
        if options["imposed"] == "strong":
            texts.append("%s × n = g × n on ∂Ω imposed strongly: the dofs of the boundary edges are the circulations of g "
                         "(rows and columns eliminated)." % u)
        else:
            bilinear.append("- ∫∂Ω curl %s · (v × n) ds - ∫∂Ω curl v · (%s × n) ds + (%g/h) ∑edges ∮(%s) ∮(v) (edge circulations)"
                            % (u, u, options["penalty"], u))
            linear.append("- ∫∂Ω curl v · (g × n) ds + (%g/h) ∑edges ∮(g) ∮(v)" % options["penalty"])
            texts.append("%s × n = g × n on ∂Ω imposed weakly (symmetric Nitsche, penalty %g/h, data g in the trace space)."
                         % (u, options["penalty"]))
    entry = next((d for d in doc["solution_paths"]["discretizations"] if d["name"] == name), {})
    record = {"weak_form": {
        "label": "hcurl_curl_curl",
        "provenance": "proteus_derived",
        "derivation": ("curl curl %s + %s = f multiplied by a test function v of the lowest-order Nedelec space N1curl order 0 "
                       "and integrated over Ω, curl curl by parts (written by proteus.HcurlProblem from what it solves)."
                       % (u, u)),
        "solution_spaces": {"trial": "H(curl) (N1curl, order 0)", "test": "H(curl) (N1curl, order 0)"},
        "bilinear": "\n".join(bilinear),
        "linear": "\n".join(linear),
        "boundary_conditions": " ".join(texts),
        "stabilization_method": "none"}}
    given = closure.used_weak_form(doc, entry)
    if given is not None:
        record["input_weak_form"] = str(given["label"])
    return record
