"""
Tangential-trace boundary conditions for the lowest-order Nedelec space ``n0`` (C0 round 30).

The H(curl) analogue of a Dirichlet condition fixes the tangential trace ``u x n = g x n`` on a part of the
boundary. On :class:`proteus.FemTools.Hcurl_AffineOnSimplex` the trace of ``u`` on a boundary edge is its one dof,
so the condition has two forms, both implemented by :class:`HcurlTangentialTrace` (it consumes the space, its dof map
and its basis read-only):

* **strong**: the dofs of the boundary edges are the circulations of ``g`` along them (a 5-point Gauss rule, the one
  of ``interpolate``), :meth:`HcurlTangentialTrace.values` / :meth:`dirichlet` / :meth:`eliminate`.
  Only the tangential part of ``g`` matters; ``g`` may be a field defined near the boundary only.
* **weak** (Nitsche) for ``curl curl u + u = f``: :meth:`nitsche` returns the boundary terms to add to the stiffness
  matrix and the load vector,

      B(u,v) = a(u,v) - <curl u, v x n> - <curl v, u x n> + (gamma/h) <u x n, v x n>
      L(v)   = (f,v)  - <curl v, g x n> + (gamma/h) <g x n, v x n>

  (the data g x n taken as its interpolant in the trace space by default, and the penalty on the edge circulations:
  see :meth:`nitsche`)

  consistent with the strong form (``a(u,v) = (f,v) + <curl u, v x n>`` for the exact ``u``) and symmetric.

Boundary edges are the edges of the exterior faces (in 2D the exterior element boundary itself, in 3D its three
edges), optionally only those whose boundary flag (``elementBoundaryMaterialTypes``) is in ``flags``. The rank
interface flag (negative) is never a physical boundary.
"""
import numpy as np

from . import HcurlSpaces, Quadrature


def _cross3(a, b):
    return np.cross(a, b)


class HcurlTangentialTrace(object):
    """The tangential-trace condition on the exterior faces of ``space`` (an ``Hcurl_AffineOnSimplex``).

    ``flags``: boundary flags (``mesh.elementBoundaryMaterialTypes``) of the faces it applies to, or None for every
    physical exterior face. ``owned_elements``: only the first this many elements of the subdomain contribute faces to
    the weak (Nitsche) terms, so that a face is assembled once across ranks (the strong condition's :attr:`dofs` are
    those of every element of the subdomain, owned or not).
    """

    def __init__(self, space, flags=None, owned_elements=None):
        self.space = space
        self.nd = nd = space.nSpace_global
        mesh = space.mesh
        self.mesh = mesh
        dm = space.dofMap
        lfs = space.referenceFiniteElement.localFunctionSpace.space
        self.edges = lfs.edges
        ext = np.asarray(mesh.exteriorElementBoundariesArray, dtype=int)
        types = getattr(mesh, "elementBoundaryMaterialTypes", None)
        if types is not None and len(np.asarray(types)) > 0:
            t = np.asarray(types)[ext]
            keep = t >= 0
            if flags is not None:
                keep &= np.isin(t, np.atleast_1d(flags))
            ext = ext[keep]
        elif flags is not None:
            raise ValueError("HcurlTangentialTrace: the mesh has no boundary flags")
        self.faces = ext
        self.owned_elements = owned_elements
        self.elements = np.asarray(mesh.elementBoundaryElementsArray, dtype=int)[ext, 0]
        self.localFaces = np.asarray(mesh.elementBoundaryLocalElementBoundariesArray, dtype=int)[ext, 0]
        # the edge (local index k) of the element belongs to face i when it avoids the vertex i
        pairs = {}
        for eN, i in zip(self.elements, self.localFaces):
            for k, (a, b) in enumerate(self.edges):
                if a != i and b != i:
                    pairs[(int(eN), k)] = int(dm.l2g[eN, k])
        self.edgeOfElement = pairs
        dofs = {}
        for (eN, k), d in pairs.items():
            dofs.setdefault(d, (eN, k))
        self.dofs = np.array(sorted(dofs), dtype=int)
        self._edgeSource = dofs

    # --- strong -----------------------------------------------------------------------------------------------
    def values(self, g):
        """Circulation of the vector field ``g(x)`` (x: (n,3) points, returns (n,>=nd)) along every boundary edge,
        along the global tangent: the values of :attr:`dofs`."""
        space, dm = self.space, self.space.dofMap
        X = np.asarray(self.mesh.nodeArray)
        en = np.asarray(self.mesh.elementNodesArray)
        s, w = HcurlSpaces.edge_rule()
        out = np.zeros(len(self.dofs))
        for j, d in enumerate(self.dofs):
            eN, k = self._edgeSource[d]
            a, b = self.edges[k]
            p0, p1 = X[en[eN, a]], X[en[eN, b]]
            pts = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
            gv = np.asarray(g(pts), dtype=float)[..., :self.nd]
            out[j] = dm.sign[eN, k] * np.dot(w, gv @ dm.elementTangents[eN, k, :self.nd])
        return out

    def dirichlet(self, g):
        """{dof: value} of the strong condition (the form of proteus' DOF boundary conditions)."""
        return dict(zip(self.dofs.tolist(), self.values(g).tolist()))

    def eliminate(self, A, rhs, g):
        """Impose the strong condition on a scipy sparse system ``A u = rhs``: returns (A, rhs, dof), where the
        rows and columns of the boundary dofs are replaced by the identity and ``dof`` holds their values (zero
        elsewhere): solve with the returned system and the result carries the trace."""
        import scipy.sparse as sparse
        n = A.shape[0]
        fixed = np.zeros(n, dtype=bool)
        fixed[self.dofs] = True
        gd = np.zeros(n)
        gd[self.dofs] = self.values(g)
        free = ~fixed
        b = np.asarray(rhs, dtype=float) - A @ gd
        b[fixed] = gd[fixed]
        P = sparse.diags(free.astype(float))
        A2 = (P @ A @ P + sparse.diags(fixed.astype(float))).tocsr()
        return A2, b, gd

    def _circulation(self, g, eN, k):
        """Circulation of g along local edge k of element eN, along the global tangent (a dof value)."""
        dm = self.space.dofMap
        X = np.asarray(self.mesh.nodeArray)
        en = np.asarray(self.mesh.elementNodesArray)
        s, w = HcurlSpaces.edge_rule()
        a, b = self.edges[k]
        p0, p1 = X[en[eN, a]], X[en[eN, b]]
        pts = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
        gv = np.asarray(g(pts), dtype=float)[..., :self.nd]
        return dm.sign[eN, k] * np.dot(w, gv @ dm.elementTangents[eN, k, :self.nd])

    # --- weak (Nitsche) --------------------------------------------------------------------------------------
    def _faceRule(self):
        nd = self.nd
        if nd == 2:
            x, w = np.polynomial.legendre.leggauss(3)
            return (x + 1.0) / 2.0, w / 2.0, 1
        quad = Quadrature.SimplexGaussQuadrature(2, 4)
        pts = np.array([q[:2] for q in quad.points])
        return pts, np.array(quad.weights) * 2.0, 2         # weights summing to 1 on the face

    def _trace(self, w, n):
        """w x n of vectors (.., nd) padded to 3D (2D: the z component, a scalar)."""
        nd = self.nd
        w3 = np.zeros(w.shape[:-1] + (3,))
        w3[..., :nd] = w
        n3 = np.zeros(n.shape[:-1] + (3,))
        n3[..., :nd] = n
        c = _cross3(w3, n3)
        return c[..., 2] if nd == 2 else c

    def nitsche(self, g, penalty=1000.0, norm="edge", data="interpolant"):
        """Weak (Nitsche) tangential trace for ``curl curl u + u = f``: returns (B, b) with ``B`` a scipy sparse
        matrix (add to the stiffness) and ``b`` the vector (add to the load). ``g(x)`` is the field whose trace
        ``g x n`` is imposed; ``penalty`` is gamma (the term is gamma/h, h the face diameter).

        ``norm`` is how the trace mismatch is penalized: ``"face"`` the L2 norm of ``u x n - g x n`` on the faces
        (the standard Nitsche term; its limit is the L2 projection of the data on the trace space, which does not
        commute with the surface curl: in 3D the error of curl u is then suboptimal, rate 0.8 at 3..17 cells per
        side), ``"edge"`` (default) the same weight on the edge circulations, ``(u - g)`` taken as the dof
        difference, whose limit is the strong condition (rate 1 for u and curl u).

        ``data`` is what the symmetrizing term ``<curl v, g x n>`` and the penalty see: ``"interpolant"`` (default)
        the data in the trace space (the interpolant of g, the strong condition's values), ``"exact"`` the pointwise
        ``g x n``. With the exact trace the penalty's limit and the consistency term disagree by the trace
        interpolation error, and in 3D the error of curl u converges at rate 0.8 (u: 1); with the interpolant both
        converge at rate 1 (3..17 cells per side, gamma = 1000), and the solution is the strong one's to the penalty."""
        import scipy.sparse as sparse
        nd, space, dm = self.nd, self.space, self.space.dofMap
        X = np.asarray(self.mesh.nodeArray)
        en = np.asarray(self.mesh.elementNodesArray)
        s, w, fd = self._faceRule()
        curls = space.getBasisCurls()
        rows, cols, vals = [], [], []
        b = np.zeros(dm.nDOF)
        gdof = np.zeros(dm.nDOF)
        gdof[self.dofs] = self.values(g)
        for i in range(nd + 1):
            ok = self.localFaces == i
            if self.owned_elements is not None:
                ok = ok & (self.elements < self.owned_elements)
            sel = np.where(ok)[0]
            if len(sel) == 0:
                continue
            eNs = self.elements[sel]
            others = [v for v in range(nd + 1) if v != i]
            # barycentric combinations of the face's vertices -> reference point and physical point
            if fd == 1:
                lam = np.stack([1.0 - s, s], axis=1)                  # (nq,2)
            else:
                lam = np.stack([1.0 - s[:, 0] - s[:, 1], s[:, 0], s[:, 1]], axis=1)
            verts = np.zeros((nd + 1, nd))
            verts[1:] = np.eye(nd)
            xi = lam @ verts[others]                                  # (nq,nd)
            phi = space.getVectorBasisValues(xi)[eNs]                 # (ne,nq,dim,nd)
            P = np.stack([X[en[eNs, v]][:, :nd] for v in others], axis=1)      # (ne,nd,nd) face vertices
            pts = np.einsum("qv,evd->eqd", lam, P)
            opp = X[en[eNs, i]][:, :nd]
            if nd == 2:
                t = P[:, 1] - P[:, 0]
                area = np.linalg.norm(t, axis=1)
                n = np.stack([t[:, 1], -t[:, 0]], axis=1) / area[:, None]
            else:
                c = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
                nrm = np.linalg.norm(c, axis=1)
                n = c / nrm[:, None]
                area = 0.5 * nrm
            flip = np.einsum("ed,ed->e", n, P[:, 0] - opp) < 0
            n = np.where(flip[:, None], -n, n)
            h = np.sqrt(area) if nd == 3 else area                    # face size
            nq = len(w)
            nrep = np.broadcast_to(n[:, None, :], (len(eNs), nq, nd))
            Tphi = self._trace(phi, nrep[:, :, None, :])              # (ne,nq,dim[,3]) trace v x n
            pts3 = np.zeros((len(eNs), nq, 3))
            pts3[..., :nd] = pts
            if data == "interpolant":
                gv = np.einsum("eqid,ei->eqd", phi, gdof[dm.l2g[eNs]])    # the data in the trace space itself
            else:
                gv = np.asarray(g(pts3.reshape(-1, 3)), dtype=float).reshape(len(eNs), nq, -1)[..., :nd]
            Tg = self._trace(gv, nrep)
            cu = curls[eNs]                                           # (ne,dim) or (ne,dim,3)
            wq = w[None, :] * area[:, None]                           # (ne,nq)
            pen = penalty / h
            if norm == "edge":
                pen = pen * 0.0
            if nd == 2:
                # -<curl u, v x n> - <curl v, u x n>: curl is a scalar, the trace a scalar
                C = np.einsum("eq,ei,eqj->eij", wq, cu, Tphi)         # <curl phi_i, T phi_j>
                Mt = np.einsum("eq,eqi,eqj->eij", wq * pen[:, None], Tphi, Tphi)
                loc = -(C + C.transpose(0, 2, 1)) + Mt
                bl = -np.einsum("eq,ei,eq->ei", wq, cu, Tg) + np.einsum("eq,eqi,eq->ei", wq * pen[:, None], Tphi, Tg)
            else:
                C = np.einsum("eq,eik,eqjk->eij", wq, cu, Tphi)
                Mt = np.einsum("eq,eqik,eqjk->eij", wq * pen[:, None], Tphi, Tphi)
                loc = -(C + C.transpose(0, 2, 1)) + Mt
                bl = -np.einsum("eq,eik,eqk->ei", wq, cu, Tg) + np.einsum("eq,eqik,eqk->ei", wq * pen[:, None], Tphi, Tg)
            l2g = dm.l2g[eNs]
            if norm == "edge":
                # per (face, edge of the face): (gamma/h) (face measure / edges of the face) (circ/length)^2
                nEF = 1 if nd == 2 else 3                                        # edges of a face
                for k, (a, bb) in enumerate(self.edges):
                    if a == i or bb == i:
                        continue
                    he = np.linalg.norm(dm.elementTangents[eNs, k, :nd], axis=1)
                    wgt = (penalty / h) * area / nEF / he ** 2
                    gt = np.array([self._circulation(g, int(e), k) for e in eNs])
                    # the dof is the circulation along the global tangent, the one stored: edge value (global)
                    rows.append(l2g[:, k])
                    cols.append(l2g[:, k])
                    vals.append(wgt)
                    np.add.at(b, l2g[:, k], wgt * gt)
            dim = l2g.shape[1]
            rows.append(np.repeat(l2g, dim, axis=1).ravel())
            cols.append(np.tile(l2g, (1, dim)).ravel())
            vals.append(loc.ravel())
            np.add.at(b, l2g, bl)
        if rows:
            B = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(dm.nDOF, dm.nDOF)).tocsr()
        else:
            B = sparse.csr_matrix((dm.nDOF, dm.nDOF))
        return B, b


#: what a ymf condition on an H(curl) unknown may say; anything else is refused with the word named
_CONDITION_WORDS = {"region", "variable", "type", "component", "imposed", "penalty", "form", "value", "formula",
                    "units", "source", "source_url", "expanded_from"}


class HcurlConditionError(ValueError):
    """A ymf condition that does not mean a tangential trace on an H(curl) unknown."""


def from_condition(space, condition, flags=None, owned_elements=None):
    """:func:`check_condition`, and the :class:`HcurlTangentialTrace` it describes on ``space``: ``(trace, options)``."""
    options = check_condition(condition)
    return HcurlTangentialTrace(space, flags=flags, owned_elements=owned_elements), options


def check_condition(condition):
    """Read a ymf boundary condition on an H(curl) unknown (an ``N1curl`` space) as :class:`HcurlTangentialTrace`.

    The condition is ``{type: dirichlet, component: tangential, imposed: strong|weak, formula|value: g}`` (with a
    weak one's ``penalty``, over h, and ``form: symmetric``): ``g`` is the vector whose tangential trace ``g x n`` is
    imposed (``component: tangential`` says that only that part of it is meant). Returns ``(trace, options)``:
    ``options`` is ``{"imposed": "strong"}`` or ``{"imposed": "weak", "penalty": gamma}`` (``form`` can be only
    ``symmetric``: the one the class implements; the others are refused); returns ``options``. The rank interface is
    never a boundary.

    ``trace`` is a word of ymf's coupled sub-problems (the value taken from another sub-problem), not this; a
    condition that has it is refused, as are ``only``, ``part`` and ``component`` other than ``tangential``: an H(curl)
    unknown has no trace but the tangential one.
    """
    unknown = [k for k in condition if k not in _CONDITION_WORDS]
    if unknown:
        raise HcurlConditionError("a condition on an H(curl) unknown has no %s (only %s)"
                                  % (", ".join(sorted(unknown)), ", ".join(sorted(_CONDITION_WORDS))))
    if condition.get("type") != "dirichlet":
        raise HcurlConditionError("only a dirichlet condition (the tangential trace) is implemented on an H(curl) unknown, "
                                  "not %r" % (condition.get("type"),))
    if condition.get("component") != "tangential":
        raise HcurlConditionError("a dirichlet condition on an H(curl) unknown fixes its tangential trace: write "
                                  "component: tangential (got %r)" % (condition.get("component"),))
    imposed = condition.get("imposed", "strong")
    if imposed not in ("strong", "weak"):
        raise HcurlConditionError("imposed %r: a tangential trace is imposed strong or weak" % (imposed,))
    if condition.get("form", "symmetric") != "symmetric":
        raise HcurlConditionError("form %r: only the symmetric Nitsche form is implemented for a tangential trace"
                                  % (condition["form"],))
    if imposed == "strong" and ("penalty" in condition or "form" in condition):
        raise HcurlConditionError("penalty and form belong to a weak condition (imposed: weak)")
    options = {"imposed": imposed}
    if imposed == "weak":
        options["penalty"] = float(condition.get("penalty", 1000.0))
    return options
