"""
H(curl)-conforming local space on the reference simplex: the lowest-order Nedelec space of the first kind
(``n0``, the Whitney 1-forms), with its degrees of freedom, tabulation and the covariant Piola map.

Numpy only, no meshes; ``FemTools`` wraps it (``HcurlOnSimplex``, ``EdgeDOFMap``, ``Hcurl_AffineOnSimplex``).
It is the curl counterpart of :mod:`proteus.HdivSpaces`. Round 11 adds, at the end of this module, the Nedelec spaces above
order 0 (``NedelecSpace``: ``n1``, ``n2_1``, ``n2_2``; dual basis of a generating set, moment dofs, ``NedelecDOFMap``).

Reference cell: the unit simplex of ``FemTools.ReferenceSimplex`` (vertices p_0 = 0, p_i = e_i), barycentric
coordinates ``lambda_0 = 1 - sum(x)``, ``lambda_i = x_{i-1}``; edges in the order of ``SimplexSpaces.EDGES``.

Space and basis
---------------
``n0`` = ``{a + b x x}`` in 3D (6 functions, one per edge), ``{a + b (-y, x)}`` in 2D (3 functions): the fields
whose tangential component is constant on every edge. For the edge e = (i, j), i < j (local vertices),

    phi_e = lambda_i grad lambda_j - lambda_j grad lambda_i                 (a Whitney 1-form)

On the edge e, phi_e . (P_j - P_i) = lambda_i + lambda_j = 1; on every other edge the tangential component
vanishes (each term carries a lambda that is zero at an endpoint along it, or a gradient orthogonal to the edge).
The curl is constant: ``curl phi_e = 2 grad lambda_i x grad lambda_j`` (a vector in 3D, the scalar
``2 (d lambda_i/dx d lambda_j/dy - d lambda_i/dy d lambda_j/dx)`` in 2D).

Degrees of freedom
------------------
``sigma_e(v) = int_e v . dx`` along the edge from its first to its second vertex: the circulation. With it the
basis above is the dual basis, ``sigma_e(phi_e') = delta_ee'``. A circulation is a line integral of a 1-form, so
it is unchanged by an affine map: the *covariant* Piola image ``v = J^{-T} vhat`` has the same circulation
along the image edge as ``vhat`` along the reference edge, with no determinant. The global dof of an edge is
the circulation from the endpoint with the smaller *global* vertex number to the one with the larger (the dof
map's business: ``sign`` is -1 where the element's local order i < j disagrees).

Curl map
--------
With the covariant map, ``curl v = J curlhat vhat / det J`` in 3D and ``curl v = curlhat vhat / det J`` in 2D, with
the *signed* det J (the 2D curl is a pseudo-scalar: a reflection flips it). Contrast the contravariant map of
H(div), which carries ``|det J|``. The divergence-free fields ``curl w`` and the gradients (curl-free) are
preserved: ``grad`` of a P1 function is in the space and its dofs are the differences of the vertex values.
"""
import numpy as np

from .SimplexSpaces import EDGES, Tabulation


def reference_gradients(d):
    """grad lambda_a on the reference simplex: (d+1, d)."""
    g = np.zeros((d + 1, d))
    g[0, :] = -1.0
    g[1:, :] = np.eye(d)
    return g


def reference_edge_tangents(d):
    """P_j - P_i for the edges (i, j) of ``EDGES[d]``: (nEdges, d)."""
    V = np.vstack([np.zeros((1, d)), np.eye(d)])
    return np.array([V[j] - V[i] for i, j in EDGES[d]])


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class HcurlSpace(object):
    """The lowest-order Nedelec space ``n0`` on the reference d-simplex (d = 2, 3).

    Attributes: ``d``, ``family``, ``order`` (0: the curl is constant), ``dim`` (3 in 2D, 6 in 3D), ``edges``
    (the vertex pairs), ``dof_points`` (dim, d) (edge midpoints), ``curl_dim`` (1 in 2D: a scalar, 3 in 3D),
    ``curl`` (dim, curl_dim) of the reference basis.
    """

    constant_curl = True
    higher_order = False

    def __init__(self, d, family="n0"):
        if family != "n0":
            raise ValueError("family must be 'n0'")
        if d not in (2, 3):
            raise ValueError("d must be 2 or 3")
        self.d, self.family = d, family
        self.order = 0
        self.edges = EDGES[d]
        self.dim = len(self.edges)
        self.vertices = np.vstack([np.zeros((1, d)), np.eye(d)])
        self.dof_points = np.array([(self.vertices[i] + self.vertices[j]) / 2.0 for i, j in self.edges])
        self.tangents = reference_edge_tangents(d)
        self._grad = reference_gradients(d)
        self.curl_dim = 1 if d == 2 else 3
        c = []
        for i, j in self.edges:
            if d == 2:
                c.append([2.0 * _cross2(self._grad[i], self._grad[j])])
            else:
                c.append(2.0 * np.cross(self._grad[i], self._grad[j]))
        self.curl = np.array(c)                       # (dim, curl_dim)

    def tabulate(self, points):
        """Reference values (nQ, dim, d) at points (nQ, d); ``.grads`` holds the curls (nQ, dim, curl_dim)."""
        d = self.d
        x = np.asarray(points, dtype=float).reshape(-1, d)
        lam = np.column_stack([1.0 - x.sum(axis=1), x])
        vals = np.zeros((x.shape[0], self.dim, d))
        for k, (i, j) in enumerate(self.edges):
            vals[:, k, :] = lam[:, i, None] * self._grad[j] - lam[:, j, None] * self._grad[i]
        return Tabulation(vals, np.tile(self.curl, (x.shape[0], 1, 1)), None)

    def piola(self, J, reference_values):
        """Physical basis values (.., nQ, dim, d) = J^{-T} phihat for Jacobians J (.., d, d)."""
        Jinv = np.linalg.inv(np.asarray(J, dtype=float))
        return np.einsum("...iI,qni->...qnI", Jinv, reference_values)

    def physical_curl(self, J):
        """Curls of the physical basis (.., dim, curl_dim) of elements with Jacobians J: J curlhat / det J (3D),
        curlhat / det J (2D), the signed determinant."""
        J = np.asarray(J, dtype=float)
        det = np.linalg.det(J)
        if self.d == 2:
            return self.curl[None, :, :] / det[..., None, None] if J.ndim > 2 else self.curl / det
        return np.einsum("...Ii,ni->...nI", J, self.curl) / det[..., None, None]

    def dofs_from_values(self, values, J=None):
        """sigma_e(v) from the values (.., dim, d) of v at the edge midpoints: the midpoint rule, v . (P_j - P_i)
        with the physical edge vector J (P_j - P_i) (the reference one by default). Exact for the space."""
        t = self.tangents if J is None else np.einsum("...Ii,ni->...nI", np.asarray(J, dtype=float), self.tangents)
        return np.einsum("...nd,...nd->...n", t, np.asarray(values, dtype=float))


_GAUSS = np.polynomial.legendre.leggauss(5)


def edge_rule():
    """Gauss-Legendre points s in (0,1) and weights summing to 1 along an edge (exact to degree 9)."""
    x, w = _GAUSS
    return (x + 1.0) / 2.0, w / 2.0


# --------------------------------------------------------------------------------------------------------------
# N0 on the reference square and cube [-1, 1]^d (d = 2, 3): the lowest-order Nedelec space of quadrilaterals and
# hexahedra, Q_{0,1} x Q_{1,0} (and its 3D analogue Q_{0,1,1} x Q_{1,0,1} x Q_{1,1,0}): the a-th component is
# constant in x_a and linear in the other directions. One dof per edge (4 in 2D, 12 in 3D).
# --------------------------------------------------------------------------------------------------------------
class HcurlCubeSpace(object):
    """N0 on the reference square (d = 2) or cube (d = 3) [-1,1]^d.

    The local edge k joins the vertices ``CubeSpaces.EDGES[d][k] = (a, b)`` (first to second); it is parallel to the axis
    ``ax`` in which the two corners differ, runs in the direction ``sigma = +-1`` of that axis and sits at the side
    ``s_c = +-1`` of every other axis c. The basis function of the edge is::

        phi_k(x) = sigma e_ax prod_{c != ax} (1 + s_c x_c) / 2 / 2

    Its tangential component is 1/2 on the edge (whose length is 2: the circulation from a to b is 1) and zero on
    every other edge (it has no component along another axis, and the product vanishes on the edges of its own
    direction at the other sides). The curl is ``sigma grad g x e_ax`` with g the scalar factor: a scalar in 2D (constant),
    a vector in 3D (linear). Attributes: ``d``, ``dim``, ``order`` (0), ``edges``, ``dof_points`` (edge midpoints), ``axis``,
    ``direction`` (sigma), ``side`` (s_c, 0 along the axis), ``curl_dim`` (1 in 2D, 3 in 3D).
    """

    family = "n0"
    kind = "nedelec"
    order = 0
    degree = 0
    higher_order = False

    def __init__(self, d, family="n0"):
        from .CubeSpaces import CORNERS, EDGES
        if d not in (2, 3) or family != "n0":
            raise ValueError("N0 on cubes is implemented for d = 2 or 3 and family 'n0'")
        self.d = d
        self.vertices = 2.0 * np.array(CORNERS[d], dtype=float) - 1.0
        self.edges = EDGES[d]
        self.dim = len(self.edges)
        self.curl_dim = 1 if d == 2 else 3
        self.axis = np.zeros(self.dim, dtype=int)
        self.direction = np.zeros(self.dim)
        self.side = np.zeros((self.dim, d))
        for k, (a, b) in enumerate(self.edges):
            diff = self.vertices[b] - self.vertices[a]
            ax = int(np.argmax(np.abs(diff)))
            self.axis[k] = ax
            self.direction[k] = np.sign(diff[ax])
            self.side[k] = self.vertices[a]
            self.side[k, ax] = 0.0
        self.dof_points = np.array([self.vertices[list(e)].mean(axis=0) for e in self.edges])
        self.tangents = np.array([self.vertices[b] - self.vertices[a] for a, b in self.edges])

    def _factors(self, x):
        """g (nQ, dim) and grad g (nQ, dim, d) of the scalar factor of every basis function."""
        d = self.d
        nQ = x.shape[0]
        lin = 0.5 * (1.0 + self.side[None, :, :] * x[:, None, :])               # (nQ, dim, d), the factor per axis
        lin = np.where(self.side[None, :, :] == 0.0, 1.0, lin)
        g = np.prod(lin, axis=2) / 2.0
        grad = np.zeros((nQ, self.dim, d))
        for c in range(d):
            others = np.prod(np.delete(lin, c, axis=2), axis=2) / 2.0
            grad[:, :, c] = np.where(self.side[:, c][None, :] == 0.0, 0.0, 0.5 * self.side[:, c][None, :] * others)
        return g, grad

    def tabulate(self, points):
        """Reference values (nQ, dim, d) at points (nQ, d); ``.grads`` holds the curls (nQ, dim, curl_dim)."""
        d = self.d
        x = np.asarray(points, dtype=float).reshape(-1, d)
        g, grad = self._factors(x)
        vals = np.zeros((x.shape[0], self.dim, d))
        for k in range(self.dim):
            vals[:, k, self.axis[k]] = self.direction[k] * g[:, k]
        if d == 2:
            # curl = d_x v_y - d_y v_x: v_x = sigma g (axis 0), v_y = sigma g (axis 1)
            curl = np.zeros((x.shape[0], self.dim, 1))
            for k in range(self.dim):
                ax = self.axis[k]
                curl[:, k, 0] = self.direction[k] * (grad[:, k, 0] if ax == 1 else -grad[:, k, 1])
        else:
            curl = np.zeros((x.shape[0], self.dim, 3))
            for k in range(self.dim):
                e = np.zeros(3)
                e[self.axis[k]] = 1.0
                curl[:, k, :] = self.direction[k] * np.cross(grad[:, k, :], e[None, :])
        return Tabulation(vals, curl, None)

    def piola(self, J, reference_values):
        """Physical basis values (nE, nQ, dim, d) = J(xi)^{-T} phihat(xi) (covariant Piola, no determinant) for the
        Jacobians J (nE, nQ, d, d) of x(xi) at the points of the reference values (nQ, dim, d)."""
        Jinv = np.linalg.inv(np.asarray(J, dtype=float))
        return np.einsum("eqiI,qni->eqnI", Jinv, reference_values)

    def physical_curl(self, J, reference_curl):
        """Curls (nE, nQ, dim, curl_dim) of the physical basis at the points: J curlhat / det J (3D), curlhat / det J
        (2D), the SIGNED determinant at the point. Exact for the multilinear (non-affine) maps too: the covariant map
        commutes with the curl whatever x(xi)."""
        J = np.asarray(J, dtype=float)
        det = np.linalg.det(J)
        if self.d == 2:
            return reference_curl[None, :, :, :] / det[:, :, None, None]
        return np.einsum("eqIi,qni->eqnI", J, reference_curl) / det[:, :, None, None]

    def edge_rule(self, n=5):
        """Gauss-Legendre points s in (0,1) and weights summing to 1 along an edge."""
        x, w = np.polynomial.legendre.leggauss(n)
        return (x + 1.0) / 2.0, w / 2.0


# --------------------------------------------------------------------------------------------------------------
# Nedelec spaces above order 0 on the reference simplex (C8 round 11): the first kind N1 ('n1') and the second
# kind of degree 1 and 2 ('n2_1', 'n2_2'), built, like the H(div) spaces of rounds 7-8, as the dual basis of a
# generating set.
#
# Spaces (d = 2, 3; degree k)
#   first kind  N_k = P_k^d + { x^perp q }  (2D, q in P~_k) / { x cross q } (3D, q in P~_k^3):  n1 = k = 1, 8 / 20 functions;
#               curl N_k is in RT_k (3D) / P_k (2D): the exact sequence P_{k+1} -> N_k -> RT_k.
#   second kind P_k^d:  n2_1 (6 / 12 functions), n2_2 (12 / 30); curl is in P_{k-1}^d (3D), P_{k-1} (2D).
#
# Degrees of freedom: moments over the entities (every dof is a *covariant-invariant* functional: with the
# covariant Piola map v = J^{-T} vhat, the pairing of v with a test field that is mapped by J is unchanged, and the
# mean over an entity is too, so the dof of the physical element equals the dof of the reference element)
#   edge  (k_e + 1 per edge):  l_{e,a}(v) = int_0^1 v(P0 + s t) . t  B_a(s) ds,  t = P1 - P0,  B_a the Bernstein
#                               polynomials of degree k_e (partition of unity: the dofs of an edge sum to the
#                               circulation); a dof is labelled by its Bernstein multi-index, so reversing the edge
#                               permutes the labels and flips the sign;
#   face  (3D; the cell itself in 2D, where it is the "interior"): n1: the means of v . (P1 - P0), v . (P2 - P0) (2);
#                               n2_2: the means of v . (x - P_a) for the three vertices a of the face (RT0 of the face);
#   interior (3D): none for the three families.
# Edge and face dofs live in the entity's *global frame* (its vertices sorted by global vertex number); the local
# dofs of an element are related to them by a small integer matrix: a signed permutation on an edge and, for the two
# tangential dofs of n1, a 2 x 2 unimodular block on a face (S3 has no 2-dimensional monomial representation, so the
# n1 face dofs cannot be permuted into the global frame). ``edge_frame`` and ``face_frame`` hold these matrices.
# Interior dofs (the 2D cell) are tied to the element's own vertex order.
# --------------------------------------------------------------------------------------------------------------
import itertools
from math import comb, factorial

from .HdivSpaces import _eval_monomials, _monomials

NEDELEC_FAMILIES = {
    "n1": dict(kind="first", k=1, edge_degree=1, face="tan2"),
    "n2_1": dict(kind="second", k=1, edge_degree=1, face=None),
    "n2_2": dict(kind="second", k=2, edge_degree=2, face="rt0lab"),
}
FACE_DOFS = {None: 0, "tan2": 2, "rt0lab": 3}


def _bernstein(mu, k):
    """(nq, k+1): B_j(mu) = C(k, j) mu_0^(k-j) mu_1^j for barycentric coordinates mu (nq, 2), j = 0..k (the
    exponent of the *first* vertex counts down: the multi-index (k - j, j))."""
    return np.stack([comb(k, j) * mu[:, 0] ** (k - j) * mu[:, 1] ** j for j in range(k + 1)], axis=1)


def entity_tests(kind, degree, P, mu):
    """Test fields of the dofs of an entity whose vertices, in the order that fixes the dof frame, are
    ``P`` (.., m, c): returns (.., nq, ndof, c) at the points ``mu @ P`` (``mu`` (nq, m) barycentric coordinates
    with respect to that order). ``kind``: ``'edge'`` (Bernstein of ``degree`` times the edge vector, m = 2),
    ``'tan2'`` (the vectors P1 - P0, P2 - P0, m = 3), ``'rt0lab'`` (x - P_a, a = 0, 1, 2, m = 3)."""
    P = np.asarray(P, dtype=float)
    mu = np.asarray(mu, dtype=float)
    nq = mu.shape[0]
    if kind == "edge":
        t = P[..., 1, :] - P[..., 0, :]
        return _bernstein(mu, degree)[:, :, None] * t[..., None, None, :]
    if kind == "tan2":
        t = np.stack([P[..., 1, :] - P[..., 0, :], P[..., 2, :] - P[..., 0, :]], axis=-2)        # (.., 2, c)
        return np.broadcast_to(t[..., None, :, :], t.shape[:-2] + (nq,) + t.shape[-2:]).copy()
    if kind == "rt0lab":
        x = np.einsum("qm,...mc->...qc", mu, P)
        return x[..., :, None, :] - P[..., None, :, :]
    raise ValueError(kind)


def _frame_matrix(kind, degree, m, perm, nq=14, seed=11):
    """M with g = M l, where l are the dofs of an entity in the frame of its vertices in the given order (0..m-1)
    and g those in the frame ``perm`` (``perm[i]`` is the position, in the first order, of the i-th vertex of the
    second): the relation between test fields, solved by least squares on generic vertices (the residual must vanish)."""
    rs = np.random.RandomState(seed)
    P = rs.standard_normal((m, 3))
    mu = rs.dirichlet(np.ones(m), size=nq)
    perm = list(perm)
    L = entity_tests(kind, degree, P, mu)                         # (nq, n, 3)
    G = entity_tests(kind, degree, P[perm], mu[:, perm])
    n = L.shape[1]
    Lm = np.moveaxis(L, 1, -1).reshape(-1, n)
    Gm = np.moveaxis(G, 1, -1).reshape(-1, n)
    X, res, rank, _ = np.linalg.lstsq(Lm, Gm, rcond=None)
    M = X.T
    assert rank == n and np.abs(Lm @ X - Gm).max() < 1.0e-10, "the test fields of the frames are not related by a matrix"
    R = np.rint(M)
    assert np.abs(M - R).max() < 1.0e-9, "frame matrix is not integer: %s" % (M,)
    return R


def _nedelec_generating_set(d, kind, k):
    """Monomial coefficients (ngen, d, nmono) of a generating set of N_k (first) or P_k^d (second), and the monomial list."""
    kmax = k + 1 if kind == "first" else k
    mono = _monomials(d, kmax)
    index = {a: i for i, a in enumerate(mono)}
    gens = []
    for i in range(d):
        for a in _monomials(d, k):
            g = np.zeros((d, len(mono)))
            g[i, index[a]] = 1.0
            gens.append(g)
    if kind == "first":
        homog = [a for a in _monomials(d, k) if sum(a) == k]
        for a in homog:
            if d == 2:                                   # (-y, x) x^a
                g = np.zeros((2, len(mono)))
                b = list(a)
                b[1] += 1
                g[0, index[tuple(b)]] = -1.0
                b = list(a)
                b[0] += 1
                g[1, index[tuple(b)]] = 1.0
                gens.append(g)
            else:                                        # x cross (x^a e_i)
                for i in range(3):
                    g = np.zeros((3, len(mono)))
                    for mm in range(3):
                        e = np.zeros(3)
                        e[mm] = 1.0
                        ei = np.zeros(3)
                        ei[i] = 1.0
                        c = np.cross(e, ei)
                        b = list(a)
                        b[mm] += 1
                        for l in range(3):
                            g[l, index[tuple(b)]] += c[l]
                    gens.append(g)
    return np.array(gens), mono


def _derivative_matrices(mono):
    """D[c] (nmono, nmono) with (d/dx_c p) coefficients = D[c] @ (coefficients of p)."""
    index = {a: i for i, a in enumerate(mono)}
    D = np.zeros((len(mono[0]), len(mono), len(mono)))
    for ai, a in enumerate(mono):
        for c in range(len(a)):
            if a[c] > 0:
                b = list(a)
                b[c] -= 1
                D[c, index[tuple(b)], ai] = a[c]
    return D


class NedelecSpace(object):
    """``n1`` (Nedelec first kind of degree 1) or ``n2_1`` / ``n2_2`` (second kind of degree 1 / 2) on the reference d-simplex.

    Attributes: ``d``, ``family``, ``kind`` ('first' / 'second'), ``degree`` (k), ``order`` (the degree of the tangential trace on an
    edge: 1, 1, 2 for n1, n2_1, n2_2; the curl has degree 1, 0, 1), ``dim``, ``edges``, ``dof_dim`` (entity dimension of every dof: 1 edge, 2
    face (the cell in 2D), 3 cell), ``dof_entity`` (local edge / face index; 0 for the cell), ``dof_slot`` (position in the
    entity's block, in the *local* frame), ``edge_dofs[e]`` / ``face_dofs[f]`` / ``cell_dofs`` (3D faces; in 2D the
    cell's dofs are ``face_dofs[0]`` and ``interior_dofs``), ``n_edge`` / ``n_face`` / ``n_cell`` dofs per entity,
    ``dof_points`` (the entity's centroid), ``curl_dim``, ``constant_curl`` (False), the frame tables ``edge_frame``,
    ``face_frame`` (dict perm tuple -> integer matrix M, g = M l) and the condition number of the dof matrix.
    """

    kind_name = "nedelec"
    higher_order = True

    def __init__(self, d, family):
        if family not in NEDELEC_FAMILIES:
            raise ValueError("family must be one of %s" % (sorted(NEDELEC_FAMILIES),))
        if d not in (2, 3):
            raise ValueError("d must be 2 or 3")
        cfg = NEDELEC_FAMILIES[family]
        self.d, self.family = d, family
        self.kind, self.degree = cfg["kind"], cfg["k"]
        self.order = self.degree                                  # the degree of the tangential trace on an edge
        self.vertices = np.vstack([np.zeros((1, d)), np.eye(d)])
        self.edges = EDGES[d]
        self.curl_dim = 1 if d == 2 else 3
        self.constant_curl = False
        self.edge_degree = cfg["edge_degree"]
        self._face_kind = cfg["face"]
        self.n_edge = self.edge_degree + 1
        self.n_face = FACE_DOFS[cfg["face"]]
        from .SimplexSpaces import faces as _faces
        self.faces = _faces(d) if d == 3 else ((0, 1, 2),)       # entities of dimension 2: the faces (3D) or the cell (2D)
        # local dof layout: edges, then the dim-2 entities (faces in 3D; the cell in 2D)
        dof_dim, dof_entity, dof_slot, dof_points = [], [], [], []
        self.edge_dofs, self.face_dofs = [], []
        for e, (a, b) in enumerate(self.edges):
            self.edge_dofs.append(list(range(len(dof_dim), len(dof_dim) + self.n_edge)))
            for s in range(self.n_edge):
                dof_dim.append(1)
                dof_entity.append(e)
                dof_slot.append(s)
                dof_points.append(0.5 * (self.vertices[a] + self.vertices[b]))
        for f, verts in enumerate(self.faces):
            self.face_dofs.append(list(range(len(dof_dim), len(dof_dim) + self.n_face)))
            for s in range(self.n_face):
                dof_dim.append(2)
                dof_entity.append(f)
                dof_slot.append(s)
                dof_points.append(self.vertices[list(verts)].mean(axis=0))
        self.dim = len(dof_dim)
        self.dof_dim = np.array(dof_dim)
        self.dof_entity = np.array(dof_entity)
        self.dof_slot = np.array(dof_slot)
        self.dof_points = np.array(dof_points).reshape(self.dim, d)
        self.interior_dofs = self.face_dofs[0] if d == 2 else []        # 2D: the dofs of the cell are tied to the element's frame
        self.n_interior_dofs = len(self.interior_dofs)
        self._build()
        # frame tables
        self.edge_frame = {p: _frame_matrix("edge", self.edge_degree, 2, p) for p in itertools.permutations(range(2))}
        self.face_frame = ({p: _frame_matrix(self._face_kind, 0, 3, p) for p in itertools.permutations(range(3))}
                           if (d == 3 and self.n_face) else {})

    # ---- construction --------------------------------------------------------------------------------------
    def _entity_rule(self, m):
        if m == 2:
            x, w = np.polynomial.legendre.leggauss(6)
            s = (x + 1.0) / 2.0
            return np.column_stack([1.0 - s, s]), w / 2.0
        from .Quadrature import SimplexGaussQuadrature
        q = SimplexGaussQuadrature(2, 8)
        pts = np.array([p[:2] for p in q.points], dtype=float).reshape(-1, 2)
        w = np.array(q.weights, dtype=float)
        return np.column_stack([1.0 - pts.sum(axis=1), pts]), w / w.sum()

    def entity_rules(self):
        """The quadrature of the dofs: ``{'edge': (mu (nq,2), w), 'face': (mu (nq,3), w)}`` (barycentric, weights sum to 1)."""
        return {"edge": self._entity_rule(2), "face": self._entity_rule(3)}

    def _build(self):
        d = self.d
        kind, k = self.kind, self.degree
        gens, mono = _nedelec_generating_set(d, kind, k)
        nmono = len(mono)
        U, S, Vt = np.linalg.svd(gens.reshape(gens.shape[0], -1), full_matrices=False)
        rank = int((S > 1.0e-10 * S[0]).sum())
        assert rank == self.dim, (self.family, d, rank, self.dim)
        basis = Vt[:rank].reshape(rank, d, nmono)
        rules = self.entity_rules()
        A = np.zeros((self.dim, rank))
        for e, (a, b) in enumerate(self.edges):
            mu, w = rules["edge"]
            P = self.vertices[[a, b]]
            x = mu @ P
            tests = entity_tests("edge", self.edge_degree, P, mu)                 # (nq, n_edge, d)
            vals = np.einsum("gdm,qm->qgd", basis, _eval_monomials(mono, x))
            A[self.edge_dofs[e]] = np.einsum("q,qgd,qsd->sg", w, vals, tests)
        if self.n_face:
            for f, verts in enumerate(self.faces):
                mu, w = rules["face"]
                P = self.vertices[list(verts)]
                x = mu @ P
                tests = entity_tests(self._face_kind, 0, P, mu)
                vals = np.einsum("gdm,qm->qgd", basis, _eval_monomials(mono, x))
                A[self.face_dofs[f]] = np.einsum("q,qgd,qsd->sg", w, vals, tests)
        self.dof_matrix_condition = float(np.linalg.cond(A))
        C = np.linalg.inv(A)
        D = _derivative_matrices(mono)
        phi = np.einsum("gj,gdm->jdm", C, basis)                                  # (dim, d, nmono)
        dphi = np.einsum("cnm,jlm->jcln", D, phi)                                 # d phi_l / d x_c: (dim, c, l, nmono)
        if d == 2:
            curl = (dphi[:, 0, 1, :] - dphi[:, 1, 0, :])[:, None, :]
        else:
            curl = np.stack([dphi[:, 1, 2, :] - dphi[:, 2, 1, :],
                             dphi[:, 2, 0, :] - dphi[:, 0, 2, :],
                             dphi[:, 0, 1, :] - dphi[:, 1, 0, :]], axis=1)
        self._mono, self._phi, self._curl = mono, phi, curl

    # ---- tabulation ----------------------------------------------------------------------------------------
    def tabulate(self, points):
        """Reference values (nQ, dim, d) at points (nQ, d); ``.grads`` holds the curls (nQ, dim, curl_dim)."""
        x = np.asarray(points, dtype=float).reshape(-1, self.d)
        M = _eval_monomials(self._mono, x)
        return Tabulation(np.einsum("jdm,qm->qjd", self._phi, M), np.einsum("jcm,qm->qjc", self._curl, M), None)

    def piola(self, J, reference_values):
        """Physical basis values (nE, nQ, dim, d) = J^{-T} phihat (no determinant) for affine Jacobians J (nE, d, d)."""
        Jinv = np.linalg.inv(np.asarray(J, dtype=float))
        return np.einsum("eiI,qni->eqnI", Jinv, reference_values)

    def physical_curl(self, J, reference_curl):
        """Curls (nE, nQ, dim, curl_dim) of the physical basis: J curlhat / det J (3D), curlhat / det J (2D), signed det J."""
        J = np.asarray(J, dtype=float)
        det = np.linalg.det(J)
        if self.d == 2:
            return reference_curl[None, :, :, :] / det[:, None, None, None]
        return np.einsum("eIi,qni->eqnI", J, reference_curl) / det[:, None, None, None]


def hcurl_space(d, family):
    """The reference space of ``family``: :class:`HcurlSpace` for ``'n0'``, :class:`NedelecSpace` for the others."""
    return HcurlSpace(d, family) if family == "n0" else NedelecSpace(d, family)
