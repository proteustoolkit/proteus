"""
H(curl)-conforming local space on the reference simplex: the lowest-order Nedelec space of the first kind
(``n0``, the Whitney 1-forms), with its degrees of freedom, tabulation and the covariant Piola map.

Numpy only, no meshes; ``FemTools`` wraps it (``HcurlOnSimplex``, ``EdgeDOFMap``, ``Hcurl_AffineOnSimplex``).
It is the curl counterpart of :mod:`proteus.HdivSpaces`.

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
