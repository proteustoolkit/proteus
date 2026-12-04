"""
The local Nedelec space ``n0`` (C8 round 9, :mod:`proteus.HcurlSpaces`): dual basis, tangential traces, the curl and
the covariant Piola map on elements of either orientation. Numpy only, no mesh.
"""
import numpy as np
import pytest

from proteus import HcurlSpaces


def _edge_points(P, i, j, s):
    return P[i] + s[:, None] * (P[j] - P[i])


@pytest.mark.parametrize("d", [2, 3])
def test_basis_is_dual_to_the_edge_circulations(d):
    sp = HcurlSpaces.HcurlSpace(d)
    assert sp.dim == (3 if d == 2 else 6)
    s, w = HcurlSpaces.edge_rule()
    D = np.zeros((sp.dim, sp.dim))
    for e, (i, j) in enumerate(sp.edges):
        pts = _edge_points(sp.vertices, i, j, s)
        D[e] = np.einsum("q,qkd,d->k", w, sp.tabulate(pts).values, sp.tangents[e])
    assert np.abs(D - np.eye(sp.dim)).max() < 1.0e-14


@pytest.mark.parametrize("d", [2, 3])
def test_curl_is_the_curl_of_the_basis(d):
    sp = HcurlSpaces.HcurlSpace(d)
    rs = np.random.RandomState(3)
    h = 1.0e-5
    for x0 in rs.dirichlet(np.ones(d + 1), size=4)[:, 1:]:
        J = np.zeros((sp.dim, d, d))                      # J[k, comp, a] = d phi_k,comp / d x_a
        for a in range(d):
            e = np.zeros(d)
            e[a] = h
            J[:, :, a] = (sp.tabulate((x0 + e)[None]).values[0] - sp.tabulate((x0 - e)[None]).values[0]) / (2 * h)
        if d == 2:
            c = (J[:, 1, 0] - J[:, 0, 1])[:, None]
        else:
            c = np.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], axis=1)
        assert np.abs(c - sp.curl).max() < 1.0e-8
    # the curl is constant
    t = sp.tabulate(rs.rand(5, d) * 0.3)
    assert np.abs(t.grads - sp.curl[None]).max() < 1.0e-15


@pytest.mark.parametrize("d", [2, 3])
def test_tangential_trace_is_constant_and_zero_off_the_edge(d):
    sp = HcurlSpaces.HcurlSpace(d)
    s = np.array([0.1, 0.35, 0.8])
    for e, (i, j) in enumerate(sp.edges):
        pts = _edge_points(sp.vertices, i, j, s)
        tang = np.einsum("qkd,d->qk", sp.tabulate(pts).values, sp.tangents[e])
        for k in range(sp.dim):          # own edge: 1 at every point; other edges: 0
            assert np.abs(tang[:, k] - (1.0 if k == e else 0.0)).max() < 1.0e-14


@pytest.mark.parametrize("d,mirror", [(2, False), (2, True), (3, False), (3, True)])
def test_covariant_piola_and_curl_on_an_element_of_either_orientation(d, mirror):
    """Physical basis J^{-T} phihat: unit circulation along its own physical edge, and curl = J curlhat / det J
    (signed det J) equal to the curl of the physical function itself, whose determinant is negative when mirrored."""
    sp = HcurlSpaces.HcurlSpace(d)
    rs = np.random.RandomState(7)
    J = np.eye(d) + 0.4 * rs.randn(d, d)
    if mirror == (np.linalg.det(J) > 0):
        J[:, 0] *= -1.0
    assert (np.linalg.det(J) < 0) == mirror
    origin = rs.randn(d)
    s, w = HcurlSpaces.edge_rule()
    for e, (i, j) in enumerate(sp.edges):
        xi = _edge_points(sp.vertices, i, j, s)
        phys = sp.piola(J, sp.tabulate(xi).values)                       # (nQ, dim, d)
        t = J @ sp.tangents[e]                                           # physical edge vector
        circ = np.einsum("q,qkd,d->k", w, phys, t)
        assert np.abs(circ - np.eye(sp.dim)[e]).max() < 1.0e-13
    # curl of the physical function by finite differences in x
    h = 1.0e-5
    Jinv = np.linalg.inv(J)
    x0 = origin + J @ np.full(d, 0.2)

    def basis(x):
        return sp.piola(J, sp.tabulate((Jinv @ (x - origin))[None]).values)[0]      # (dim, d)
    G = np.zeros((sp.dim, d, d))
    for a in range(d):
        e = np.zeros(d)
        e[a] = h
        G[:, :, a] = (basis(x0 + e) - basis(x0 - e)) / (2 * h)
    c = (G[:, 1, 0] - G[:, 0, 1])[:, None] if d == 2 else np.stack([G[:, 2, 1] - G[:, 1, 2], G[:, 0, 2] - G[:, 2, 0], G[:, 1, 0] - G[:, 0, 1]], axis=1)
    mapped = sp.physical_curl(J)
    if d == 2:
        mapped = mapped.reshape(sp.dim, 1)
    assert np.abs(c - mapped).max() < 1.0e-7
    # the sign of the determinant matters in the curl (and not in the circulation): |det J| would be wrong when mirrored
    if mirror:
        assert np.abs(c - mapped * np.sign(np.linalg.det(J))).max() > 1.0e-3


def test_exact_sequence_locally():
    """grad of a P1 function lies in the space: the dofs of u = sum u_a lambda_a are the end differences, the
    curl of that field vanishes."""
    for d in (2, 3):
        sp = HcurlSpaces.HcurlSpace(d)
        u = np.random.RandomState(1).randn(d + 1)
        grad = HcurlSpaces.reference_gradients(d).T @ u                  # (d,) constant gradient
        dofs = np.array([u[j] - u[i] for i, j in sp.edges])
        x = np.random.RandomState(2).dirichlet(np.ones(d + 1), size=3)[:, 1:]
        t = sp.tabulate(x)
        assert np.abs(np.einsum("k,qkd->qd", dofs, t.values) - grad).max() < 1.0e-14
        assert np.abs(dofs @ sp.curl).max() < 1.0e-14


def test_rejects_unsupported_arguments():
    with pytest.raises(ValueError):
        HcurlSpaces.HcurlSpace(1)
    with pytest.raises(ValueError):
        HcurlSpaces.HcurlSpace(3, "n1")
