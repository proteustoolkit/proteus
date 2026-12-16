"""
Nedelec spaces above order 0 on triangles and tetrahedra (C8 round 11): ``n1`` (first kind, degree 1: 8 / 20 functions)
and ``n2_1``, ``n2_2`` (second kind, full P1 and P2: 6 / 12 and 12 / 30 functions), built as the dual basis of a generating
set (:mod:`proteus.HcurlSpaces`), dofs = moments on the edges, faces (3D) and the cell (2D) in each entity's global frame
(:class:`proteus.FemTools.NedelecDOFMap`).

Checked here (serial, on randomly perturbed meshes, so that the Jacobians are all different and every vertex order
occurs):
* the reference spaces: duality, conditioning, integer frame matrices, what the spaces contain;
* H(curl) conformity: the tangential component is continuous across every interior face for generic dofs, the normal
  component jumps, and without the global frames (the negative control) the tangential jump is O(1);
* a field of the space is interpolated exactly and every element gives the same value for a shared dof;
* the exact sequence: curl grad = 0 (the interpolant of the gradient of a polynomial of degree k + 1 is that gradient)
  and, in 3D, curl of a field of the space lies in the matching H(div) space (``rt1m``, ``rt0``, ``bdm1``) with a single
  valued normal component; the interpolant commutes with the curl (n1: curl I f is the RT1 / P1 interpolant of curl f);
* interpolation and L2-projection rates.
"""
import itertools

import numpy as np
import pytest

from proteus import Comm
Comm.init()
from proteus import FemTools, HcurlSpaces

import hcurl_nedelec_common as common

NDF = [(nd, fam) for nd in (2, 3) for fam in common.FAMILIES]


# ---------------------------------------------------------------------------------------------------------------
# the reference spaces
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("nd,family", NDF)
def test_reference_space_is_dual_to_its_dofs(nd, family):
    s = HcurlSpaces.NedelecSpace(nd, family)
    dims = {("n1", 2): 8, ("n1", 3): 20, ("n2_1", 2): 6, ("n2_1", 3): 12, ("n2_2", 2): 12, ("n2_2", 3): 30}
    assert s.dim == dims[(family, nd)]
    assert s.dof_matrix_condition < 1.0e3
    rules = s.entity_rules()
    E = np.zeros((s.dim, s.dim))
    for e, (a, b) in enumerate(s.edges):                       # applied to the tabulated basis, independently of the construction
        mu, w = rules["edge"]
        P = s.vertices[[a, b]]
        V = s.tabulate(mu @ P).values
        E[s.edge_dofs[e]] = np.einsum("q,qjd,qsd->sj", w, V, HcurlSpaces.entity_tests("edge", s.edge_degree, P, mu))
    if s.n_face:
        for f, verts in enumerate(s.faces):
            mu, w = rules["face"]
            P = s.vertices[list(verts)]
            V = s.tabulate(mu @ P).values
            E[s.face_dofs[f]] = np.einsum("q,qjd,qsd->sj", w, V, HcurlSpaces.entity_tests(s._face_kind, 0, P, mu))
    assert np.abs(E - np.eye(s.dim)).max() < 1.0e-13


@pytest.mark.parametrize("nd,family", NDF)
def test_frame_matrices_are_integer_and_invertible(nd, family):
    s = HcurlSpaces.NedelecSpace(nd, family)
    assert len(s.edge_frame) == 2
    for p, M in s.edge_frame.items():
        assert np.abs(M - np.rint(M)).max() == 0.0 and abs(abs(np.linalg.det(M)) - 1.0) < 1.0e-12
    swap = s.edge_frame[(1, 0)]
    assert np.abs(swap @ swap - np.eye(s.n_edge)).max() == 0.0
    assert (np.abs(swap).sum(axis=1) == 1).all() and (swap.sum() == -s.n_edge)          # a signed permutation, all signs -1
    if nd == 3 and s.n_face:
        assert len(s.face_frame) == 6
        for p, M in s.face_frame.items():
            assert abs(abs(np.linalg.det(M)) - 1.0) < 1.0e-12
        # the composition of frames is a frame (a group homomorphism up to the order of composition)
        for p, q in itertools.product(s.face_frame, repeat=2):
            comp = tuple(p[i] for i in q)
            lhs = s.face_frame[q] @ s.face_frame[p]
            rhs = s.face_frame[comp]
            assert np.abs(lhs - rhs).max() == 0.0 or np.abs(s.face_frame[p] @ s.face_frame[q] - rhs).max() == 0.0
        if family == "n1":
            # the two tangential face dofs: a genuine 2 x 2 block, not a signed permutation (S3 has no monomial 2d rep)
            assert any((np.abs(M) > 0).sum() > 2 for M in s.face_frame.values())


@pytest.mark.parametrize("nd,family", NDF)
def test_the_spaces_contain_what_the_exact_sequence_needs(nd, family):
    """P_k^d is in every space; the gradients of P_{k+1} are in the first kind of degree k; the curls have the degree they should."""
    s = HcurlSpaces.NedelecSpace(nd, family)
    k = s.degree
    rs = np.random.RandomState(0)
    pts = rs.dirichlet(np.ones(nd + 1), size=40)[:, 1:]
    tab = s.tabulate(pts)
    V = np.moveaxis(tab.values, 1, 2).reshape(len(pts) * nd, s.dim)       # values of the basis, columns = basis
    mono = HcurlSpaces._monomials(nd, k)
    for i in range(nd):
        for a in mono:
            target = np.zeros((len(pts), nd))
            target[:, i] = np.prod(pts ** np.array(a), axis=1)
            c, *_ = np.linalg.lstsq(V, target.reshape(-1), rcond=None)
            assert np.abs(V @ c - target.reshape(-1)).max() < 1.0e-11
    if True:
        # gradients of P_{k+1}: in the space, because P_k^d is in it and grad P_{k+1} is in P_k^d
        for a in HcurlSpaces._monomials(nd, k + 1):
            if sum(a) != k + 1:
                continue
            grad = np.zeros((len(pts), nd))
            for i in range(nd):
                if a[i] > 0:
                    b = list(a)
                    b[i] -= 1
                    grad[:, i] = a[i] * np.prod(pts ** np.array(b), axis=1)
            c, *_ = np.linalg.lstsq(V, grad.reshape(-1), rcond=None)
            assert np.abs(V @ c - grad.reshape(-1)).max() < 1.0e-11
    # the curl is a polynomial of the degree of the matching space: second differences at the edge midpoints along a line
    curl_deg = {"n1": 1, "n2_1": 0, "n2_2": 1}[family]
    t = np.linspace(0.05, 0.3, 7)
    line = np.column_stack([t, 0.2 * t + 0.1] + ([0.05 + 0.1 * t] if nd == 3 else []))[:, :nd]
    c = s.tabulate(line).grads                                            # (7, dim, curl_dim)
    V1 = np.vander(t, curl_deg + 1)
    for j in range(s.dim):
        for comp in range(s.curl_dim):
            coef, *_ = np.linalg.lstsq(V1, c[:, j, comp], rcond=None)
            assert np.abs(V1 @ coef - c[:, j, comp]).max() < 1.0e-10


# ---------------------------------------------------------------------------------------------------------------
# on a mesh
# ---------------------------------------------------------------------------------------------------------------
def _space(nd, family, n, perturb=0.2, seed=3, scramble=True):
    """The space on a perturbed mesh whose elements list their vertices in a random order (the generator lists them
    in increasing order, which in serial is also the global order: every frame would be the identity)."""
    m = common.make_mesh(nd, n, perturb=perturb, seed=seed)
    if scramble:
        en = m.subdomainMesh.elementNodesArray
        rs = np.random.RandomState(100 + seed)
        for eN in range(en.shape[0]):
            en[eN, :] = np.asarray(en[eN])[rs.permutation(nd + 1)]
    return FemTools.Hcurl_AffineOnSimplex(m.subdomainMesh, nd, family), m


@pytest.mark.parametrize("nd,family", NDF)
def test_tangential_trace_is_continuous_on_perturbed_meshes(nd, family):
    space, _ = _space(nd, family, 5 if nd == 2 else 3)
    dm = space.dofMap
    dof = common.generic_dofs(dm)
    wt, wn = common.jumps(space, dof, nd)
    assert wt < 1.0e-11, wt
    assert wn > 1.0e-1, wn                                               # H(curl), not H1
    # negative control: without the global frames the tangential trace jumps
    bad = FemTools.NedelecDOFMap(space.mesh, space.referenceFiniteElement.localFunctionSpace, nd, orient=False)
    space.dofMap = bad
    wt0, _ = common.jumps(space, common.generic_dofs(bad), nd)
    assert wt0 > 1.0e-1, wt0
    assert (dm.edgeFrameIndex != dm.edgeFrameIndex[:1]).any()             # several vertex orders occur
    assert dm.conformityDefect < 1.0e-13


@pytest.mark.parametrize("nd,family", NDF)
def test_a_field_of_the_space_is_interpolated_exactly(nd, family):
    space, _ = _space(nd, family, 5 if nd == 2 else 3)
    dm = space.dofMap
    g = np.random.RandomState(1).standard_normal(dm.nDOF)
    d2, defect, known = space.interpolate(lambda x: space.evaluateAtPoints(g, x), returnDefect=True)
    assert known.all()
    assert defect < 1.0e-12
    assert np.abs(d2 - g).max() < 1.0e-11
    # the same through reference points: the physical basis in the global frame
    xi = np.random.RandomState(5).dirichlet(np.ones(nd + 1), size=3)[:, 1:]
    x = common.physical_points(space, xi)
    assert np.abs(space.evaluate(g, xi) - space.evaluateAtPoints(g, x)).max() < 1.0e-12
    cp = space.curl(g, xi)
    assert np.abs(cp - space.evaluateAtPoints(g, x, curl=True)).max() < 1.0e-10


def _poly_gradient(nd, degree, seed=0):
    """A polynomial u of the given degree and its gradient, as functions of points (.., 3)."""
    rs = np.random.RandomState(seed)
    mono = [a for a in HcurlSpaces._monomials(nd, degree)]
    c = rs.standard_normal(len(mono))
    def u(x):
        return sum(ci * np.prod(x[..., :nd] ** np.array(a), axis=-1) for ci, a in zip(c, mono))
    def g(x):
        out = np.zeros(x.shape[:-1] + (nd,))
        for ci, a in zip(c, mono):
            for i in range(nd):
                if a[i] > 0:
                    b = np.array(a)
                    b[i] -= 1
                    out[..., i] += ci * a[i] * np.prod(x[..., :nd] ** b, axis=-1)
        return out
    return u, g


@pytest.mark.parametrize("nd,family", NDF)
def test_curl_grad_is_zero(nd, family):
    space, _ = _space(nd, family, 5 if nd == 2 else 3)
    k = space.referenceFiniteElement.localFunctionSpace.space.degree
    u, g = _poly_gradient(nd, k + 1)
    dof, defect, known = space.interpolate(g, returnDefect=True)
    assert defect < 1.0e-12 and known.all()
    xi = np.random.RandomState(7).dirichlet(np.ones(nd + 1), size=5)[:, 1:]
    x = common.physical_points(space, xi)
    assert np.abs(space.evaluate(dof, xi) - g(x)).max() < 1.0e-11             # grad P_{k+1} is in the space
    assert np.abs(space.curl(dof, xi)).max() < 1.0e-9                         # curl grad = 0


@pytest.mark.parametrize("family", common.FAMILIES)
def test_curl_lies_in_the_matching_hdiv_space(family):
    """3D: the curl of a field of the space is a field of the matching H(div) space with a single valued normal component."""
    nd = 3
    space, m = _space(nd, family, 3)
    sub = space.mesh
    hdiv_family = common.IDEAL[family][2]
    hd = FemTools.Hdiv_AffineOnSimplex(sub, nd, hdiv_family)
    g = np.random.RandomState(2).standard_normal(space.dofMap.nDOF)
    curl_field = lambda x: space.evaluateAtPoints(g, x, curl=True)
    d_h, defect, known = hd.interpolate(curl_field, returnDefect=True)
    assert defect < 1.0e-11, defect                                          # the normal flux of the curl is single valued
    xi = np.random.RandomState(9).dirichlet(np.ones(nd + 1), size=4)[:, 1:]
    assert np.abs(hd.evaluate(d_h, xi) - space.evaluateAtPoints(g, common.physical_points(space, xi), curl=True)).max() < 1.0e-10
    # the divergence of a curl vanishes
    assert np.abs(hd.divergence(d_h, xi)).max() < 1.0e-9


def test_the_n1_interpolant_commutes_with_the_curl():
    """curl I_N1 f = I_RT1m (curl f) in 3D (same moment dofs) and the L2 projection of curl f onto P1 in 2D."""
    nd = 3
    space, m = _space(nd, "n1", 3)
    hd = FemTools.Hdiv_AffineOnSimplex(space.mesh, nd, "rt1m")
    f = lambda x: np.stack([np.sin(1.3 * x[..., 1] + 0.2) * np.cos(0.9 * x[..., 2]), np.cos(1.1 * x[..., 2] - 0.3) * x[..., 0] ** 2,
                            np.sin(0.7 * x[..., 0] + x[..., 1]) * np.cos(1.7 * x[..., 2])], axis=-1)
    def curl_f(x):
        # central differences of the exact field are not needed: differentiate by hand
        a, b, c, d, e = 1.3, 0.9, 1.1, 0.7, 1.7
        X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
        fx = np.sin(a * Y + 0.2) * np.cos(b * Z)
        fy = np.cos(c * Z - 0.3) * X ** 2
        fz = np.sin(d * X + Y) * np.cos(e * Z)
        dfz_dy = np.cos(d * X + Y) * np.cos(e * Z)
        dfy_dz = -c * np.sin(c * Z - 0.3) * X ** 2
        dfx_dz = -b * np.sin(a * Y + 0.2) * np.sin(b * Z)
        dfz_dx = d * np.cos(d * X + Y) * np.cos(e * Z)
        dfy_dx = 2 * X * np.cos(c * Z - 0.3)
        dfx_dy = a * np.cos(a * Y + 0.2) * np.cos(b * Z)
        return np.stack([dfz_dy - dfy_dz, dfx_dz - dfz_dx, dfy_dx - dfx_dy], axis=-1)
    dN = space.interpolate(f)
    d1 = hd.interpolate(lambda x: space.evaluateAtPoints(dN, x, curl=True))
    d2 = hd.interpolate(curl_f)
    scale = np.abs(d2).max()
    assert np.abs(d1 - d2).max() < 2.0e-7 * scale, np.abs(d1 - d2).max() / scale


def test_the_2d_n1_interpolant_commutes_with_the_curl():
    """2D: curl I f is, on every element, the L2 projection of curl f onto P1 (edge moments against P1, interior means)."""
    nd = 2
    space, m = _space(nd, "n1", 6)
    a, b, c = 1.3, 0.9, 1.1
    f = lambda x: np.stack([np.sin(a * x[..., 1] + 0.2) * np.cos(b * x[..., 0]), np.cos(c * x[..., 0] - 0.3) * x[..., 1] ** 2], axis=-1)
    curl_f = lambda x: -c * np.sin(c * x[..., 0] - 0.3) * x[..., 1] ** 2 - a * np.cos(a * x[..., 1] + 0.2) * np.cos(b * x[..., 0])
    dof = space.interpolate(f)
    xi, w = common.reference_rule(nd, 8)
    phi = np.column_stack([1.0 - xi.sum(axis=1), xi])
    Mq = np.einsum("q,qi,qj->ij", w, phi, phi)
    cq = curl_f(common.physical_points(space, xi))                                    # (nE, nQ)
    proj = np.linalg.solve(Mq, np.einsum("q,qi,eq->ie", w, phi, cq))                  # (3, nE)
    xt = np.random.RandomState(3).dirichlet(np.ones(3), size=4)
    P1 = np.einsum("ie,qi->eq", proj, xt)
    assert np.abs(space.curl(dof, xt[:, 1:]) - P1).max() < 1.0e-9


def _l2(space, field, exact, qdegree=8):
    nd = space.nSpace_global
    xi, w = common.reference_rule(nd, qdegree)
    detJ = np.abs(np.linalg.det(space.elementJacobians()))
    x = common.physical_points(space, xi)
    err = (field(xi) - exact(x)) ** 2
    return float(np.einsum("q,e,eq->", w, detJ, err.reshape(err.shape[0], err.shape[1], -1).sum(axis=-1)) ** 0.5)


def interpolation_errors(nd, family, n, perturb=0.2):
    space, _ = _space(nd, family, n, perturb)
    u_ex, _, c_ex = common.manufactured(nd)
    dof = space.interpolate(u_ex)
    eu = _l2(space, lambda xi: space.evaluate(dof, xi), u_ex)
    ec = _l2(space, lambda xi: space.curl(dof, xi), c_ex)
    return eu, ec


SIZES = {2: {"n1": (5, 9, 17, 33), "n2_1": (5, 9, 17, 33), "n2_2": (5, 9, 17, 33)},
         3: {"n1": (3, 5, 9, 13), "n2_1": (3, 5, 9, 13), "n2_2": (3, 5, 9, 13)}}


@pytest.mark.parametrize("nd,family", NDF)
def test_interpolation_rates_on_perturbed_meshes(nd, family):
    sizes = SIZES[nd][family]
    res = [interpolation_errors(nd, family, n) for n in sizes]
    h = [1.0 / (n - 1) for n in sizes]
    ru = [np.log(a[0] / b[0]) / np.log(ha / hb) for a, b, ha, hb in zip(res[:-1], res[1:], h[:-1], h[1:])]
    rc = [np.log(a[1] / b[1]) / np.log(ha / hb) for a, b, ha, hb in zip(res[:-1], res[1:], h[:-1], h[1:])]
    iu, ic, _ = common.IDEAL[family]
    print("interpolation", nd, family, "u", np.round(ru, 2), "curl", np.round(rc, 2))
    assert abs(ru[-1] - iu) < 0.2, (ru, rc)
    assert abs(rc[-1] - ic) < 0.2, (ru, rc)


@pytest.mark.parametrize("nd,family", NDF)
def test_l2_projection_rates_on_perturbed_meshes(nd, family):
    import scipy.sparse as sparse
    import scipy.sparse.linalg as splinalg
    u_ex, _, c_ex = common.manufactured(nd)
    sizes = SIZES[nd][family][:3]
    errs = []
    for n in sizes:
        space, _ = _space(nd, family, n)
        xi, w = common.reference_rule(nd, 8)
        detJ = np.abs(np.linalg.det(space.elementJacobians()))
        phi = space.getVectorBasisValues(xi)
        Me = np.einsum("q,e,eqid,eqjd->eij", w, detJ, phi, phi)
        be = np.einsum("q,e,eqid,eqd->ei", w, detJ, phi, u_ex(common.physical_points(space, xi))[..., :nd])
        l2g = space.dofMap.l2g
        nD = space.dofMap.nDOF
        A = sparse.coo_matrix((Me.ravel(), (np.repeat(l2g, l2g.shape[1], axis=1).ravel(), np.tile(l2g, (1, l2g.shape[1])).ravel())), shape=(nD, nD)).tocsc()
        b = np.zeros(nD)
        np.add.at(b, l2g, be)
        dof = splinalg.spsolve(A, b)
        errs.append(_l2(space, lambda xi_: space.evaluate(dof, xi_), u_ex))
    h = [1.0 / (n - 1) for n in sizes]
    rates = [np.log(a / b) / np.log(ha / hb) for a, b, ha, hb in zip(errs[:-1], errs[1:], h[:-1], h[1:])]
    print("L2 projection", nd, family, np.round(rates, 2))
    assert abs(rates[-1] - common.IDEAL[family][0]) < 0.2, rates
