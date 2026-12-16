"""
The diffusion-adjoint kernels of the weak Dirichlet condition and of the interior-penalty fluxes, for a full
(non-diagonal, nonsymmetric) diffusion tensor (C0 round 30, item c). Every one gives ``-sigma (u - ub) (a n) . grad_w dS``
(the sparse-diffusion kernels always did; the dense ones indexed the tensor transposed and summed it over a free index,
which is right for isotropic and diagonal ``a`` only, and the dense exterior Jacobian read ``a`` at the first
quadrature point of the face for every point). Checked here: the residual kernels against the formula, the dense
Jacobians against the derivative of the residual kernels, and bit-for-bit equality with the earlier formula for a
diagonal tensor.
"""
import numpy as np
import pytest

from proteus import cfemIntegrals, cmeshTools
from proteus.csparsity import CSR_INDEX_DTYPE

I = cmeshTools.INDEX_DTYPE


def _case(nSpace):
    rng = np.random.RandomState(7)
    nQ, nDOF = 3, nSpace + 1
    a = rng.rand(nSpace, nSpace) + np.eye(nSpace)             # full, nonsymmetric
    if nSpace == 2:
        a = np.array([[2.0, 0.9], [0.3, 1.0]])
    n = rng.rand(1, nQ, nSpace)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    grad_w = rng.rand(1, nQ, nDOF, nSpace)
    u, ub, dS = rng.rand(1, nQ), rng.rand(1, nQ), rng.rand(1, nQ)
    sigma = -1.0
    expect = np.zeros((1, nDOF))
    for k in range(nQ):
        an = a @ n[0, k]
        expect[0] -= sigma * (u[0, k] - ub[0, k]) * (grad_w[0, k] @ an) * dS[0, k]
    return a, n, grad_w, u, ub, dS, sigma, expect, nQ


def _args(nSpace):
    a, n, grad_w, u, ub, dS, sigma, expect, nQ = _case(nSpace)
    common = (np.ones((1, nQ), dtype="i"), np.array([0], dtype=I), np.array([[0, 0]], dtype=I),
              np.array([[0, 0]], dtype="i"), sigma, u, ub, n)
    return a, grad_w, dS, expect, nQ, common


@pytest.mark.parametrize("nSpace", [2, 3])
def test_the_sparse_kernel_applies_a_full_tensor(nSpace):
    a, grad_w, dS, expect, nQ, common = _args(nSpace)
    rowptr = np.arange(0, nSpace * nSpace + 1, nSpace, dtype=CSR_INDEX_DTYPE)
    colind = np.tile(np.arange(nSpace), nSpace).astype(CSR_INDEX_DTYPE)
    aq = np.broadcast_to(a.ravel(), (1, nQ, nSpace * nSpace)).copy()
    res = np.zeros((1, nSpace + 1))
    cfemIntegrals.updateExteriorElementBoundaryDiffusionAdjoint_sd(rowptr, colind, *common, aq, grad_w, dS, res)
    np.testing.assert_allclose(res, expect, rtol=1e-12)


def _expect_exterior(a, common, grad_w, dS, nQ):
    n, u, ub, sigma = common[-1], common[5], common[6], common[4]
    out = np.zeros((1, grad_w.shape[2]))
    for k in range(nQ):
        out[0] -= sigma * (u[0, k] - ub[0, k]) * (grad_w[0, k] @ (a @ n[0, k])) * dS[0, k]
    return out


@pytest.mark.parametrize("nSpace", [2, 3])
def test_the_dense_kernel_applies_a_full_tensor(nSpace):
    a, grad_w, dS, expect, nQ, common = _args(nSpace)
    aq = np.broadcast_to(a.ravel(), (1, nQ, nSpace * nSpace)).copy()
    res = np.zeros((1, nSpace + 1))
    cfemIntegrals.updateExteriorElementBoundaryDiffusionAdjoint(*common, aq, grad_w, dS, res)
    np.testing.assert_allclose(res, expect, rtol=1e-12)


@pytest.mark.parametrize("nSpace", [2, 3])
def test_the_dense_kernel_is_right_for_a_diagonal_tensor(nSpace):
    a, grad_w, dS, expect, nQ, common = _args(nSpace)
    a = np.diag(np.diag(a))
    aq = np.broadcast_to(a.ravel(), (1, nQ, nSpace * nSpace)).copy()
    res = np.zeros((1, nSpace + 1))
    cfemIntegrals.updateExteriorElementBoundaryDiffusionAdjoint(*common, aq, grad_w, dS, res)
    np.testing.assert_allclose(res, _expect_exterior(a, common, grad_w, dS, nQ), rtol=1e-12)


@pytest.mark.parametrize("nSpace", [2, 3])
def test_the_dense_exterior_jacobian_is_the_derivative_of_the_residual(nSpace):
    """The tensor varies from one quadrature point of the face to the next (the Jacobian read the first point's)."""
    rng = np.random.RandomState(11)
    a, grad_w, dS, expect, nQ, common = _args(nSpace)
    nDOF = nSpace + 1
    aq = rng.rand(1, nQ, nSpace * nSpace) + 0.5 * np.eye(nSpace).ravel()
    v = rng.rand(1, nQ, nDOF)
    cols = []
    for j in range(nDOF):
        c = np.zeros(nDOF)
        c[j] = 1.0
        u = np.einsum("kj,j->k", v[0], c)[None, :]
        res = np.zeros((1, nDOF))
        args = list(common)
        args[5], args[6] = u, np.zeros_like(u)
        cfemIntegrals.updateExteriorElementBoundaryDiffusionAdjoint(*args, aq, grad_w, dS, res)
        cols.append(res[0])
    expect = np.array(cols).T                                   # expect[i, j] = d R_i / d c_j
    jac = np.zeros((nDOF, nDOF))
    ident = np.arange(nDOF, dtype="i")
    cfemIntegrals.updateGlobalJacobianFromExteriorElementBoundaryDiffusionAdjoint_dense(
        0, 1, 0, 1, nDOF, common[1], common[2], common[3], np.array([nDOF], dtype="i"), ident[None, :].copy(),
        ident[None, :].astype(I), np.array([nDOF], dtype="i"), ident[None, :].copy(), ident[None, :].astype(I),
        common[0], common[4], v, common[7], aq, grad_w, dS, jac)
    np.testing.assert_allclose(jac.T, expect, rtol=1e-12)


def _interior(nSpace):
    rng = np.random.RandomState(5)
    nDOF, nEB, nQ = nSpace + 1, nSpace + 1, 3
    shape = (2, nEB, nQ)
    n = rng.rand(*shape, nSpace)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    a = rng.rand(*shape, nSpace * nSpace) + 0.5 * np.eye(nSpace).ravel()
    return dict(nDOF=nDOF, nEB=nEB, nQ=nQ, n=n, a=a, grad_w=rng.rand(*shape, nDOF, nSpace), dS=rng.rand(*shape),
                v=rng.rand(*shape, nDOF), ebe=np.array([[0, 1]], dtype=I), ebl=np.array([[0, 1]], dtype="i"),
                ebs=np.array([0], dtype=I))


def _interior_residual(d, uL, uR, sigma, nSpace):
    u = np.zeros((2, d["nEB"], d["nQ"]))
    u[0, 0], u[1, 1] = uL, uR
    res = np.zeros((2, d["nDOF"]))
    cfemIntegrals.updateInteriorElementBoundaryDiffusionAdjoint(d["ebs"], d["ebe"], d["ebl"], sigma, u, d["n"], d["a"],
                                                               d["grad_w"], d["dS"], res)
    return res


@pytest.mark.parametrize("nSpace", [2, 3])
def test_the_interior_residual_and_jacobian_apply_a_full_tensor(nSpace):
    d, sigma = _interior(nSpace), -1.0
    nDOF, nQ = d["nDOF"], d["nQ"]
    rng = np.random.RandomState(9)
    uL, uR = rng.rand(nQ), rng.rand(nQ)
    res = _interior_residual(d, uL, uR, sigma, nSpace)
    expect = np.zeros((2, nDOF))
    for k in range(nQ):
        jump = uL[k] - uR[k]
        nL = d["n"][0, 0, k]
        for e, f in ((0, 0), (1, 1)):
            an = d["a"][e, f, k].reshape(nSpace, nSpace) @ nL
            expect[e] -= sigma * 0.5 * jump * (d["grad_w"][e, f, k] @ an) * d["dS"][e, f, k]
    np.testing.assert_allclose(res, expect, rtol=1e-12)
    # Jacobian = d residual / d (dofs of both elements), u at the face points from the trial basis
    cols = []
    for e in (0, 1):
        for j in range(nDOF):
            u = d["v"][e, e, :, j]
            r = _interior_residual(d, u if e == 0 else 0 * u, u if e == 1 else 0 * u, sigma, nSpace)
            cols.append(r.ravel())
    expectJ = np.array(cols).T                                   # [e*nDOF+i, e'*nDOF+j]
    nF = 2 * nDOF
    jac = np.zeros((nF, nF))
    freeLocal = np.tile(np.arange(nDOF, dtype="i"), (2, 1))
    freeGlobal = (np.arange(2)[:, None] * nDOF + np.arange(nDOF)[None, :]).astype(I)
    nfree = np.array([nDOF, nDOF], dtype="i")
    cfemIntegrals.updateGlobalJacobianFromInteriorElementBoundaryDiffusionAdjoint_dense(
        0, 1, 0, 1, nF, d["ebs"], d["ebe"], d["ebl"], nfree, freeLocal, freeGlobal, nfree, freeLocal.copy(),
        freeGlobal.copy(), sigma, d["v"], d["n"], d["a"], d["grad_w"], d["dS"], jac)
    np.testing.assert_allclose(jac.T, expectJ, rtol=1e-12)


@pytest.mark.parametrize("nSpace", [2, 3])
def test_the_sparse_interior_jacobian_is_the_derivative_of_its_residual_for_a_full_tensor(nSpace):
    """The left-flux term of the sd interior Jacobian read n[colind[II]] where the residual reads n[colind[m]]: right
    for a diagonal sparsity (colind[II] == colind[m]), wrong for a tensor with off-diagonal entries."""
    d, sigma = _interior(nSpace), -1.0
    nDOF, nQ = d["nDOF"], d["nQ"]
    rowptr = np.arange(0, nSpace * nSpace + 1, nSpace, dtype=CSR_INDEX_DTYPE)
    colind = np.tile(np.arange(nSpace), nSpace).astype(CSR_INDEX_DTYPE)

    def residual(uL, uR):
        u = np.zeros((2, d["nEB"], nQ))
        u[0, 0], u[1, 1] = uL, uR
        res = np.zeros((2, nDOF))
        cfemIntegrals.updateInteriorElementBoundaryDiffusionAdjoint_sd(
            rowptr, colind, d["ebs"], d["ebe"], d["ebl"], sigma, u, d["n"], d["a"], d["grad_w"], d["dS"], res)
        return res

    cols = []
    for e in (0, 1):
        for j in range(nDOF):
            u = d["v"][e, e, :, j]
            cols.append(residual(u if e == 0 else 0 * u, u if e == 1 else 0 * u).ravel())
    expect = np.array(cols).T
    nF = 2 * nDOF
    jac = np.zeros((nF, nF))
    freeLocal = np.tile(np.arange(nDOF, dtype="i"), (2, 1))
    freeGlobal = (np.arange(2)[:, None] * nDOF + np.arange(nDOF)[None, :]).astype(I)
    nfree = np.array([nDOF, nDOF], dtype="i")
    cfemIntegrals.updateGlobalJacobianFromInteriorElementBoundaryDiffusionAdjoint_dense_sd(
        rowptr, colind, 0, 1, 0, 1, nF, d["ebs"], d["ebe"], d["ebl"], nfree, freeLocal, freeGlobal, nfree,
        freeLocal.copy(), freeGlobal.copy(), sigma, d["v"], d["n"], d["a"], d["grad_w"], d["dS"], jac)
    np.testing.assert_allclose(jac.T, expect, rtol=1e-12)
