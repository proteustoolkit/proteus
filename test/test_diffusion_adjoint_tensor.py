"""
The exterior diffusion-adjoint residual of the weak Dirichlet condition for a full (non-diagonal) diffusion tensor (C0
round 30, item c): the sparse-diffusion kernel ``updateExteriorElementBoundaryDiffusionAdjoint_sd`` gives
``-sigma (u - ub) (a n) . grad w dS``; the dense kernel ``updateExteriorElementBoundaryDiffusionAdjoint`` indexes the
tensor transposed and sums it over a free index (``n_I a_{J,I} grad_w_I``), which is right for isotropic and
diagonal ``a`` only. The dense kernel's test is a strict xfail until ``femIntegrals.c`` is fixed (it belongs to
another territory; see the round's handoff): remove the mark with the fix.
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


@pytest.mark.xfail(strict=True, reason="dense kernel in femIntegrals.c transposes the tensor (C0 r30 item c)")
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
    rng = np.random.RandomState(3)
    expect = np.zeros((1, nSpace + 1))
    n = common[-1]
    u, ub, sigma = common[5], common[6], common[4]
    for k in range(nQ):
        expect[0] -= sigma * (u[0, k] - ub[0, k]) * (grad_w[0, k] @ (a @ n[0, k])) * dS[0, k]
    aq = np.broadcast_to(a.ravel(), (1, nQ, nSpace * nSpace)).copy()
    res = np.zeros((1, nSpace + 1))
    cfemIntegrals.updateExteriorElementBoundaryDiffusionAdjoint(*common, aq, grad_w, dS, res)
    np.testing.assert_allclose(res, expect, rtol=1e-12)
