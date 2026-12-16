"""A zero pivot in the preconditioner of one linear solve does not poison the later solves (C0 round 32).

PETSc keeps a factorization failure (ILU(0) zero pivot; the block ILU of ASM and block Jacobi in parallel) in the PC and
in the factor, and a later ``setUp`` with a good matrix does not clear it: ``KSPSolve`` then returns
``DIVERGED_PCSETUP_FAILED`` and x = inf before doing anything.  A Richards step whose Newton iterates diverged far enough to
make a zero pivot therefore failed every retry (the retry saw NaN at its first Newton iterate and the run ended at
u = inf: WRR_draft seepage/input/2d, serial, ILU, T = 1e-3).  ``KSP_petsc4py.prepare`` now resets a PC whose last
set up failed, so the next set up is a fresh one.
"""
import numpy as np
import pytest
from petsc4py import PETSc

from proteus import LinearSolvers, superluWrappers
from proteus.LinearAlgebraTools import ParMat_petsc4py, ParVec_petsc4py

GOOD = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])
ZERO_PIVOT = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0]])


class _Coefficients(object):
    nullSpace = 'NoNullSpace'


class _Pde(object):
    coefficients = _Coefficients()


def _solver(preconditioner=None, options=None):
    n = 3
    rowptr = np.array([0, 3, 6, 9], 'i')  # dense 3 x 3 pattern, so both matrices have the same one
    colind = np.array([0, 1, 2] * 3, 'i')
    nzval = GOOD.ravel().copy()
    L = superluWrappers.SparseMatrix(n, n, 9, nzval, colind, rowptr)
    par_L = ParMat_petsc4py(L, 1, n, n, 0, np.arange(n, dtype='i'), pde=_Pde())
    solver = LinearSolvers.KSP_petsc4py(L, par_L, rtol_r=1.0e-10, atol_r=1.0e-14, maxIts=50,
                                        Preconditioner=preconditioner, prefix='kspfail_')
    return solver, L, par_L


def _vec(values):
    n = len(values)
    v = ParVec_petsc4py(np.array(values, 'd'), 1, n, n, 0, np.arange(n, dtype='i'))
    return v


def _solve(solver, par_L, dense, b):
    csr = par_L.csr_rep
    csr[2][:] = dense.ravel()
    par_L.csr_rep_local[2][:] = dense.ravel()
    solver.prepare()
    par_b, par_u = _vec(b), _vec(np.zeros(3))
    solver.solve(par_u.proteus_array, b=par_b.proteus_array, par_u=par_u, par_b=par_b)
    return np.array(par_u.proteus_array), solver.ksp.getConvergedReason()


@pytest.fixture(autouse=True)
def ilu_options():
    options = PETSc.Options()
    options['kspfail_ksp_type'] = 'gmres'
    options['kspfail_pc_type'] = 'ilu'  # petsc_ASM sets its own type
    yield
    for key in ('kspfail_ksp_type', 'kspfail_pc_type', 'kspfail_sub_pc_type', 'kspfail_sub_pc_factor_levels'):
        if options.hasName(key):
            options.delValue(key)


def test_the_matrix_with_a_zero_pivot_is_the_failure_this_test_needs():
    solver, L, par_L = _solver()
    u, reason = _solve(solver, par_L, ZERO_PIVOT, [1.0, 2.0, 3.0])
    assert reason == PETSc.KSP.ConvergedReason.DIVERGED_PCSETUP_FAILED
    assert not np.isfinite(u).all()


@pytest.mark.parametrize("preconditioner", [None, LinearSolvers.petsc_ASM], ids=["default_ilu", "petsc_ASM"])
def test_a_good_matrix_after_a_zero_pivot_is_solved(preconditioner):
    PETSc.Options()['kspfail_sub_pc_type'] = 'ilu'
    PETSc.Options()['kspfail_sub_pc_factor_levels'] = 0
    solver, L, par_L = _solver(preconditioner)
    b = np.array([1.0, 2.0, 3.0])
    u, reason = _solve(solver, par_L, GOOD, b)
    assert reason > 0 and np.allclose(GOOD @ u, b)
    _, reason = _solve(solver, par_L, ZERO_PIVOT, b)
    assert reason == PETSc.KSP.ConvergedReason.DIVERGED_PCSETUP_FAILED
    u, reason = _solve(solver, par_L, GOOD, b)  # the retry of a failed step
    assert reason > 0, "the preconditioner kept the failure of the previous set up"
    assert np.isfinite(u).all() and np.allclose(GOOD @ u, b)
