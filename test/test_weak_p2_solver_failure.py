"""A solve whose Newton step failed is not returned as a result (C0 round 30, C53 round 2 finding).

The unit-square Poisson problem of the weak Dirichlet tests, P2, ``symmetric`` form with the flux's own penalty (2/h):
the Nitsche term is under the P2 coercivity threshold, the operator is indefinite, and ``linear_solver: petsc`` (PETSc's
GMRES+ILU(0)) stagnates (``DIVERGED_MAX_IT`` at 1000 iterations from 32 cells on; with a stated penalty 3 or 4 even at
16 cells, 6 and above it is fine). Newton ended the step as failed, retried, and ``ADRProblem.run`` returned the error
of the last iterate as if it were a solution: ymf's table showed 7.446e-06 at 32 cells and 1.552e-05 at 64 where a
direct solve gives 5.132e-06 and 5.919e-07 (ymf/dolfinx agree with the direct solve: C53 round 2). The cause is the
solver, not the form: the first two meshes agree with ymf, and so does the whole table under MUMPS.

``run`` now raises :class:`ADRProblem.SolveFailed`, with Newton's end state and the Krylov reason.
"""
import pytest

from proteus import ADRProblem

import test_weak_dirichlet_adr as base


@pytest.fixture(autouse=True)
def in_a_scratch_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


P2 = {"u": ("CG", 2)}


def solve(cells, linear_solver, **kind):
    return ADRProblem.run(base.poisson("weak", form="symmetric", **kind), P2, cells,
                          linear_solver=linear_solver, quadrature=5)[2]["u"]


@pytest.mark.mumps("the direct solve is MUMPS")
def test_the_direct_solve_of_the_default_penalty_converges_at_third_order():
    errors = [solve(c, "mumps") for c in (16, 32, 64)]
    assert errors[0] / errors[1] > 7.5 and errors[1] / errors[2] > 7.5
    assert errors[1] == pytest.approx(9.4918e-05, rel=1e-3)


def test_a_krylov_solve_that_stagnates_is_not_a_result():
    with pytest.raises(ADRProblem.SolveFailed) as info:
        solve(32, "petsc")
    assert "DIVERGED" in str(info.value) and "Newton ended" in str(info.value)


def test_a_krylov_solve_that_converges_is_still_a_result():
    """The strong enough penalty 10: ILU(0) GMRES converges, and its answer is the direct solve's to the Krylov tolerance."""
    assert solve(16, "petsc", penalty=10.0) < 2e-3
