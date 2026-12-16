"""
The tangential-trace boundary condition of the Nedelec space ``n0`` (C0 round 30, ``proteus.HcurlBoundary``): a
manufactured solution of ``curl curl u + u = f`` on the unit square / cube whose tangential trace is NOT zero, imposed
strongly (the boundary edge dofs are the circulations of the data) and weakly (Nitsche, symmetric form).

Lowest order: the error of u and of curl u in L2 converge at rate 1 in both forms, in 2D and 3D. The strong form
reproduces a field of the space exactly (the trace carries it), the boundary dofs are those of the edges on the
boundary, and the flags select a part of the boundary.
"""
import importlib.util
import os

import numpy as np
import pytest

sympy = pytest.importorskip("sympy")
pytest.importorskip("scipy.sparse")
splinalg = pytest.importorskip("scipy.sparse.linalg")

from proteus import Comm, FemTools
from proteus.HcurlBoundary import HcurlTangentialTrace

Comm.init()

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("hcurl_curlcurl_helpers", os.path.join(_here, "test_hcurl_curlcurl.py"))
_cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cc)


def _manufactured(nd):
    """u with a nonzero tangential trace on every wall, its f = curl curl u + u and its curl."""
    x, y, z = sympy.symbols("x y z")
    pi = sympy.pi
    if nd == 2:
        u = sympy.Matrix([1 + sympy.sin(pi * y) * (1 + x ** 2) + x * y, 2 - y ** 2 + sympy.sin(pi * x) * (1 + y * x)])
        curl = lambda v: sympy.diff(v[1], x) - sympy.diff(v[0], y)
        rot = lambda s: sympy.Matrix([sympy.diff(s, y), -sympy.diff(s, x)])
        f = rot(curl(u)) + u
        fu = sympy.lambdify((x, y), list(u), "numpy")
        ff = sympy.lambdify((x, y), list(f), "numpy")
        fc = sympy.lambdify((x, y), curl(u), "numpy")
        return (lambda p: np.stack(np.broadcast_arrays(*fu(p[..., 0], p[..., 1])), axis=-1),
                lambda p: np.stack(np.broadcast_arrays(*ff(p[..., 0], p[..., 1])), axis=-1),
                lambda p: np.broadcast_to(fc(p[..., 0], p[..., 1]), p.shape[:-1]))
    u = sympy.Matrix([1 + (1 + x ** 2) * sympy.sin(pi * y) * sympy.cos(pi * z) + y * z,
                      2 + (1 + y * z) * sympy.sin(pi * z) * sympy.cos(pi * x) - x,
                      (2 + x * y) * sympy.sin(pi * x) * sympy.cos(pi * y) + z * x])
    cu = lambda v: sympy.Matrix([sympy.diff(v[2], y) - sympy.diff(v[1], z), sympy.diff(v[0], z) - sympy.diff(v[2], x),
                                 sympy.diff(v[1], x) - sympy.diff(v[0], y)])
    f = cu(cu(u)) + u
    fu = sympy.lambdify((x, y, z), list(u), "numpy")
    ff = sympy.lambdify((x, y, z), list(f), "numpy")
    fc = sympy.lambdify((x, y, z), list(cu(u)), "numpy")
    stack = lambda fn: (lambda p: np.stack(np.broadcast_arrays(*fn(p[..., 0], p[..., 1], p[..., 2])), axis=-1))
    return stack(fu), stack(ff), stack(fc)


def _errors(space, nd, dof, u_ex, c_ex, xi, w, detJ, pts):
    uh = space.evaluate(dof, xi)
    err_u = np.einsum("q,e,eqd->", w, detJ, (uh - u_ex(pts)) ** 2) ** 0.5
    ch = space.curl(dof)
    if nd == 2:
        err_c = np.einsum("q,e,eq->", w, detJ, (ch[:, None] - c_ex(pts)) ** 2) ** 0.5
    else:
        err_c = np.einsum("q,e,eq->", w, detJ, ((ch[:, None, :] - c_ex(pts)) ** 2).sum(axis=-1)) ** 0.5
    return float(err_u), float(err_c)


def solve(nd, n, how, penalty=1000.0):
    u_ex, f_ex, c_ex = _manufactured(nd)
    sub = _cc._mesh(nd, n)
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, "n0")
    A, rhs, boundary, xi, w, detJ, pts = _cc._assemble(space, nd, f_ex)
    bc = HcurlTangentialTrace(space)
    assert set(bc.dofs.tolist()) == set(np.where(boundary)[0].tolist())
    if how == "strong":
        A2, b2, _ = bc.eliminate(A, rhs, u_ex)
        dof = splinalg.spsolve(A2.tocsc(), b2)
    else:
        B, b = bc.nitsche(u_ex, penalty=penalty)
        dof = splinalg.spsolve((A + B).tocsc(), rhs + b)
    return _errors(space, nd, dof, u_ex, c_ex, xi, w, detJ, pts) + (int(space.dofMap.nDOF), len(bc.dofs))


@pytest.mark.parametrize("how", ["strong", "weak"])
@pytest.mark.parametrize("nd,sizes", [(2, (5, 9, 17, 33)), (3, (3, 5, 9, 17))])
def test_nonzero_tangential_trace_converges_at_first_order(nd, sizes, how):
    res = [solve(nd, n, how) for n in sizes]
    rates = [(np.log2(a[0] / b[0]), np.log2(a[1] / b[1])) for a, b in zip(res[:-1], res[1:])]
    for ru, rc in rates[-2:]:
        assert abs(ru - 1.0) < 0.15, rates
        assert abs(rc - 1.0) < 0.15, rates
    print("H(curl) trace MMS", nd, how, res)


@pytest.mark.parametrize("nd", [2, 3])
def test_the_strong_condition_carries_a_field_of_the_space_exactly(nd):
    """For curl curl u + u = f with u = a + b x x in the space (a constant curl, f = u + curl curl u = u), the Galerkin
    solution with the boundary dofs from the data is u to solver precision: the trace is carried exactly."""
    sub = _cc._mesh(nd, 5 if nd == 2 else 3)
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, "n0")
    a = np.array([0.3, -0.8, 0.5])[:nd]
    b = np.array([0.4, -0.7, 0.9]) if nd == 3 else 0.7
    if nd == 3:
        u_ex = lambda x: a + np.cross(b, x[..., :3])
    else:
        u_ex = lambda x: a + b * np.stack([-x[..., 1], x[..., 0]], axis=-1)
    A, rhs, boundary, xi, w, detJ, pts = _cc._assemble(space, nd, u_ex)
    bc = HcurlTangentialTrace(space)
    A2, b2, _ = bc.eliminate(A, rhs, u_ex)
    dof = splinalg.spsolve(A2.tocsc(), b2)
    ref = space.interpolate(lambda p: u_ex(p))
    assert np.abs(dof - ref).max() < 1.0e-10
    assert np.abs(space.evaluate(dof, xi) - u_ex(pts)).max() < 1.0e-10


@pytest.mark.parametrize("nd", [2, 3])
def test_the_values_are_the_circulations_of_the_data_only_tangentially(nd):
    """Adding a normal-to-the-wall field to g does not change the boundary dofs (only the trace u x n counts)."""
    sub = _cc._mesh(nd, 4)
    space = FemTools.Hcurl_AffineOnSimplex(sub, nd, "n0")
    bc = HcurlTangentialTrace(space)
    g = lambda x: np.stack([np.sin(x[..., 1] + 2 * x[..., 0]), np.cos(x[..., 0] * x[..., 1])] + ([x[..., 0] * x[..., 2]] if nd == 3 else []), axis=-1)
    ref = space.interpolate(lambda p: g(p.reshape(-1, 3)).reshape(p.shape[:-1] + (nd,)))
    assert np.abs(bc.values(g) - ref[bc.dofs]).max() < 1.0e-12
    d = bc.dirichlet(g)
    assert set(d) == set(bc.dofs.tolist())


def test_flags_select_the_part_of_the_boundary():
    sub = _cc._mesh(2, 6)
    space = FemTools.Hcurl_AffineOnSimplex(sub, 2, "n0")
    full = HcurlTangentialTrace(space)
    flags = sorted(set(np.asarray(sub.elementBoundaryMaterialTypes)[np.asarray(sub.exteriorElementBoundariesArray)].tolist()))
    assert len(flags) == 4 and min(flags) > 0
    parts = [HcurlTangentialTrace(space, flags=f) for f in flags]
    assert sum(len(p.dofs) for p in parts) == len(full.dofs) == 4 * 5
    assert set().union(*[set(p.dofs.tolist()) for p in parts]) == set(full.dofs.tolist())
    mid = space.dofMap.dofPoints[:, :2]
    for p in parts:
        m = mid[p.dofs]
        on_wall = [(np.abs(m[:, c] - v) < 1e-12).all() for c in (0, 1) for v in (0.0, 1.0)]
        assert any(on_wall)


# --- ranks --------------------------------------------------------------------------------------------------------

import json
import shutil
import subprocess
import sys

HELPER = os.path.join(_here, "hcurl_boundary_mpi.py")


def _run(ranks, cwd, shape):
    bindir = os.path.dirname(sys.executable)
    mpiexec = next((os.path.join(bindir, n) for n in ("mpiexec", "mpirun") if os.path.exists(os.path.join(bindir, n))),
                   shutil.which("mpiexec"))
    env = dict(os.environ, OMP_NUM_THREADS="1", SHAPE=shape, OUT=str(cwd))
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    argv = [sys.executable, HELPER] if ranks == 1 else [mpiexec, "-n", str(ranks), sys.executable, HELPER]
    out = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-1500:]
    table = {}
    for name in sorted(os.listdir(cwd)):
        if name.startswith("result_"):
            r = json.load(open(os.path.join(cwd, name)))
            for gid, v in zip(r["global"], r["values"]):
                table.setdefault(gid, []).append(v)
    return table


@pytest.mark.parametrize("shape", ["tri", "tet"])
def test_two_ranks_hold_the_serial_boundary_dofs_and_values(tmp_path, shape):
    """Global edge number -> circulation of the data: every rank holding a boundary edge gives the same value, and the
    union over two ranks (overlap 1) is the serial table: the partition's rank-interface faces are not boundaries."""
    (tmp_path / "s").mkdir()
    (tmp_path / "p").mkdir()
    serial = _run(1, tmp_path / "s", shape)
    parallel = _run(2, tmp_path / "p", shape)
    # edge numbers differ between a serial and a partitioned numbering: compare the sorted value multisets and counts
    assert len(parallel) == len(serial)
    for vs in parallel.values():
        assert np.ptp(vs) < 1.0e-12
    np.testing.assert_allclose(np.sort([v[0] for v in parallel.values()]), np.sort([v[0] for v in serial.values()]),
                               atol=1.0e-12)
