"""A weakly imposed Dirichlet condition on a coupled advective system: Kovasznay flow, Taylor-Hood (C0 round 30).

``Advection_DiagonalUpwind_Diffusion_*IPG_exterior`` used to read ``df(ci, ci)`` of every equation, and the continuity
equation (flux ``v``) has none: ``KeyError: ('df', 2, 2)``. Its exterior flux is now the interior flux n.f, the
unknowns it advects that are set weakly add their boundary adjoint term ``-sigma (v - g).n`` to it, and the flux
Jacobian carries the off-diagonal blocks (n.df(ci, cj)), so Newton on the coupled system is exact.

Pinned to the dolfinx solve of the same weak form (ymf's UFL, ``symmetric:10`` and ``symmetric:default`` on
``examples/kovasznay_flow.ymf``, C53 round 2, ymf#28: local Lax-Friedrichs advective flux; proteus's is Godunov's, and
the two agree to the digits below on these meshes). The nonsymmetric and incomplete forms do not converge in dolfinx
either, so they are not pinned.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "scripts", "ymf_run")
MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")

SPEC = '''
model:
  name: "Kovasznay"
  physical_model: {provenance: human_specified}
  strong_form:
    provenance: human_specified
    unknowns: [{name: v, rank: 1}, p]
    equation_formulation: "Navier-Stokes"
    equations:
      - "∇·(ρ v⊗v) − μΔv + ∇p = 0  in Ω"
      - "∇·v = 0  in Ω"
    domain: "Ω = [-0.5, 1.0] × [-0.5, 1.5]"
    boundary_regions: [{name: outer, where: "∂Ω"}]
    boundary_conditions:
      - {region: outer, variable: v, type: dirichlet, imposed: weak, PENALTY form: symmetric,
         formula: "(1 - exp(λx) cos(2πy), λ/(2π) exp(λx) sin(2πy))"}
    coefficients:
      ρ: {value: 1.0}
      μ: {value: 0.025}
      λ: "ρ/(2μ) - sqrt(ρ²/(4μ²) + 4π²)"
  weak_forms:
    - label: mixed
      provenance: human_specified
      derivation: "integrate by parts"
      solution_spaces: {trial: "H1² × L2", test: "H1_0² × L2"}
      bilinear: "..."
      linear: "..."
      stabilization_method: none
solution_paths:
  analytical:
    - name: exact
      provenance: human_specified
      method: closed_form
      solution:
        formula: |-
          v = (1 - exp(λx) cos(2πy), λ/(2π) exp(λx) sin(2πy))
          p = (1 - exp(2λx))/2
  discretizations:
    - name: taylor_hood
      provenance: human_specified
      from_weak_form: mixed
      finite_element: {velocity: {family: CG, order: 2}, pressure: {family: CG, order: 1}}
      mesh: {cells: [8, 16]}
      solver: {type: nonlinear, nonlinear_solver: newton, linear_solver: mumps, tolerance: 1.0e-10, max_iterations: 20}
'''

#: L2(v_0), L2(v_1), L2(p) modulo constants of dolfinx's weak solve, by cells
DOLFINX = {
    "symmetric:10": {8: (2.5662386e-02, 5.0905705e-03, 1.2339259e-02),
                     16: (3.2359416e-03, 5.1416999e-04, 1.3450185e-03)},
    "symmetric:default": {8: (2.5760688e-02, 5.2894204e-03, 1.3424807e-02),
                          16: (3.2412684e-03, 5.1704845e-04, 1.3703509e-03)},
}


def write_spec(tmp_path, kind):
    form, penalty = kind.split(":")
    text = SPEC.replace("PENALTY form: symmetric", ("penalty: %s, form: symmetric" % penalty)
                        if penalty != "default" else "form: symmetric")
    path = tmp_path / "kovasznay.ymf"
    path.write_text(text, encoding="utf-8")
    return path


def run(spec, outdir, ranks=1):
    pytest.importorskip("ymf.symbolic")
    pytest.importorskip("strictyaml")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    argv = [sys.executable, SCRIPT] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, SCRIPT]
    out = subprocess.run(argv + [str(spec), "--outdir", str(outdir)],
                         capture_output=True, text=True, timeout=900, env=env)
    table = {}
    for line in out.stdout.splitlines():
        words = line.split()
        if words[:1] and words[0].isdigit():
            nums = [float(w) for w in words[1:] if re.fullmatch(r"\d\.\d+e[-+]\d+", w)]
            table[int(words[0])] = tuple(nums)
    assert table, out.stdout[-2000:] + out.stderr[-2000:]
    return table


@pytest.mark.mumps("Taylor-Hood is solved through MUMPS")
@pytest.mark.parametrize("kind", ["symmetric:10", "symmetric:default"])
def test_weak_kovasznay_runs_and_matches_dolfinx(tmp_path, kind):
    table = run(write_spec(tmp_path, kind), tmp_path)
    for cells, want in DOLFINX[kind].items():
        for got, ref in zip(table[cells], want):
            assert got == pytest.approx(ref, rel=5e-3)


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.mumps("Taylor-Hood is solved through MUMPS")
def test_weak_kovasznay_on_two_ranks_is_the_serial_solve(tmp_path):
    serial = run(write_spec(tmp_path, "symmetric:10"), tmp_path / "r1")
    parallel = run(write_spec(tmp_path, "symmetric:10"), tmp_path / "r2", ranks=2)
    for cells in serial:
        for a, b in zip(serial[cells], parallel[cells]):
            assert b == pytest.approx(a, rel=1e-6)
