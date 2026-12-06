"""C5 part 7: ``pro run`` reads a Cartesian ``component`` and a ``part`` of the boundary for one ADR system (ymf 0.3.5's
``adr_problem``, ``ADRProblem._selector``) on a VECTOR problem: Kovasznay flow, Taylor-Hood, the velocity given on the
whole boundary three ways, each of which must be the same problem:

* ``whole``: one condition on ``v`` (the vector's formula), as the ymf example states it;
* ``components``: one condition per Cartesian component (``component: x``, ``component: y``), each a scalar formula;
* ``parts``: the x component stated on the part ``x = -0.5`` and, again, without a part (it holds on the rest: ymf's
  ``excluding``), the y component on the whole.

Their L2 errors agree to rounding on one rank and on two (the partition pinned), and the controls say the conditions
are applied: a wrong value on the part ``x = -0.5`` moves the error by orders of magnitude.
"""
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic")
pytest.importorskip("strictyaml")
numpy = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
X = "1 - exp(λx) cos(2πy)"
Y = "λ/(2π) exp(λx) sin(2πy)"
WHOLE = '''      - region: "outer"
        variable: v
        type: dirichlet
        formula: "(1 - exp(λx) cos(2πy), λ/(2π) exp(λx) sin(2πy))"
'''


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


def _conditions(x_part=X, wrong=None):
    """The velocity's conditions as ``components`` and ``parts`` state them."""
    return {
        "whole": WHOLE,
        "components": '      - {region: "outer", variable: v, type: dirichlet, component: x, formula: "%s"}\n'
                      '      - {region: "outer", variable: v, type: dirichlet, component: y, formula: "%s"}\n' % (X, Y),
        "parts": '      - {region: "outer", part: "x = -0.5", variable: v, type: dirichlet, component: x, formula: "%s"}\n'
                 '      - {region: "outer", variable: v, type: dirichlet, component: x, formula: "%s"}\n'
                 '      - {region: "outer", variable: v, type: dirichlet, component: y, formula: "%s"}\n'
                 % (wrong or X, X, Y),
    }


def _run(folder, name, text, ranks):
    """``pro run`` of taylor_hood at 8 and 16 cells in ``folder``: the process and the archive it writes."""
    folder.mkdir()
    spec = folder / (name + ".ymf")
    base = open(os.path.join(HERE, "kovasznay_vector.ymf"), encoding="utf-8").read()
    assert WHOLE in base
    spec.write_text(base.replace(WHOLE, text), encoding="utf-8")
    command = [sys.executable, "-m", "proteus.cli", "run", str(spec), "--discretization", "taylor_hood", "--cells", "8",
               "16", "--outdir", str(folder)]
    if ranks > 1:
        command = [_mpiexec(), "-n", str(ranks)] + command
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    ran = subprocess.run(command, cwd=str(folder), capture_output=True, text=True, timeout=600, env=env)
    return ran, folder / (name + ".archive.ymf")


def _errors(ran, archive):
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    from ymf import closure
    doc, outputs, _ = closure.load(str(archive), check_state=False)
    found = [outputs[key]["verification"]["l2_errors"] for key, name, _ in closure.planned_outputs(doc)
             if name == "taylor_hood"]
    assert len(found) == 2
    return numpy.array([[e["v_0"], e["v_1"], e["p"]] for e in found])


@pytest.mark.parametrize("ranks", [1, 2])
def test_components_and_parts_are_the_whole_condition(tmp_path, ranks):
    if ranks > 1 and _mpiexec() is None:
        pytest.skip("mpiexec not available")
    texts = _conditions()
    errors = {name: _errors(*_run(tmp_path / name, name, texts[name], ranks)) for name in ("whole", "components", "parts")}
    assert errors["whole"][1, 0] < errors["whole"][0, 0] / 5                       # it converges (rate 3.1 in v_0)
    for name in ("components", "parts"):
        assert numpy.allclose(errors[name], errors["whole"], rtol=1e-9, atol=0.0), (name, errors[name], errors["whole"])


def test_a_condition_on_part_of_the_boundary_is_applied(tmp_path):
    """The control: the part x = -0.5 states 0 for the x component, the rest of the boundary the exact one."""
    whole = _errors(*_run(tmp_path / "whole", "whole", _conditions()["whole"], 1))
    wrong = _errors(*_run(tmp_path / "wrong", "wrong", _conditions(wrong="0.0")["parts"], 1))
    print("v_0 error, 16 cells: exact %.4e, 0 on x = -0.5: %.4e" % (whole[1, 0], wrong[1, 0]))
    assert float(wrong[1, 0]) > 20 * float(whole[1, 0])
