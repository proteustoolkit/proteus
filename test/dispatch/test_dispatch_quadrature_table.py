"""The cut-cell (``useExact``) quadrature degree is one table, per order of the velocity space (C0 round 33).

``DispatchTable.QUADRATURE_ORDER_EXACT`` is ``{1: 6, 2: 6}`` and ``TwoPhaseFlowProblem.FESpace`` reads it: before, the two
repeated the literal 6 (the table's was one number for every order). Degree 7 for P2, which makes the order-4 fit of RANS2P's
``gf_s`` exact (decided 2026-12-16, D1), is not reachable by this table alone: the kernels are instantiated for the point
counts of ``ModelFactory.h`` and ``MixedModelFactory.h``, and a degree-7 rule (16 points on a triangle, 7 on a segment) is not
among them (``abort()`` in ``chooseAndAllocateDiscretization``). The last test pins that, so the day the instantiations exist
it fails and says to set the entry.
"""
import copy
import os
import types

import pytest

pytest.importorskip("ymf.explicit")

from proteus import DispatchTable as table  # noqa: E402
from proteus.Dispatch import DispatchError, dispatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DISC = "level_set_five"


def test_the_exact_degree_is_a_table_per_order():
    assert set(table.QUADRATURE_ORDER_EXACT) == set(table.QUADRATURE_ORDER) == {1, 2}
    assert all(isinstance(v, int) and v >= table.QUADRATURE_ORDER[k] for k, v in table.QUADRATURE_ORDER_EXACT.items())


def _fe_space(model, useExact):
    from proteus.TwoPhaseFlow import TwoPhaseFlowProblem as tp
    from proteus.TwoPhaseFlow.utils import Parameters
    stub = object.__new__(getattr(Parameters, model))
    problem = types.SimpleNamespace(domain=types.SimpleNamespace(nd=2), SystemNumerics=types.SimpleNamespace(useExact=useExact),
                                    SystemPhysics=types.SimpleNamespace(modelDict={"flow": stub}))
    space = tp.FESpace(problem)
    space.setFESpace()
    return space


@pytest.mark.parametrize("model,order", [("ParametersModelRANS2P", 1), ("ParametersModelRANS3PF", 2)])
def test_twophaseflow_reads_the_table(model, order):
    space = _fe_space(model, True)
    assert space.velSpaceOrder == order
    degree = table.QUADRATURE_ORDER_EXACT[order]
    assert (space.elementQuadrature.order, space.elementBoundaryQuadrature.order) == (degree, degree)
    space = _fe_space(model, False)
    assert space.elementQuadrature.order == table.QUADRATURE_ORDER[order]


@pytest.fixture(scope="module")
def spec():
    from ymf.closure import load, plain
    doc, _, _ = load(os.path.join(HERE, "dambreak_short.ymf"))
    return plain(doc)


def _exact(spec, degree=None):
    doc = copy.deepcopy(spec)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISC)
    flow = next(s for s in entry["subproblems"] if s["name"] == "flow")
    flow["proteus"] = dict(flow.get("proteus") or {}, useExact="true")
    if degree is not None:
        entry["quadrature"] = {"degree": degree}
    return doc


def test_a_dispatched_cut_cell_run_has_the_tables_degree_in_every_model(spec):
    found = dispatch(_exact(spec), DISC)
    assert {m.numerics["quadrature_order"] for m in found.models} == {table.QUADRATURE_ORDER_EXACT[1]}
    assert dispatch(spec, DISC).models[0].numerics["quadrature_order"] == table.QUADRATURE_ORDER[1]


def test_a_stated_degree_other_than_the_tables_is_refused_naming_the_order(spec):
    stated = table.QUADRATURE_ORDER_EXACT[1]
    assert {m.numerics["quadrature_order"] for m in dispatch(_exact(spec, stated), DISC).models} == {stated}
    with pytest.raises(DispatchError, match=r"states quadrature degree 4, and cut-cell integration \(useExact\) integrates with "
                                            r"degree %d for order 1 spaces: state %d" % (stated, stated)):
        dispatch(_exact(spec, 4), DISC)


def test_degree_7_is_not_instantiated_by_the_kernels():
    """The blocker of D1, measured: the table cannot say 7 while this holds (the model factory aborts the process)."""
    import subprocess
    import sys
    code = ("from proteus import FemTools as ft\n"
            "from proteus.kernels.cCLSVOF import cCLSVOF_base as CLSVOF_base\n"
            "import sys\n"
            "degree = int(sys.argv[1])\n"
            "nq = len(ft.SimplexGaussQuadrature(2, degree).points); nb = len(ft.SimplexGaussQuadrature(1, degree).points)\n"
            "CLSVOF_base(2, nq, 3, 3, 3, nb, 0)\n")
    def built(degree):
        return subprocess.run([sys.executable, "-c", code, str(degree)], capture_output=True, text=True,
                              timeout=600, env=dict(os.environ, OMP_NUM_THREADS="1")).returncode == 0
    assert built(table.QUADRATURE_ORDER_EXACT[1]) and built(6)
    assert not built(7), "degree 7 is instantiated now: set QUADRATURE_ORDER_EXACT[2] to 7 (D1) and drop this test"
