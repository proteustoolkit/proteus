"""Run a script (the hot start harness) and dump each model's solver state as a hot start sees it, keyed by element
and exterior face, for test_hotstart_repartition.py.

    STATE_DUMP=write|read STATE_DUMP_PREFIX=/abs/prefix python state_repartition_dump.py script.py args...

``write``: at every archiveSolverState (the last call, the final step, wins); ``read``: right after a hot start put
the state back (``_applySolverState``). One ``<prefix>_<model>_r<rank>.npz`` per model and rank: the element keys, the
exterior face keys and the cut-face mask, and every array of the state in the layout keyed by element (dofs and
unknowns as ``dof[l2g]``), named ``<item>||<space>``."""
import os
import runpy
import sys

import numpy

when, prefix = os.environ["STATE_DUMP"], os.environ["STATE_DUMP_PREFIX"]
sys.argv = sys.argv[1:]

from mpi4py import MPI  # noqa: E402
from proteus import NumericalSolution as NS  # noqa: E402
from proteus import StateRepartition as SR  # noqa: E402

rank = MPI.COMM_WORLD.rank


def dump(self, model):
    lm = model.levelModelList[-1]
    states, hints = [], {}
    for owner, obj in self._solver_state_owners(model):
        st = obj.state()
        if st is None:
            continue
        states.append((owner, st))
        hints[owner] = getattr(obj, "state_spaces", lambda: {})()
    spaces, layouts = SR.classify(lm, states, hints.get)
    out = {"elements": SR.input_elements(lm), "nOwned": numpy.array([lm.mesh.nElements_owned])}
    out["xkeys"] = SR.exterior_keys(lm, out["elements"])
    out["cut"] = SR._cut_faces(lm)
    for owner, st in states:
        for k, v in st.items():
            item = "%s/a.%s" % (owner, k) if isinstance(v, numpy.ndarray) else "%s/s.%s" % (owner, k)
            space = spaces.get(item, "S")
            arr = layouts.get(SR.LAYOUT_PREFIX + item, numpy.asarray(v))
            if space == "Qflat":
                arr = arr.reshape(lm.mesh.nElements_global, -1)
            out["%s||%s" % (item, space)] = arr
    numpy.savez("%s_%s_r%d.npz" % (prefix, model.name, rank), **out)


if when == "write":
    original = NS.NS_base.archiveSolverState

    def archive(self, model, index, tCount):
        dump(self, model)
        return original(self, model, index, tCount)
    NS.NS_base.archiveSolverState = archive
else:
    original = NS.NS_base._applySolverState

    def apply(self, model, index):
        result = original(self, model, index)
        dump(self, model)
        return result
    NS.NS_base._applySolverState = apply
runpy.run_path(sys.argv[0], run_name="__main__")
