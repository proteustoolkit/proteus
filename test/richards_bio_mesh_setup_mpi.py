#!/usr/bin/env python
"""Build a bio deck's (bio2d FCT, WRR_draft 2d/3d) mesh and models (NS_base.__init__, no time stepping) and print RESULT {json}; run by test_richards_bio_decks_parallel.py."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DECK_DIR = os.path.join(HERE, "richards", os.environ.get("DECK", "bio2d_FCT").replace(":", "/"))
sys.path.insert(0, DECK_DIR)
from proteus import Comm, NumericalSolution, default_s, defaults, runtime
import importlib
# the deck's own p / n modules (bio2d_convergence_{p,n}, Bioswales3d_{p,n}, ...)
_stem = [f[:-5] for f in os.listdir(DECK_DIR) if f.endswith("_p.py")][0]
p = importlib.import_module(_stem + "_p")
n = importlib.import_module(_stem + "_n")
from mpi4py import MPI
p.name = "bio"
system = defaults.System_base(); system.name = "bio"; system.sList = [default_s]; system.tnList = [0.0, 1.0e-8]
ns = NumericalSolution.NS_base(system, [p], [n], system.sList, runtime.RunOptions())
mesh = ns.modelList[0].levelModelList[-1].mesh
mc = Comm.get().comm.tompi4py()
tot = mc.allreduce(int(mesh.nNodes_owned), MPI.SUM)
if Comm.get().rank() == 0:
    print("RESULT " + json.dumps(dict(ranks=Comm.get().size(), nodes=tot, polyfile=str(p.domain.polyfile))), flush=True)
