#!/usr/bin/env python
"""Build the bio2d FCT deck's mesh and models (NS_base.__init__, no time stepping) and print RESULT {json}; run by test_richards_bio_decks_parallel.py."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "richards", os.environ.get("DECK", "bio2d_FCT").replace(":", "/")))
from proteus import Comm, NumericalSolution, default_s, defaults, runtime
import bio2d_convergence_p as p
import bio2d_convergence_n as n
from mpi4py import MPI
p.name = "bio"
system = defaults.System_base(); system.name = "bio"; system.sList = [default_s]; system.tnList = [0.0, 1.0e-8]
ns = NumericalSolution.NS_base(system, [p], [n], system.sList, runtime.RunOptions())
mesh = ns.modelList[0].levelModelList[-1].mesh
mc = Comm.get().comm.tompi4py()
tot = mc.allreduce(int(mesh.nNodes_owned), MPI.SUM)
if Comm.get().rank() == 0:
    print("RESULT " + json.dumps(dict(ranks=Comm.get().size(), nodes=tot, polyfile=str(p.domain.polyfile))), flush=True)
