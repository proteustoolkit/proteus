#!/usr/bin/env python
"""Run a bio2d deck (env DECK, ':' for '/') to T=TEND (default 1e-3, seepage face off) with a DIRECT linear solve and print RESULT {json};
run by test_richards_bio_decks_parallel.py. The decks' own solve is ILU/ASM at linTolFac 1e-3, which is partition dependent."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DECK_DIR = os.path.join(HERE, "richards", os.environ.get("DECK", "bio2d_FCT").replace(":", "/"))
sys.path.insert(0, DECK_DIR)
import importlib
import numpy as np
from proteus import Comm, NumericalSolution, default_s, defaults, runtime
from petsc4py import PETSc
_stem = [f[:-5] for f in os.listdir(DECK_DIR) if f.endswith("_p.py")][0]  # bio2d_convergence, Bioswales3d, ...
p = importlib.import_module(_stem + "_p")
n = importlib.import_module(_stem + "_n")
from mpi4py import MPI
comm = Comm.get()
p.name = "bio"
p.useSeepageFace = False
o = PETSc.Options()
o.setValue("ksp_type", "preonly"); o.setValue("pc_type", "lu")
o.setValue("pc_factor_mat_solver_type", "superlu_dist" if comm.size() > 1 else "superlu")
tend = float(os.environ.get("TEND", "1.0e-3"))
system = defaults.System_base(); system.name = "bio"; system.sList = [default_s]
system.tnList = [0.0, 1.0e-8] + [tend * (i + 1) / 5 for i in range(5)]
ns = NumericalSolution.NS_base(system, [p], [n], system.sList, runtime.RunOptions())
ns.calculateSolution("bio")
lm = ns.modelList[0].levelModelList[-1]
nO = lm.mesh.nNodes_owned
u = np.asarray(lm.u[0].dof)[:nO]
mc = comm.comm.tompi4py()
norm2 = float(mc.allreduce(float(np.sum(u ** 2)), MPI.SUM)); umax = float(mc.allreduce(float(np.abs(u).max()), MPI.MAX))
if comm.rank() == 0:
    print("RESULT " + json.dumps(dict(ranks=comm.size(), norm2=norm2, umax=umax, evals=int(lm.nonlinear_function_jacobian_evaluations))), flush=True)
