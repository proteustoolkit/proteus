#!/usr/bin/env python
"""Driver of test_hcurl_boundary.py's rank test: each rank's tangential-trace boundary dofs (global edge number and
value) on its subdomain, with one layer of overlap. Environment: SHAPE (tri|tet), OUT. Writes result_<rank>.json."""
import json
import os

from proteus import Comm
comm = Comm.init()

import numpy as np
from proteus import FemTools, MeshTools
from proteus.HcurlBoundary import HcurlTangentialTrace

shape = os.environ.get("SHAPE", "tri")
nd = {"tri": 2, "tet": 3}[shape]
if nd == 2:
    m = MeshTools.TriangularMesh()
    m.generateTriangularMeshFromRectangularGrid(9, 9, 1.0, 1.0)
else:
    m = MeshTools.TetrahedralMesh()
    m.generateTetrahedralMeshFromRectangularGrid(5, 5, 5, 1.0, 1.0, 1.0)
m.partitionMesh(nLayersOfOverlap=1)
space = FemTools.Hcurl_AffineOnSimplex(m.subdomainMesh, nd, "n0")
bc = HcurlTangentialTrace(space)


def g(x):
    cols = [np.sin(x[..., 1] + 2 * x[..., 0]), np.cos(x[..., 0] * x[..., 1])]
    if nd == 3:
        cols.append(x[..., 0] * x[..., 2])
    return np.stack(cols, axis=-1)


glob = np.asarray(space.dofMap.subdomain2global)[bc.dofs]
json.dump({"rank": comm.rank(), "global": glob.tolist(), "values": bc.values(g).tolist()},
          open(os.path.join(os.environ.get("OUT", "."), "result_%d.json" % comm.rank()), "w"))
