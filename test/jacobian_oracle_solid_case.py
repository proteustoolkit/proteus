"""The ElastoPlastic case of the Jacobian oracle (JAC_SCRIPT of jacobian_oracle_mpi.py): confined compression of a slab past yield
(test/solid_mechanics/confined_compression.py) with load stepping, loaded to 3 times the yield strain in two steps, so the Jacobian is
taken in a plastic state. ``JAC_SOLID_MODEL`` (mcdp, von_mises, tresca, drucker_prager, mohr_coulomb) picks the constitutive model,
``JAC_SOLID_PHI``/``JAC_SOLID_PSI`` the friction and dilation angles (degrees; von Mises and Tresca ignore them). Run as __main__ in an
empty working directory."""
import os

import numpy as np

from proteus import runtime
from solid_mechanics import confined_compression as cc
from solid_mechanics import slab_mesh
from solid_mechanics import solid_deck

MODELS = {"mcdp": solid_deck.MCDP, "von_mises": solid_deck.VON_MISES, "tresca": solid_deck.TRESCA,
          "drucker_prager": solid_deck.DRUCKER_PRAGER, "mohr_coulomb": solid_deck.MOHR_COULOMB}

runtime.start()
model = MODELS[os.environ.get("JAC_SOLID_MODEL", "von_mises")]
phi, psi = float(os.environ.get("JAC_SOLID_PHI", "0")), float(os.environ.get("JAC_SOLID_PSI", "0"))
M = cc.E * (1.0 - cc.NU) / ((1.0 + cc.NU) * (1.0 - 2.0 * cc.NU))
EPS_Y = cc.SY * (1.0 - cc.NU) / (1.0 - 2.0 * cc.NU) / M
path = np.concatenate(([0.0], -EPS_Y * np.array([1.5, 3.0])))
times = np.arange(len(path), dtype="d")
slab_mesh.rectangle("cc_mesh", 2, 2, 1.0, cc.LY)
p = solid_deck.physics("cc_p", "cc_mesh", cc.bf, solid_deck.material(cc.E, cc.NU, cohesion=0.5 * cc.SY, model=model, phi=phi, psi=psi),
                       loadStepping=True)
zero, b = solid_deck.zero, cc.bf
solid_deck.boundary_conditions(p, {0: {b["left"]: zero, b["right"]: zero},
                                   1: {b["bottom"]: zero, b["top"]: lambda x, t: cc.LY * np.interp(t, times, path)},
                                   2: {b["back"]: zero, b["front"]: zero}})
solid_deck.run(p, solid_deck.numerics("cc_n", 1, tnList=times), "confined_compression", runtime.RunOptions())
