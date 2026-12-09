#!/usr/bin/env python
"""``pro run`` of a dispatch ymf deck in the working directory, for retry_inject.py (C0 round 24).

DECK=<name>.ymf in test/dispatch (default dambreak_short.ymf, which includes two_phase_level_set.ymf and dambreak.ymf) is copied
here and run with the word of the RDLS stabilization set by RDLS_LAGGED=1 (``lagged: true``, through the dispatch). RDLS_NOSTATE=1
is the control: the lagged dH_sge is not carried across a retry (``state()``/``set_state()`` return nothing).
"""
import os
import runpy
import sys

import rank_staging  # every rank stages the same files: atomically

HERE = os.path.dirname(os.path.abspath(__file__))
DISPATCH = os.path.join(HERE, "dispatch")
OLD = "stabilization: {method: SUPG, tau: metric, lagged: false, shock_capturing: {factor: 0.9, beta: 1.0, lagged: false}}"
deck = os.environ.get("DECK", "dambreak_short.ymf")
for name in os.listdir(DISPATCH):
    if name.endswith(".ymf"):
        rank_staging.copy(os.path.join(DISPATCH, name), name)
if os.environ.get("RDLS_LAGGED"):
    text = open(os.path.join(DISPATCH, "dambreak.ymf"), encoding="utf-8").read()    # the source: a rank must not read what another has staged
    assert OLD in text
    rank_staging.write("dambreak.ymf", text.replace(OLD, OLD.replace("lagged: false, shock", "lagged: true, shock")))
if os.environ.get("RDLS_NOSTATE"):
    from proteus.kernels import RDLS
    RDLS.SubgridError.state = lambda self: None
    RDLS.SubgridError.set_state = lambda self, state: None
sys.argv = ["pro", "run", deck, "--outdir", "."]
runpy.run_module("proteus.cli", run_name="__main__")
