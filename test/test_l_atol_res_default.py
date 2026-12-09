"""C14 round 6 (cekees's decision 2026-12-08): the shipped ``l_atol_res`` default is ``1e-3 * nl_atol_res``.

``default_n.l_atol_res`` was 1.0: any residual already below 1 satisfied the Krylov solver's absolute test, so it
accepted a zero update and Newton could not move (the WRR and salinity decks hid it with ``-ksp_type preonly``). It is
``None`` now and NS_base resolves it per model after the deck's own n file has set ``nl_atol_res``; a deck that sets
``l_atol_res`` keeps it. The Celia sand column of test/richards/test_1 (nl_atol_res = 1e-8, l_atol_res not set), run
for one output interval by test/step_retry_mpi.py (LATOLLOG writes what each model runs with).
"""
import os

import pytest

from proteus import default_n
from test_hotstart_predictor import _run


def _latol(tmp, name, **env):
    out = _run(tmp, name, 1, dict(LATOLLOG="latol.txt", STOPIDX="1", **env))
    return [float(x) for x in open(os.path.join(out, "latol.txt")).read().split()[1:]]


def test_the_shipped_default_is_resolved_from_the_decks_own_nl_atol_res():
    assert default_n.l_atol_res is None


def test_a_deck_that_does_not_set_it_gets_a_thousandth_of_its_nl_atol_res(tmp_path):
    l_atol, nl_atol = _latol(tmp_path, "unset")
    assert nl_atol == 1.0e-8
    assert l_atol == pytest.approx(1.0e-11, rel=1.0e-12)


def test_a_deck_that_sets_it_keeps_it(tmp_path):
    # the harness's ATOL sets nl_atol_res = a and l_atol_res = a/100 itself
    l_atol, nl_atol = _latol(tmp_path, "set", ATOL="1e-6")
    assert (l_atol, nl_atol) == (pytest.approx(1.0e-8), pytest.approx(1.0e-6))
