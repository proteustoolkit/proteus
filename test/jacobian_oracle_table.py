#!/usr/bin/env python
"""python jacobian_oracle_table.py [deck ...]: run the oracle decks (jacobian_oracle_decks.DECKS) in scratch directories and print the
table: kernel, deck, ndof, solver, face kinds, max relative error and its block. JAC_DIR picks the scratch parent."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from jacobian_oracle_decks import DECKS


def run(name, parent):
    cwd = os.path.join(parent, name)
    os.makedirs(cwd, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    sibling = DECKS[name].get("JAC_SIBLING")
    if sibling and not os.path.exists(os.path.join(parent, os.path.basename(sibling))):
        shutil.copytree(os.path.join(HERE, sibling), os.path.join(parent, os.path.basename(sibling)))
    env.update({k: str(v) for k, v in DECKS[name].items()})
    env.pop("JAC_SIBLING", None)
    # the test process's own sys.path (the installed proteus in CI, the worktree with PYTHONPATH on a workstation): never the checkout's
    # root put first, which hides an installed proteus behind a source tree with no built extensions. The driver's own directory is
    # on its path as the script's.
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    out = subprocess.run([sys.executable, os.path.join(HERE, "jacobian_oracle_mpi.py")], cwd=cwd, env=env, capture_output=True, text=True, timeout=3000)
    if os.environ.get("JAC_POST"):
        print(out.stdout[-6000:], out.stderr[-1500:] if out.returncode else "")
    path = os.path.join(cwd, "jacobian_oracle.json")
    if not os.path.exists(path):
        return [dict(model="?", name=name, error=(out.stdout + out.stderr)[-600:])]
    return json.load(open(path))


if __name__ == "__main__":
    parent = os.environ.get("JAC_DIR") or tempfile.mkdtemp(prefix="jac_")
    for name in sys.argv[1:] or sorted(DECKS):
        for r in run(name, parent):
            if "error" in r:
                print("%-16s %s FAILED %s" % (name, r["name"], r["error"]))
                continue
            print("%-12s %-22s %-18s n=%-5d %-9s fullNewton=%-5s %s" % (
                r["model"], r["name"], name, r["ndof"], r.get("solver"), r.get("fullNewton"),
                "skipped: " + r["skipped"] if "skipped" in r else "err=%.2e (%s) all=%.2e faces=%s" % (r["maxErr"], r["worstBlock"], r["maxErrAll"], r["faces"]) if "maxErr" in r else str(r)), flush=True)
