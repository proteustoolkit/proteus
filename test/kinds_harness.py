"""Run a per-face boundary kind driver (``*_mpi.py``) serially or under mpiexec and read its ``RESULT {json}`` line.
Shared by the test_*_boundary_kinds.py files (C12)."""
import importlib.util
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_output", os.path.join(HERE, "launch_output.py"))
launch_output = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch_output)


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()


def run_driver(tmp_path_factory, script, ranks=1, timeout=1800, **case):
    cwd = tmp_path_factory.mktemp("_".join("%s%s" % (k, str(v).replace("=", "").replace(",", "")) for k, v in sorted(case.items())) + "_r%d" % ranks)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    env.update({k: str(v) for k, v in case.items()})
    path = os.path.join(HERE, script)
    argv = [sys.executable, path] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, path]
    out = launch_output.run(argv, cwd=cwd, env=env, timeout=timeout)
    results = [json.loads(line[len("RESULT "):]) for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert len(results) == 1, out.stdout[-2000:] + out.stderr[-2000:]
    return results[0]


def runner_fixture(script):
    """A module-scoped pytest fixture ``run(ranks=1, **case)`` that caches the driver's results."""
    @pytest.fixture(scope="module")
    def run(tmp_path_factory):
        cache = {}

        def go(ranks=1, **case):
            key = (ranks, tuple(sorted(case.items())))
            if key not in cache:
                cache[key] = run_driver(tmp_path_factory, script, ranks, **case)
            return cache[key]
        return go
    return run
