"""``pro run SPEC.ymf`` on an H(curl) spec: the tangential-trace condition from a ymf boundary condition (C0 r35).

``test/hcurl_specs/curl_curl_{2d,3d}_{strong,weak}.ymf``: curl curl u + u = f with a nonzero tangential trace,
``component: tangential`` and ``imposed: strong | weak`` on a ymf ``dirichlet`` condition, mapped by
``proteus.HcurlBoundary.from_condition`` to ``HcurlTangentialTrace``. L2 rates of u and curl u are 1; the boundary
dofs (and the errors) on two ranks (partition pinned) are the serial ones.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("sympy")
pytest.importorskip("strictyaml")
ymf = pytest.importorskip("ymf")

from proteus import HcurlBoundary

_here = os.path.dirname(os.path.abspath(__file__))
SPECS = os.path.join(_here, "hcurl_specs")


def _env():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PETSC_OPTIONS"] = "-mat_partitioning_type current"
    return env


def pro_run(spec, outdir, ranks, cells):
    bindir = os.path.dirname(sys.executable)
    mpiexec = os.environ.get("MPIEXEC") or next(      # MPIEXEC: the one of the MPI the interpreter's mpi4py uses
        (os.path.join(bindir, n) for n in ("mpiexec", "mpirun") if os.path.exists(os.path.join(bindir, n))),
        shutil.which("mpiexec"))
    argv = [sys.executable, "-m", "proteus.cli", "run", os.path.join(SPECS, spec), "--outdir", str(outdir),
            "--cells"] + [str(c) for c in cells]
    if ranks > 1:
        argv = [mpiexec, "-n", str(ranks)] + argv
    out = subprocess.run(argv, cwd=str(outdir), env=_env(), capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-1500:]
    stem = os.path.splitext(spec)[0]
    return json.load(open(os.path.join(str(outdir), stem + ".hcurl.json")))["N1curl_0"]


CASES = [("curl_curl_2d_strong.ymf", (8, 16, 32)), ("curl_curl_2d_weak.ymf", (8, 16, 32)),
         ("curl_curl_3d_strong.ymf", (4, 8, 12)), ("curl_curl_3d_weak.ymf", (4, 8, 12))]


@pytest.mark.parametrize("spec,cells", CASES)
def test_rates_and_two_ranks_equal_serial(tmp_path, spec, cells):
    (tmp_path / "s").mkdir()
    (tmp_path / "p").mkdir()
    serial = pro_run(spec, tmp_path / "s", 1, cells)
    parallel = pro_run(spec, tmp_path / "p", 2, cells)
    # the asymptotic range: the last refinement (3D meshes are coarser: 0.96-0.99 on the way to 1)
    tol = 0.05 if "2d" in spec else 0.1
    last = serial["rates"][-1]
    assert abs(last["rate_u"] - 1.0) < tol and abs(last["rate_curl_u"] - 1.0) < tol, serial["rates"]
    for s, p in zip(serial["outputs"], parallel["outputs"]):
        assert p["ranks"] == 2 and min(p["owned_elements_per_rank"]) > 0       # a real partition
        assert len(s["boundary_dofs"]) == len(p["boundary_dofs"]) > 0
        np.testing.assert_allclose(sorted(s["boundary_dofs"].values()), sorted(p["boundary_dofs"].values()),
                                   atol=1.0e-10)
        assert abs(p["l2_error_u"] - s["l2_error_u"]) < 1.0e-6 * s["l2_error_u"]
        assert abs(p["l2_error_curl_u"] - s["l2_error_curl_u"]) < 1.0e-6 * s["l2_error_curl_u"]


class _Space(object):
    pass


@pytest.mark.parametrize("condition,message", [
    ({"type": "dirichlet", "imposed": "strong"}, "component: tangential"),
    ({"type": "dirichlet", "component": "normal"}, "component: tangential"),
    ({"type": "neumann", "component": "tangential"}, "only a dirichlet"),
    ({"type": "dirichlet", "component": "tangential", "form": "nonsymmetric", "imposed": "weak"}, "symmetric"),
    ({"type": "dirichlet", "component": "tangential", "penalty": 10.0}, "weak"),
    ({"type": "dirichlet", "component": "tangential", "trace": {"via": "other", "at": "now"}}, "no trace"),
    ({"type": "dirichlet", "component": "tangential", "part": "x > 0"}, "no part"),
])
def test_a_condition_that_is_not_a_tangential_trace_is_refused(condition, message):
    with pytest.raises(HcurlBoundary.HcurlConditionError, match=message):
        HcurlBoundary.from_condition(_Space(), condition)


# --- the weak-form record, --check, and the dispatch --------------------------------------------------------------

def _run_cli(argv, cwd):
    out = subprocess.run([sys.executable, "-m", "proteus.cli", "run"] + argv, cwd=str(cwd), env=_env(),
                         capture_output=True, text=True, timeout=900)
    return out


def test_the_weak_form_is_recorded_printed_and_checked(tmp_path):
    spec = os.path.join(SPECS, "curl_curl_2d_weak.ymf")
    out = _run_cli([spec, "--outdir", str(tmp_path), "--cells", "4", "8"], tmp_path)
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-1500:]
    assert "weak form solved (discrete_to_weak)" in out.stdout
    record = json.load(open(tmp_path / "curl_curl_2d_weak.hcurl.json"))["N1curl_0"]["weak_form"]
    w = record["weak_form"]
    assert record["by"].startswith("proteus.HcurlProblem")
    assert w["provenance"] == "proteus_derived" and w["stabilization_method"] == "none"
    assert "curl u · curl v" in w["bilinear"] and "Nitsche" in w["boundary_conditions"] and "1000" in w["bilinear"]
    assert w["solution_spaces"]["trial"].startswith("H(curl)")
    # --check reproduces it, refuses a record that differs, and a missing record, each by name
    ok = _run_cli([spec, "--outdir", str(tmp_path), "--cells", "4", "8", "--check"], tmp_path)
    assert ok.returncode == 0 and "reproduces" in ok.stdout, ok.stdout[-800:] + ok.stderr[-800:]
    path = tmp_path / "curl_curl_2d_weak.hcurl.json"
    data = json.load(open(path))
    data["N1curl_0"]["weak_form"]["weak_form"]["bilinear"] = "something else"
    json.dump(data, open(path, "w"))
    bad = _run_cli([spec, "--outdir", str(tmp_path), "--cells", "4", "8", "--check"], tmp_path)
    assert bad.returncode != 0 and "weak form solved differs" in bad.stdout
    (tmp_path / "e").mkdir()
    none = _run_cli([spec, "--outdir", str(tmp_path / "e"), "--cells", "4", "--check"], tmp_path)
    assert none.returncode != 0 and "no earlier curl_curl_2d_weak.hcurl.json" in none.stderr


def test_the_input_weak_form_label_is_recorded(tmp_path):
    text = open(os.path.join(SPECS, "curl_curl_2d_strong.ymf")).read()
    text = text.replace("\nsolution_paths:", '''
  weak_forms:
    - label: "curl_curl"
      provenance: human_specified
      derivation: "Multiply by v in H0(curl) and integrate by parts."
      solution_spaces: {trial: "H(curl)", test: "H(curl)"}
      bilinear: "a(u,v) = int curl u . curl v + u . v"
      linear: "l(v) = int f . v"

solution_paths:''', 1).replace("      finite_element:", '      from_weak_form: "curl_curl"\n      finite_element:', 1)
    spec = tmp_path / "labelled.ymf"
    spec.write_text(text)
    out = _run_cli([str(spec), "--outdir", str(tmp_path), "--cells", "4"], tmp_path)
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-1500:]
    record = json.load(open(tmp_path / "labelled.hcurl.json"))["N1curl_0"]["weak_form"]
    assert record["input_weak_form"] == "curl_curl" and "input weak form: curl_curl" in out.stdout


def test_the_dispatch_catches_only_an_input_ymf_cannot_load(tmp_path, monkeypatch):
    from proteus.cli import ymfrun
    from proteus import HcurlProblem
    spec = os.path.join(SPECS, "curl_curl_2d_strong.ymf")
    assert ymfrun._hcurl_spec(spec)["model"]["name"].startswith("curl-curl")
    bad = tmp_path / "not_a_spec.ymf"
    bad.write_text("this: is not\nsomething: ymf loads\n")
    assert ymfrun._hcurl_spec(str(bad)) is None                   # the general path says why
    # a spec that loads: an error reading it propagates, it is not the general path's business
    def broken(doc):
        raise RuntimeError("provoked in has_hcurl")
    monkeypatch.setattr(HcurlProblem, "has_hcurl", broken)
    with pytest.raises(RuntimeError, match="provoked in has_hcurl"):
        ymfrun._hcurl_spec(spec)


def test_a_failing_hcurl_import_propagates(monkeypatch):
    import builtins
    from proteus.cli import ymfrun
    real = builtins.__import__

    def fake(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "proteus" and fromlist and "HcurlProblem" in fromlist:
            raise ImportError("provoked: HcurlProblem")
        return real(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="provoked: HcurlProblem"):
        ymfrun._hcurl_spec(os.path.join(SPECS, "curl_curl_2d_strong.ymf"))
