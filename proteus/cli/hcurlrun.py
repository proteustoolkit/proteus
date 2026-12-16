"""``pro run SPEC.ymf`` for a spec whose discretizations are ``N1curl`` (H(curl)): :mod:`proteus.HcurlProblem`.

Writes ``<stem>.hcurl.json`` in the output directory: per discretization, its ``discrete_to_weak`` record (the weak
form solved, in the shape of the other outputs' record: :func:`proteus.HcurlProblem.weak_form`, with the spec's
``input_weak_form`` label when it names one), and per mesh the L2 errors of u and curl u, the dof counts, the boundary
dofs (global number and value) and the rates; it prints them. Its record is not a ymf archive.

``--check`` reruns and compares with the ``<stem>.hcurl.json`` already there: the weak-form record exactly, the errors
to 1e-8 relative (a rerun on another number of ranks sums in another order); a difference, or no earlier file, is an
error that names it.
"""
import json
import os


def _by():
    import proteus
    return "proteus.HcurlProblem %s" % proteus.__version__


def differences(recorded, rerun):
    """What a rerun's ``result`` differs in from the ``recorded`` one."""
    out = []
    for name in sorted(set(recorded) | set(rerun)):
        if name not in recorded or name not in rerun:
            out.append("%s: only in the %s" % (name, "rerun" if name in rerun else "record"))
            continue
        a, b = recorded[name], rerun[name]
        if a.get("weak_form") != b["weak_form"]:
            out.append("%s: the weak form solved differs from the record: %r != %r" % (name, a.get("weak_form"), b["weak_form"]))
        if len(a["outputs"]) != len(b["outputs"]):
            out.append("%s: %d meshes recorded, %d rerun" % (name, len(a["outputs"]), len(b["outputs"])))
            continue
        for x, y in zip(a["outputs"], b["outputs"]):
            for key in ("l2_error_u", "l2_error_curl_u"):
                if abs(x[key] - y[key]) > 1.0e-8 * abs(x[key]):
                    out.append("%s, %d cells: %s %.10e recorded, %.10e rerun" % (name, x["cells"], key, x[key], y[key]))
    return out


def main(args, comm, doc):
    """Run the loaded spec ``doc`` of ``args.input`` (the runner's parsed arguments); rank 0 reports."""
    from proteus import HcurlProblem
    wanted = set(args.discretization or [])
    if wanted:
        doc["solution_paths"]["discretizations"] = [d for d in doc["solution_paths"]["discretizations"] if d["name"] in wanted]
    try:
        result = HcurlProblem.run_spec(doc, cells=args.cells)
    except HcurlProblem.HcurlSpecError as e:
        raise SystemExit("%s: %s" % (args.input, e))
    for r in result.values():
        r["weak_form"] = dict({"by": _by()}, **r["weak_form"])
    status = 0
    if comm.isMaster():
        outdir = args.outdir or os.getcwd()
        os.makedirs(outdir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.input))[0]
        path = os.path.join(outdir, stem + ".hcurl.json")
        for name, r in result.items():
            print("%s (H(curl) n0, %d rank(s))" % (name, r["outputs"][0]["ranks"]))
            print("  weak form solved (discrete_to_weak): %s; %s" % (r["weak_form"]["weak_form"]["bilinear"].replace("\n", "; "),
                                                                     r["weak_form"]["weak_form"]["boundary_conditions"]))
            if "input_weak_form" in r["weak_form"]:
                print("  input weak form: %s" % r["weak_form"]["input_weak_form"])
            for o in r["outputs"]:
                print("  cells %4d  dofs %7d  |u-uh| %.4e  |curl(u-uh)| %.4e" % (
                    o["cells"], o["n_dofs"], o["l2_error_u"], o["l2_error_curl_u"]))
            for q in r["rates"]:
                print("  rates %s: u %.2f  curl u %.2f" % (q["cells"], q["rate_u"], q["rate_curl_u"]))
        if args.check:
            if not os.path.isfile(path):
                raise SystemExit("--check: %s has no earlier %s to compare with" % (outdir, os.path.basename(path)))
            with open(path) as f:
                found = differences(json.load(f), result)
            if found:
                print("--check: the rerun differs from %s:" % path)
                for line in found:
                    print("  " + line)
                raise SystemExit(1)
            print("--check: the rerun reproduces %s (weak form exactly, errors to 1e-8)" % path)
        else:
            with open(path, "w") as f:
                json.dump(result, f, indent=1)
            print("wrote", path)
    return status
