"""``pro run SPEC.ymf`` for a spec whose discretizations are ``N1curl`` (H(curl)): :mod:`proteus.HcurlProblem`.

Writes ``<stem>.hcurl.json`` in the output directory: per discretization and mesh, the L2 errors of u and curl u, the
dof counts, the boundary dofs (global number and value) and the rates, and prints them. Its record is not a ymf archive.
"""
import json
import os
import sys


def main(args, comm):
    """Run the spec ``args.input`` (the runner's parsed arguments); rank 0 reports."""
    from ymf.schema import load_ymf
    from proteus import HcurlProblem
    doc = load_ymf(args.input)
    wanted = set(args.discretization or [])
    if wanted:
        doc["solution_paths"]["discretizations"] = [d for d in doc["solution_paths"]["discretizations"] if d["name"] in wanted]
    try:
        result = HcurlProblem.run_spec(doc, cells=args.cells)
    except HcurlProblem.HcurlSpecError as e:
        raise SystemExit("%s: %s" % (args.input, e))
    if comm.isMaster():
        outdir = args.outdir or os.getcwd()
        os.makedirs(outdir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.input))[0]
        path = os.path.join(outdir, stem + ".hcurl.json")
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
        for name, r in result.items():
            print("%s (H(curl) n0, %d rank(s))" % (name, r["outputs"][0]["ranks"]))
            for o in r["outputs"]:
                print("  cells %4d  dofs %7d  |u-uh| %.4e  |curl(u-uh)| %.4e" % (
                    o["cells"], o["n_dofs"], o["l2_error_u"], o["l2_error_curl_u"]))
            for q in r["rates"]:
                print("  rates %s: u %.2f  curl u %.2f" % (q["cells"], q["rate_u"], q["rate_curl_u"]))
        print("wrote", path)
    return 0
