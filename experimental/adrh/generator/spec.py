"""A ymf sub-problem record -> the generator's JSON input (needs nothing but the record: plain data in, plain data out).

``split_problem(doc, discretization)`` returns, for each sub-problem, its ADR form and the words round 5 of ymf added
(``stabilization``, ``lagged_coefficients``, ``coefficient_roles``, boundary conditions with their ``kind``); the top level
states the mesh symbols (``bound``: ``h: element_size``). This module copies what generate.py reads and nothing else, and it
chooses nothing by the name of the sub-problem: the kernel is named after it, that is all.
"""
import copy
import json
import re

# what generate.py reads of a sub-problem record, key by key
_COPIED = ("adr", "reads", "stabilization", "coefficient_roles", "lagged_coefficients", "coefficients", "named", "regularized",
           "unknowns", "time_integration", "finite_element")
_CONDITION_KEYS = ("type", "variable", "region", "only", "kind", "penalty", "form", "component")


def kernel_input(split, sub, kernel=None, inertia=None):
    """The input of generate.py for ``sub`` (a record of ``split["subproblems"]``), or None if it has no ADR form."""
    if "adr" not in sub:
        return None
    spec = {"kernel": kernel or sub["name"].upper(), "dim": split["dim"], "subproblem": sub["name"]}
    for key in _COPIED:
        if sub.get(key) is not None:
            spec[key] = sub[key]
    extra_symbols = []
    background = (sub.get("stabilization") or {}).get("background_diffusion")
    if background and background.get("coefficient"):
        # C42 round 10, item b: the split states the viscosity as a numpy coefficient; the template's diffusion slot takes it as an
        # isotropic term of the unknown (independent of u), with the symbols the coefficient adds (h_e) after the element size
        spec["adr"] = copy.deepcopy(sub["adr"])
        entry = spec["adr"]["equations"][0]
        dim = split["dim"]
        entry["diffusion"] = {entry["component"]: {"rowptr": list(range(dim + 1)), "colind": list(range(dim)),
                                                   "a": [background["coefficient"]] * dim, "da": {}, "depends_on": {}}}
        extra_symbols = list(background.get("mesh_symbols") or [])
    text = json.dumps(spec["adr"], ensure_ascii=False)
    if inertia:
        spec["inertia_form"] = inertia        # the discretization's from_weak_form (ymf.vocabulary.INERTIA_FORMS): not in the split record
    spec["mesh_symbols"] = [k for k, meaning in (split.get("bound") or {}).items()
                            if meaning == "element_size" and re.search(r"(?<![\w.])%s(?![\w])" % re.escape(k), text)]
    spec["mesh_symbols"] += [k for k in extra_symbols if k not in spec["mesh_symbols"]]
    spec["boundary_conditions"] = [{k: bc[k] for k in _CONDITION_KEYS if k in bc} for bc in sub.get("boundary_conditions") or []]
    return spec
