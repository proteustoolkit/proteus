"""Jacobian oracle (C0 round 22): a LevelModel's assembled Jacobian against central finite differences of its residual.

``check_model(model)`` builds the dense Jacobian ``J`` from ``model.getJacobian`` (its CSR matrix) and ``J_fd`` column by
column from ``model.getResidual`` at the same state, and reports the error ``max|J - J_fd| / max|J_fd|`` of each block
(equation ``ci``, unknown ``cj``), separately for

* **interior rows**: the rows of dofs that belong to no element touching the exterior boundary (only the elements'
  interior terms and the interior faces reach them), and
* **boundary rows**: the rows of the dofs of an element with an exterior face (the exterior-face terms, strong, weak or
  none, reach these rows as well as the interior terms).

The rows and columns of the dofs the model forces strongly (``dirichletConditionsForceDOF``) are left out: such a row is
replaced by ``u - g`` and its column is dead (the residual sets the dof itself).

What the number means: ``0`` to ``1e-8`` is an exact Jacobian; a few percent to tens of percent is an approximation (a
Picard term, a lagged coefficient, a dropped dependence); ``~1`` is a term that is wrong or missing. A Jacobian that is
approximate on purpose (``fullNewtonFlag`` off, lagged shock capturing, ...) is reported as such by the caller, not
here. The state is the model's current one plus a perturbation of ``perturb`` times each component's range, so that
terms that vanish at a uniform or zero state (a velocity, a gradient) are exercised.

The residual must not depend on anything but the unknowns: ``check_model`` evaluates it twice at the base state and
says ``deterministic: False`` (and reports nothing else) if the two differ.
"""
import json
import traceback

import numpy as np


def _flat_index(model):
    """flat[ci] = array of (global dof, flat free index) of the free dofs of component ci."""
    out = {}
    for ci in range(model.nc):
        g2f = model.dirichletConditions[ci].global2freeGlobal
        gl = np.array(sorted(g2f), dtype=int)
        fr = model.offset[ci] + model.stride[ci] * np.array([g2f[g] for g in gl], dtype=int)
        out[ci] = (gl, fr)
    return out


def _boundary_row_mask(model, flat):
    """Flat free-dof indices of the dofs of elements that have an exterior face."""
    mesh = model.mesh
    elems = set()
    for eb in mesh.exteriorElementBoundariesArray:
        elems.add(int(mesh.elementBoundaryElementsArray[eb, 0]))
    elems = np.array(sorted(elems), dtype=int)
    mask = np.zeros(model.dim, bool)
    for ci in range(model.nc):
        l2g = model.u[ci].femSpace.dofMap.l2g
        gdofs = np.unique(np.asarray(l2g)[elems].ravel())
        gl, fr = flat[ci]
        pos = np.searchsorted(gl, gdofs)
        ok = (pos < len(gl))
        ok[ok] = gl[pos[ok]] == gdofs[ok]
        mask[fr[pos[ok]]] = True
    return mask


def _forced_mask(model, flat):
    """Flat free-dof indices of the strongly forced dofs."""
    mask = np.zeros(model.dim, bool)
    force = getattr(model, "dirichletConditionsForceDOF", None)
    if force is None:
        return mask
    for ci in range(model.nc):
        f = force.get(ci) if isinstance(force, dict) else (force if ci == 0 else None)
        if f is None:
            continue
        gl, fr = flat[ci]
        keys = np.array(sorted(f.DOFBoundaryConditionsDict), dtype=int)
        if len(keys) == 0:
            continue
        pos = np.searchsorted(gl, keys)
        ok = (pos < len(gl))
        ok[ok] = gl[pos[ok]] == keys[ok]
        mask[fr[pos[ok]]] = True
    return mask


def _inactive(model, flat):
    """(rows, columns) of the dofs a kernel deactivates (cut cells, the shifted boundary method): the residual row of an inactive dof is zeroed
    (``r *= isActiveR`` / ``isActiveDOF``), its Jacobian row is the identity, and the kernel overwrites its dof before it evaluates the residual,
    so its column is dead. Deliberate, left out of the comparison. Read after a residual evaluation (the kernel recomputes the flags there)."""
    rows = np.zeros(model.dim, bool)
    cols = np.zeros(model.dim, bool)
    act_r = getattr(model, "isActiveR", None)
    if act_r is not None and np.size(act_r) == model.dim:
        rows |= np.asarray(act_r).ravel() == 0.0
    act = getattr(model, "isActiveDOF", None)
    if act is not None and np.size(act) == model.dim:
        rows |= np.asarray(act).ravel() == 0.0
        cols |= np.asarray(act).ravel() == 0.0
    for ci in range(model.nc):
        a = getattr(model, "isActiveDOF_p" if ci == 0 else "isActiveDOF_vel", None)
        if a is not None:
            gl, fr = flat[ci]
            a = np.asarray(a)
            sel = a[gl] == 0.0
            cols[fr[sel]] = True
    return rows, cols


def face_counts(model):
    """Quadrature points per face kind of the exterior boundary, per component (from the numerical flux), where it is known."""
    nf = getattr(model, "numericalFlux", None)
    out = {}
    if nf is None:
        return out
    for name in ("isDOFBoundary", "isStrongBoundary", "isOpenBoundary"):
        d = getattr(nf, name, None)
        if d is None:
            continue
        out[name] = {int(ci): int(np.count_nonzero(np.asarray(a))) for ci, a in d.items()}
    return out


def dense_jacobian(model):
    rowptr, colind, nzval = model.jacobian.getCSRrepresentation()
    n = len(rowptr) - 1
    Jd = np.zeros((n, n))
    for i in range(n):
        for k in range(rowptr[i], rowptr[i + 1]):
            Jd[i, colind[k]] = nzval[k]
    return Jd


def _directional(model, rec, flat, residual, u0, h, bnd, live_r, live_c, rng, ndir=2):
    """Large models: J d against the central difference of the residual along a random direction d that lives in one
    component cj (so the block (ci, cj) is isolated), ``ndir`` directions each; the error of a block is relative to the largest
    entry of the response of that equation."""
    n = model.dim
    rowptr, colind, nzval = model.jacobian.getCSRrepresentation()
    rows = np.repeat(np.arange(n), np.diff(rowptr))
    blocks = {}
    worst = (0.0, None)
    for cj in range(model.nc):
        for k in range(ndir):
            d = np.zeros(n)
            d[flat[cj][1]] = rng.randn(len(flat[cj][1]))
            d[~live_c] = 0.0
            hh = h * max(1.0, np.abs(u0).max()) / np.abs(d).max()
            fd = (residual(u0 + hh * d) - residual(u0 - hh * d)) / (2.0 * hh)
            Jd = np.bincount(rows, weights=nzval * d[colind], minlength=n)
            for ci in range(model.nc):
                r_ci = np.zeros(n, bool)
                r_ci[flat[ci][1]] = True
                r_ci &= live_r
                scale = max(np.abs(fd[r_ci]).max(), 1.0e-300) if r_ci.any() else 1.0e-300
                for label, rm in (("interior", r_ci & ~bnd), ("boundary", r_ci & bnd)):
                    if not rm.any():
                        continue
                    e = float(np.abs(fd[rm] - Jd[rm]).max() / scale)
                    key = "%d%d:%s" % (ci, cj, label)
                    old = blocks.get(key, dict(err=0.0))
                    blocks[key] = dict(err=max(e, old["err"]), fdMax=float(np.abs(fd[rm]).max()), jMax=float(np.abs(Jd[rm]).max()))
                    if e > worst[0]:
                        worst = (e, key)
    rec["mode"] = "directional"
    rec["blocks"] = blocks
    rec["maxErr"] = rec["maxErrAll"] = worst[0]
    rec["worstBlock"] = worst[1]
    return rec


def check_model(model, h=1.0e-6, perturb=1.0e-2, seed=1, maxdof=3000, hs=(1.0e-6, 1.0e-8, 1.0e-4), good=1.0e-6):
    """The oracle's record for one level model (a dict, JSON serializable). Residuals with a kink at a small scale (a smoothed switch, a
    limiter) give a finite difference whose error depends on the step: the step sizes ``hs`` are tried in turn, until the error is below
    ``good``, and the record of the step with the smallest error is returned (``h`` says which). A Jacobian that is not the derivative has
    an error that no step removes."""
    best = None
    for h in hs:
        rec = _check_model(model, h=h, perturb=perturb, seed=seed, maxdof=maxdof)
        rec["h"] = h
        if "maxErr" not in rec:
            return rec
        if best is None or rec["maxErr"] < best["maxErr"]:
            best = rec
        if best["maxErr"] < good:
            break
    return best


def _check_model(model, h=1.0e-6, perturb=1.0e-2, seed=1, maxdof=3000):
    rec = dict(model=type(model).__module__.split(".")[-1], name=str(getattr(model, "name", "")), nc=int(model.nc), ndof=int(model.dim))
    rec["faces"] = face_counts(model)
    flat = _flat_index(model)
    directional = model.dim > maxdof
    n = model.dim
    u0 = np.zeros(n)
    model.setFreeDOF(u0)
    rng = np.random.RandomState(seed)
    for ci in range(model.nc):
        gl, fr = flat[ci]
        scale = np.ptp(u0[fr]) if len(fr) else 0.0
        u0[fr] += perturb * (scale if scale > 0 else 1.0) * rng.randn(len(fr))
    saved = [np.array(model.u[ci].dof) for ci in range(model.nc)]

    def residual(u):
        r = np.zeros(n)
        model.getResidual(u.copy(), r)
        return r

    try:
        r0 = residual(u0)
        if not np.array_equal(r0, residual(u0)):
            rec["deterministic"] = False
            return rec
        rec["deterministic"] = True
        inactive_rows, inactive_cols = _inactive(model, flat)
        model.getJacobian(model.jacobian)
        bnd = _boundary_row_mask(model, flat)
        live = ~_forced_mask(model, flat)
        rec["nForced"] = int(np.count_nonzero(~live))
        rec["nInactive"] = int(np.count_nonzero(inactive_rows | inactive_cols))
        live_r = live & ~inactive_rows
        live_c = live & ~inactive_cols
        if directional:
            return _directional(model, rec, flat, residual, u0, h, bnd, live_r, live_c, rng)
        Jd = dense_jacobian(model)
        Jfd = np.zeros((n, n))
        for j in range(n):
            hj = h * max(1.0, abs(u0[j]))
            up, um = u0.copy(), u0.copy()
            up[j] += hj
            um[j] -= hj
            Jfd[:, j] = (residual(up) - residual(um)) / (2.0 * hj)
    finally:
        for ci in range(model.nc):
            model.u[ci].dof[:] = saved[ci]
    blocks = {}
    worst = (0.0, None)
    for ci in range(model.nc):
        for cj in range(model.nc):
            rows = np.zeros(n, bool)
            rows[flat[ci][1]] = True
            cols = np.zeros(n, bool)
            cols[flat[cj][1]] = True
            for label, rmask in (("interior", rows & ~bnd & live_r), ("boundary", rows & bnd & live_r)):
                if not rmask.any():
                    continue
                sub = np.ix_(rmask, cols & live_c)
                ref = np.abs(Jfd[sub]).max()
                scale = max(np.abs(Jfd[np.ix_(rows & live_r, cols & live_c)]).max(), 1.0e-300)
                err = np.abs(Jd[sub] - Jfd[sub])
                # relative to the block's largest entry; a block that is identically zero in the FD reports its absolute error
                e = float(err.max() / scale) if scale > 1.0e-300 else float(err.max())
                if ref == 0.0 and err.max() == 0.0:
                    e = 0.0
                blocks["%d%d:%s" % (ci, cj, label)] = dict(err=e, fdMax=float(ref), jMax=float(np.abs(Jd[sub]).max()))
                if e > worst[0]:
                    worst = (e, "%d%d:%s" % (ci, cj, label))
    rec["blocks"] = blocks
    rec["maxErr"], rec["worstBlock"] = worst
    rec["nLiveRows"], rec["nLiveCols"] = int(np.count_nonzero(live_r)), int(np.count_nonzero(live_c))
    if not (live_r.any() and live_c.any()):
        rec["maxErrAll"] = 0.0     # every row or column is forced or inactive: nothing to compare (nLive* says so)
        return rec
    full = np.ix_(live_r, live_c)
    rec["maxErrAll"] = float(np.abs(Jd[full] - Jfd[full]).max() / max(np.abs(Jfd[full]).max(), 1.0e-300))
    return rec


def solver_info(model_wrapper):
    """The nonlinear solver of a ``ns.modelList`` entry and whether it takes the exact Jacobian: (class name, fullNewton)."""
    s = getattr(model_wrapper, "solver", None)
    sl = getattr(s, "solverList", None)
    if not sl:
        return None, None
    return type(sl[-1]).__name__, getattr(sl[-1], "fullNewton", None)


def check_all(ns, **kw):
    """Records for every model of a NumericalSolution (the finest level)."""
    out = []
    for m in ns.modelList:
        lm = m.levelModelList[-1]
        try:
            rec = check_model(lm, **kw)
        except Exception as e:     # a model whose residual cannot be evaluated outside its step (TADR 'Compatible')
            rec = dict(model=type(lm).__module__.split(".")[-1], name=str(getattr(lm, "name", "")), nc=int(lm.nc), ndof=int(lm.dim),
                       faces=face_counts(lm), skipped="%s: %s" % (type(e).__name__, str(e)[:160]), where=[l.strip() for l in traceback.format_exc().splitlines() if 'jacobian_oracle.py' in l or l.startswith('    ') and 'umr' not in l][:6])
        rec["solver"], rec["fullNewton"] = solver_info(m)
        out.append(rec)
    return out


def dumps(recs):
    return json.dumps(recs, sort_keys=True)
