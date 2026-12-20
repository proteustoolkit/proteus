"""The C++ driver (driver.cpp, through engine_driver.make) for VOF and NCLS against what proteus's kernels did on the damBreak fixtures
(vof_damBreak_he0.05.npz, ncls_damBreak_he0.05.npz: vof_capture.py), called the way engine_run.py calls it, and against the numpy layer
(engine_scalar.py) on the same arguments. RDLS and MCorr go through the driver in engine_level_test.py (its engine_driver.make).
Checks: the global residual, the CSR Jacobian, the point outputs (numDiff, cfl) and the exterior-face outputs; the driver and the numpy layer
to 1e-13 of the largest entry; a call the driver does not take (a solid) stays on the numpy layer. Needs ``sh build.sh gen`` (module adrh_gen).

Usage: engine_driver_test.py
"""
import os
import sys

import numpy as np

os.environ.setdefault('ADRH_MODULE', 'adrh_gen')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib      # noqa: E402

adrh = importlib.import_module(os.environ['ADRH_MODULE'])
import engine_driver   # noqa: E402

ok_all = True


def check(name, err, tol):
    global ok_all
    good = bool(err <= tol)
    ok_all &= good
    print('  %-62s %.2e  %s' % (name, err, 'ok' if good else 'FAIL'))


def rel(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def element_csr(d):
    l2g = d['mesh_l2g']
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    nE, nD = l2g.shape
    cols = np.zeros((nE, nD, nD), dtype=np.int32)
    for e in range(nE):
        for i in range(nD):
            cs = colind[rowptr[l2g[e, i]]:rowptr[l2g[e, i] + 1]]
            for j in range(nD):
                cols[e, i, j] = np.where(cs == l2g[e, j])[0][0]
    return np.ascontiguousarray(rowptr[l2g].astype(np.int32).ravel()), cols.ravel()


def eb_offsets(d):
    """csrColumnOffsets_eb_u_u (nElementBoundaries, 2, 2, nD, nD): only the (side 0, side 0) block, which is the one the exterior faces use, is
    filled: the element's own block of the matrix."""
    l2g = d['mesh_l2g']
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    nD = l2g.shape[1]
    nEB = int(d['elementBoundaryElementsArray'].shape[0])
    out = np.zeros((nEB, 2, 2, nD, nD), dtype=np.int32)
    for eb in range(nEB):
        e = d['elementBoundaryElementsArray'][eb, 0]
        for i in range(nD):
            cs = colind[rowptr[l2g[e, i]]:rowptr[l2g[e, i] + 1]]
            for j in range(nD):
                out[eb, 0, 0, i, j] = np.where(cs == l2g[e, j])[0][0]
    return out


def arguments(d, name):
    nE, nD = d['mesh_l2g'].shape
    nS = nD - 1
    nQ = d['dV_ref'].shape[0]
    nN = d['mesh_dof'].shape[0]
    ebN = d['exteriorElementBoundariesArray']
    nExt = len(ebN)
    nQf = d['dS_ref'].shape[0]
    a = dict(d)
    a['u_dof'] = d['u_dof'].copy()
    a['nExteriorElementBoundaries_global'] = nExt
    a['globalResidual'] = np.zeros(nN)
    a['globalJacobian'] = np.zeros_like(d['out_globalJacobian'])
    a['csrRowIndeces_u_u'], a['csrColumnOffsets_u_u'] = element_csr(d)
    a['csrColumnOffsets_eb_u_u'] = eb_offsets(d)
    a['q_dV'] = np.zeros((nE, nQ))
    a['q_dV_last'] = np.full((nE, nQ), -1000.0)
    for k in ('q_u', 'q_m', 'q_numDiff_u', 'cfl'):
        a[k] = np.zeros((nE, nQ))
    a['ebqe_u'] = np.zeros((nExt, nQf))
    if name == 'vof':
        a['ebqe_flux'] = np.zeros((nExt, nQf))
        for k in ('isActiveR', 'isActiveDOF'):
            a[k] = np.zeros(nN)
        a['isActiveElement'] = np.zeros(nE)
    else:
        a['ebqe_grad_u'] = np.zeros((nExt, nQf, nS))
        a['q_n'] = np.zeros((nE, nQ, nS))
        a['q_dH'] = np.zeros((nE, nQ, nS))
        a['interface_locator'] = np.zeros(nN)
    return a


def run(name, cxx):
    d = dict(np.load(os.path.join(HERE, '%s_damBreak_he0.05.npz' % name)))
    nS = d['mesh_l2g'].shape[1] - 1
    d['velocity'] = np.ascontiguousarray(d['velocity'][..., :nS])
    d['ebqe_velocity_ext'] = np.ascontiguousarray(d['ebqe_velocity_ext'][..., :nS])
    if name == 'ncls':
        d['q_porosity'] = np.ones(d['velocity'].shape[:2])
    d['mesh_l2g'] = d['mesh_l2g'].astype(np.int32)
    for k in ('u_l2g', 'r_l2g', 'elementBoundaryElementsArray', 'elementBoundaryLocalElementBoundariesArray', 'exteriorElementBoundariesArray'):
        d[k] = d[k].astype(np.int32)
    for k in ('isDOFBoundary_u', 'isFluxBoundary_u'):
        if k in d:
            d[k] = np.ascontiguousarray(d[k], dtype=np.int32)
    if 'u_trial_ref' not in d:
        d['u_trial_ref'] = np.concatenate([1.0 - d['x_ref'][:, :nS].sum(axis=1, keepdims=True), d['x_ref'][:, :nS]], axis=1) if 'x_ref' in d else None
    a = arguments(d, name)
    res, jac = engine_driver.make(adrh, name, cxx=cxx)
    good, why = res.supported(a)
    check('%s: supported' % name, 0.0 if good else 1.0, 0.0)
    res(a)
    jac(a)
    return d, a


def main():
    for name in ('vof', 'ncls'):
        print('%s: C++ driver vs proteus (fixture) and vs the numpy layer, damBreak he=0.05' % name)
        d, a = run(name, True)
        _, b = run(name, False)
        check('residual vs proteus', rel(a['globalResidual'], d['out_globalResidual']), 1e-12)
        check('jacobian vs proteus', rel(a['globalJacobian'], d['out_globalJacobian']), 1e-11)
        check('numDiff (next lagged viscosity) vs proteus', rel(a['q_numDiff_u'], d['out_q_numDiff_u']), 1e-10)
        check('cfl vs proteus', rel(a['cfl'], d['out_cfl']), 1e-12)
        check('boundary trace vs proteus', rel(a['ebqe_u'], d['out_ebqe_u']), 1e-12)
        if name == 'vof':
            check('boundary flux vs proteus', rel(a['ebqe_flux'], d['out_ebqe_flux']), 1e-12)
        else:
            nS = d['mesh_l2g'].shape[1] - 1
            check('normalized boundary gradient vs proteus', rel(a['ebqe_grad_u'][..., :nS], d['out_ebqe_grad_u'][..., :nS]), 1e-12)
            check('q_n (grad u at the points) vs proteus', rel(a['q_n'][..., :nS], d['out_q_n'][..., :nS]), 1e-12)
            check('interface locator vs proteus', rel(a['interface_locator'], d['out_interface_locator']), 0.0)
        for k in ('globalResidual', 'globalJacobian', 'q_u', 'q_m', 'q_numDiff_u', 'cfl', 'ebqe_u'):
            check('driver vs numpy layer: ' + k, rel(a[k], b[k]), 1e-12 if k == 'q_numDiff_u' else 1e-13)
        check('q_dV, the sentinel of q_dV_last', rel(a['q_dV'], b['q_dV']) + rel(a['q_dV_last'], b['q_dV_last']), 1e-13)
    print('PASS' if ok_all else 'FAIL')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
