"""The generated exterior faces of the flow functor (vms_faces.h) against proteus's RANS2P2D kernel and the hand-written faces.

The faces are generated from the spec: one template over the slots of the flow functor (generate.py's `vms` flavor) with the spec's
boundary words (`form: symmetric` -> the adjoint sign, the stored entries of the diffusion tensors) as constants; the model-specific
part is the non-conservative inflow flux. rans2p.h's navierStokesExteriorFace is the hand-written original and is itself equal to
proteus's face loops to rounding on the fixture. Needs ``sh build.sh gen`` (module adrh_gen). Checks:

1. On the damBreak fixture (rans2p_damBreak_he0.05.npz, 733 triangles, all exterior faces): per face, residual, Jacobian, mass flux and
   face velocity against the hand-written faces at the fixture's iterate; and the assembled elements + faces, both generated, against
   proteus's global residual and Jacobian (out_global*), and proteus's faces alone (out_global - out_elem).
2. Every branch of the face kernel against the hand-written one: random Dirichlet / flux flags and values on the same faces (pressure
   Dirichlet, prescribed mass flux, prescribed advective and diffusive fluxes per component, inflow and outflow), random states.
3. The functor's other lags (the face does not read them): flow_unlagged / flow_alias give the same faces; the spec's weak Dirichlet
   words (`form`: the adjoint sign, `penalty`) are read: flow_nonsym, flow_incomplete (generator/make_inputs.py).
4. 3D: the generated faces on random tetrahedra with random boundary data against the hand-written 3D faces, and the Jacobian against
   central differences of the residual.

Usage: faces_test.py [fixture.npz]
"""
import os
import sys

import numpy as np
import scipy.sparse as sp

os.environ.setdefault('ADRH_MODULE', 'adrh_gen')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rans2p_test as rt          # noqa: E402
import vms_test as vt             # noqa: E402

adrh = rt.adrh
TOL = 1e-12
ok_all = True


def say(*a):
    print(*a)


def check(name, err, tol=TOL):
    global ok_all
    good = bool(err <= tol)
    ok_all &= good
    say('  %-70s %.2e  %s' % (name, err, 'ok' if good else 'FAIL'))


def rel(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def compare_faces(d, dofs, label, kernel='flow_proteus'):
    """Generated vs hand-written, face by face, on the data in d."""
    eN0, R0, J0, flux0, vel0 = rt.face_terms(d, dofs)
    eN, R, J, flux, vel = vt.faces(d, kernel, dofs=dofs)
    assert (eN == eN0).all()
    check(label + ': residual (per face)', rel(R, R0))
    check(label + ': jacobian (per face)', rel(J, J0))
    check(label + ': mass flux', rel(flux, flux0))
    check(label + ': face velocity', rel(vel, vel0))
    return R0, J0


def against_proteus(d):
    say('1. generated faces on the damBreak fixture (t=%.4f, %d elements, %d exterior faces)'
        % (float(d['t']), d['mesh_l2g'].shape[0], len(d['exteriorElementBoundariesArray'])))
    dofs = (d['p_dof'], d['u_dof'], d['v_dof'])
    compare_faces(d, dofs, 'vs hand-written')
    # assembled: generated elements + generated faces against proteus
    R, J = vt.vms(d, 'flow_proteus')[:2]
    r, Jg = rt.assemble(d, R, J)
    eN, Rf, Jf, flux, vel = vt.faces(d, 'flow_proteus')
    rf, Jfg = rt.assemble(d, Rf, Jf, eN)
    n = len(r)
    rowptr, colind = d['csrRowIndeces_DofLoops'], d['csrColumnOffsets_DofLoops']
    Jfull = sp.csr_matrix((d['out_globalJacobian'], colind, rowptr), shape=(n, n))
    Jel = sp.csr_matrix((d['out_elem_globalJacobian'], colind, rowptr), shape=(n, n))
    rfull, rel_ = d['out_globalResidual'], d['out_elem_globalResidual']
    check('assembled residual, generated elements + generated faces vs proteus', rel(r + rf, rfull))
    check('assembled jacobian, generated elements + generated faces vs proteus', abs((Jg + Jfg).tocsr() - Jfull).max() / abs(Jfull).max())
    check("proteus's faces alone (out_global - out_elem): residual", rel(rf, rfull - rel_))
    check("proteus's faces alone (out_global - out_elem): jacobian", abs(Jfg.tocsr() - (Jfull - Jel)).max() / abs(Jfull - Jel).max())
    # the boundary outputs proteus returns (the mass flux and ebqe_velocity)
    ebN = d['exteriorElementBoundariesArray']
    check("mass flux vs proteus's `flux`", rel(flux, d['out_flux'].reshape(-1, flux.shape[1])[ebN]))
    check("face velocity vs proteus's `ebqe_velocity`", rel(vel, d['out_ebqe_velocity'][..., :vel.shape[-1]]))
    return Jfull


def random_faces(d, seed=3, label='random flags and values'):
    """The fixture's faces with random boundary data and states: every flag combination of the kernel."""
    rng = np.random.default_rng(seed)
    d2 = dict(d)
    shape = d['ebqe_vf_ext'].shape
    flag = lambda p: (rng.uniform(size=shape) < p).astype(float)
    d2['ebqe_vf_ext'] = rng.uniform(-0.1, 1.1, shape)
    d2['isDOFBoundary_p'] = flag(0.4)
    d2['isAdvectiveFluxBoundary_p'] = flag(0.25)
    d2['ebqe_bc_p_ext'] = rng.normal(size=shape)
    d2['ebqe_bc_flux_mass_ext'] = rng.normal(size=shape)
    for c in 'uv':
        d2['isDOFBoundary_' + c] = flag(0.6)
        d2['isAdvectiveFluxBoundary_' + c] = flag(0.25)
        d2['isDiffusiveFluxBoundary_' + c] = flag(0.25)
        d2['ebqe_bc_%s_ext' % c] = rng.normal(size=shape)
        d2['ebqe_bc_flux_mom_%s_adv_ext' % c] = rng.normal(size=shape)
        d2['ebqe_bc_flux_%s_diff_ext' % c] = rng.normal(size=shape)
    dofs = tuple(rng.normal(size=x.shape) for x in (d['p_dof'], d['u_dof'], d['v_dof']))
    say('2. %s on the fixture\'s faces (%d points; p Dirichlet %.0f%%, mass flux given %.0f%%; random states: inflow and outflow)'
        % (label, shape[0] * shape[1], 100 * d2['isDOFBoundary_p'].mean(), 100 * d2['isAdvectiveFluxBoundary_p'].mean()))
    compare_faces(d2, dofs, 'random')
    for kernel in ('flow_unlagged', 'flow_alias', 'flow_sc_alias'):
        eN0, R0, J0, *_ = vt.faces(d2, 'flow_proteus', dofs=dofs)
        eN, R, J, *_ = vt.faces(d2, kernel, dofs=dofs)
        check('3. the face does not read the lag words: %s = flow_proteus' % kernel, max(rel(R, R0), rel(J, J0)), 0.0)
    return d2, dofs


def boundary_words(d2, dofs):
    """What the spec's weak Dirichlet words do: `form` is the adjoint sign (nonsymmetric -1, incomplete 0) and `penalty` the constant of
    the penalty (C_b / h_n), in place of the driver's. Each against the hand-written faces with that sign and constant."""
    say('3b. the weak Dirichlet words of the spec: form and penalty (flow_nonsym: nonsymmetric; flow_incomplete: incomplete, penalty 10)')
    for kernel, sigma, C_b, driver_C_b in (('flow_nonsym', -1.0, float(d2['C_b']), None), ('flow_incomplete', 0.0, 10.0, 999.0)):
        dd = dict(d2)
        dd['eb_adjoint_sigma'], dd['C_b'] = sigma, C_b
        eN0, R0, J0, *_ = rt.face_terms(dd, dofs)
        eN, R, J, *_ = vt.faces(dd, kernel, dofs=dofs, C_b=driver_C_b)
        check('%s (sigma %+.0f, C_b %g): residual vs hand-written' % (kernel, sigma, C_b), rel(R, R0))
        check('%s: jacobian vs hand-written' % kernel, rel(J, J0))
    # the sign matters: symmetric and nonsymmetric differ by the adjoint term, incomplete has none
    Rs = vt.faces(d2, 'flow_proteus', dofs=dofs)[1]
    Rn = vt.faces(d2, 'flow_nonsym', dofs=dofs)[1]
    Ri = vt.faces(d2, 'flow_incomplete', dofs=dofs, C_b=float(d2['C_b']))[1]
    differ = np.abs(Rs - Rn).max() > 1e-6 and np.abs(Rs - Ri).max() > 1e-6
    global ok_all
    ok_all &= bool(differ)
    say('  %-70s %s' % ('the three forms give different faces (the words are read)', 'ok' if differ else 'FAIL'))


def fd_faces(d2, dofs, n=60, eps=1e-6):
    """The generated Jacobian against central differences of its residual (n random faces, each element's own DOFs perturbed)."""
    ebN = d2['exteriorElementBoundariesArray']
    sel = np.random.default_rng(5).choice(len(ebN), n, replace=False)
    l2g, nodes = d2['mesh_l2g'], d2['mesh_dof']
    eN = d2['elementBoundaryElementsArray'][ebN[sel], 0]
    k = np.ascontiguousarray(d2['elementBoundaryLocalElementBoundariesArray'][ebN[sel], 0], dtype=np.int32)
    ue = np.ascontiguousarray(np.stack([x[l2g[eN]] for x in dofs], axis=1)[:, [1, 2, 0]])
    xi = np.ascontiguousarray(d2['vel_trial_trace_ref'][:, :, 1:])
    ff = vt.face_fields(d2, sel)
    X = nodes[l2g[eN]]

    def run(u):
        return adrh.vms_faces('flow_proteus', 2, X, np.ascontiguousarray(u), k, xi, d2['dS_ref'], ff, np.array([float(d2['C_b'])]))
    J = run(ue)[1]
    worst = 0.0
    for ci in range(3):
        for b in range(3):
            up, um = ue.copy(), ue.copy()
            up[:, ci, b] += eps
            um[:, ci, b] -= eps
            col = (run(up)[0] - run(um)[0]) / (2 * eps)
            worst = max(worst, np.abs(col - J[:, :, :, ci, b]).max() / np.abs(J).max())
    return worst


def three_dimensions():
    say('4. 3D: generated faces on random tetrahedra with random boundary data vs the hand-written 3D faces')
    rng = np.random.default_rng(11)
    nF = 30
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    X = ref[None] * rng.uniform(0.05, 0.2, (nF, 1, 1)) + rng.normal(scale=0.01, size=(nF, 4, 3))
    ue = rng.normal(size=(nF, 4, 4))                        # (face, component in the functor's order v_0, v_1, v_2, p; node)
    k = rng.integers(0, 4, nF).astype(np.int32)
    # the reference faces' quadrature (3 points, face k opposite vertex k), in the element's reference coordinates
    lam = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    xi = np.zeros((4, 3, 3))
    for kk in range(4):
        verts = [j for j in range(4) if j != kk]
        for q in range(3):
            pt = sum(lam[q][m] * ref[verts[m]] for m in range(3))
            xi[kk, q] = pt
    qwf = np.full(3, 1 / 6)
    nQf = 3
    shape = (nF, nQf)
    flag = lambda p: (rng.uniform(size=shape) < p).astype(float)
    vf = rng.uniform(-0.1, 1.1, shape)
    one = np.ones(shape)
    isdof_p, isadv_p, bcp, bcm = flag(0.4), flag(0.25), rng.normal(size=shape), rng.normal(size=shape)
    comps = range(3)
    isdof = [flag(0.6) for _ in comps]
    isadv = [flag(0.25) for _ in comps]
    isdiff = [flag(0.25) for _ in comps]
    bc = [rng.normal(size=shape) for _ in comps]
    bcadv = [rng.normal(size=shape) for _ in comps]
    bcdiff = [rng.normal(size=shape) for _ in comps]
    C_b = 1.5
    # the hand-written kernel's inputs: vf, porosity, penalty, isDOF_p, isAdvFlux_p, bc_p, bc_flux_mass, C_b, sigma, then per component
    cols = [vf, one, one, isdof_p, isadv_p, bcp, bcm, C_b * one, one] + isdof + isadv + isdiff + bc + bcadv + bcdiff
    ff_hand = np.ascontiguousarray(np.stack(cols, axis=-1))
    alpha, Ct, Cd = 31.25, 4.0, 36.0
    params = [998.2, 1.004e-6, 1.205, 1.5e-5, 0.0, -9.8, 0.0, alpha, Ct, Cd, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    hand_ue = np.ascontiguousarray(ue[:, [3, 0, 1, 2]])                      # (p, u, v, w)
    R0, J0, flux0, vel0 = adrh.rans2p_faces(3, X, hand_ue, k, np.ascontiguousarray(xi), qwf, ff_hand, np.array(params))
    cols = [np.clip(vf, 0.0, 1.0), isdof_p, isadv_p, bcp, bcm] + isdof + isadv + isdiff + bc + bcadv + bcdiff
    ff = np.ascontiguousarray(np.stack(cols, axis=-1))
    R, J, flux, vel = adrh.vms_faces('flow_proteus', 3, X, np.ascontiguousarray(ue), k, np.ascontiguousarray(xi), qwf, ff, np.array([C_b]))
    perm = [3, 0, 1, 2]
    Jfun = J
    R, J = R[:, perm], J[:, perm][:, :, :, perm]
    check('3D residual, generated faces vs hand-written (random tets, random flags)', rel(R, R0))
    check('3D jacobian', rel(J, J0))
    check('3D mass flux', rel(flux, flux0))
    check('3D face velocity', rel(vel, vel0))
    # the Jacobian against central differences of the generated residual
    eps = 1e-6
    worst = 0.0
    for ci in range(4):
        for b in range(4):
            up, um = ue.copy(), ue.copy()
            up[:, ci, b] += eps
            um[:, ci, b] -= eps
            Rp = adrh.vms_faces('flow_proteus', 3, X, np.ascontiguousarray(up), k, np.ascontiguousarray(xi), qwf, ff, np.array([C_b]))[0]
            Rm = adrh.vms_faces('flow_proteus', 3, X, np.ascontiguousarray(um), k, np.ascontiguousarray(xi), qwf, ff, np.array([C_b]))[0]
            col = (Rp - Rm) / (2 * eps)
            worst = max(worst, np.abs(col - Jfun[:, :, :, ci, b]).max() / np.abs(Jfun).max())
    check('3D jacobian vs central differences of the generated residual', worst, 1e-6)


def face_words_emitted():
    """The generator marks what the face template cannot take (the elements are still generated): facesAvailable = false and the reason,
    for a spec with the conservative inertia form, weak conditions of different forms, or a diffusion term on the pressure."""
    import copy
    import json
    import subprocess
    import tempfile
    say('5. what the generator says of the faces (generator/inputs/flow_*.json edited: facesAvailable and the reason)')
    inputs = os.path.join(HERE, 'generator', 'inputs')

    def emitted(label, spec, words, available=False):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = os.path.join(tmp, 'in.json'), os.path.join(tmp, 'out.h')
            json.dump(spec, open(src, 'w', encoding='utf-8'), ensure_ascii=False)
            p = subprocess.run([sys.executable, os.path.join(HERE, 'generator', 'generate.py'), out, src], capture_output=True, text=True)
            text = open(out, encoding='utf-8').read() if p.returncode == 0 else p.stderr
        good = p.returncode == 0 and ('facesAvailable = %s' % str(available).lower()) in text and all(w in text for w in words)
        global ok_all
        ok_all &= good
        say('  %-70s %s' % ('%s: facesAvailable = %s%s' % (label, str(available).lower(), ', ' + ', '.join(words) if words else ''), 'ok' if good else 'FAIL'))
    nc = json.load(open(os.path.join(inputs, 'flow_proteus_2d.json'), encoding='utf-8'))
    emitted('as stated (non-conservative, symmetric)', nc, ['adjointSigma = 1.0', 'penalty = -1.0'], available=True)
    emitted('conservative inertia', json.load(open(os.path.join(inputs, 'flow_2d.json'), encoding='utf-8')), ['the conservative inertia form'])
    mixed = copy.deepcopy(nc)
    mixed['boundary_conditions'][0]['form'] = 'nonsymmetric'
    emitted('weak conditions of different forms', mixed, ['different forms'])
    pen = copy.deepcopy(nc)
    pen['boundary_conditions'][0]['penalty'] = 5.0
    emitted('weak conditions with different penalties', pen, ['different penalties'])
    # a diffusion term on the pressure
    pd = copy.deepcopy(nc)
    eq = next(e for e in pd['adr']['equations'] if e['component'] == 'p')
    eq['diffusion'] = {'p': {'rowptr': [0, 1, 2], 'colind': [0, 1], 'a': ['1.0', '1.0'], 'da': {}}}
    emitted('a diffusion term on the pressure', pd, ['a diffusion term of p by p'])


def main(argv):
    say('faces_test: generated exterior faces of the flow functor (module %s)' % os.environ['ADRH_MODULE'])
    path = argv[0] if argv else os.path.join(HERE, 'rans2p_damBreak_he0.05.npz')
    d = dict(np.load(path))
    rt.check_configuration(d)
    assert float(d['useMetrics']) == 1.0 and float(d['eb_adjoint_sigma']) == 1.0, 'the spec: tau metric, form symmetric'
    against_proteus(d)
    d2, dofs = random_faces(d)
    boundary_words(d2, dofs)
    check('2. generated Jacobian vs central differences of the generated residual (random data, 40 faces)', fd_faces(d2, dofs), 1e-6)
    three_dimensions()
    face_words_emitted()
    say('PASS' if ok_all else 'FAIL')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
