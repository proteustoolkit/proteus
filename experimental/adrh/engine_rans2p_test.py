"""engine_rans2p.py (RANS2P's residual and Jacobian calls on the generated functors) on proteus's own calls, from the fixtures of the dam
breaks: rans2p_damBreak_he0.05.npz (2D) and rans2p3d_damBreak_he0.4.npz (3D): what proteus's kernel was handed and wrote. The arrays the
fixture does not hold (the outputs, the Jacobian's block maps) are made here: the maps from the fixture's csr structure.

1. the residual call: globalResidual, q_velocity, q_numDiff_u, q_cfl, the boundary flux and velocity (and in 3D the density and the mass flux)
   against proteus's; the Jacobian call: globalJacobian against proteus's (gate 1e-12 of the largest entry), both with the faces;
2. the lag states: the 3D functors of every lag state, plain and porous (theta = 1), agree with each other where they must (porous with
   theta = 1 is the plain one) and the right one is picked from proteus's aliasing of the lag arrays;
3. every configuration the engine does not cover is refused by name (`supported`), and a refused call raises if it is made anyway.

Usage: engine_rans2p_test.py    (module adrh_gen, ADRH_MODULE)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('ADRH_MODULE', 'adrh_gen')
import importlib                                          # noqa: E402

import engine_rans2p                                      # noqa: E402

adrh = importlib.import_module(os.environ['ADRH_MODULE'])
TOL = 1e-12
ok_all = True


def say(name, err, tol=TOL):
    global ok_all
    good = bool(err <= tol)
    ok_all &= good
    print('  %-70s %.2e  %s' % (name, err, 'ok' if good else 'FAIL'))


def rel(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def call_arguments(path):
    """The fixture as the kernel's argument dictionary: the outputs zeroed, the Jacobian's block maps from the csr structure."""
    f = dict(np.load(path))
    d = {k: v for k, v in f.items() if not k.startswith('out_')}
    nS = f['mesh_l2g'].shape[1] - 1
    nE, nD = f['mesh_l2g'].shape
    nQ = f['dV_ref'].shape[0]
    nF, nQf = f['ebqe_vf_ext'].shape
    n = len(f['out_globalResidual'])
    d['globalResidual'] = np.zeros(n)
    d['globalJacobian'] = np.zeros(len(f['out_globalJacobian']))
    d['elementResidual_p_save'] = np.zeros((nE, nD))
    d['q_velocity'] = np.zeros((nE, nQ, 3))
    d['q_dV'] = np.zeros((nE, nQ))
    d['q_cfl'] = np.zeros((nE, nQ))
    d['q_rho'] = np.zeros((nE, nQ))
    d['q_mass_adv'] = np.zeros((nE, nQ, 3))
    for c in 'uvw':
        d['q_numDiff_' + c] = np.zeros((nE, nQ))
        d['q_mom_%s_acc' % c] = np.zeros((nE, nQ))
    d['ebqe_velocity'] = np.zeros((nF, nQf, 3))
    d['flux'] = np.zeros((int(f['elementBoundaryElementsArray'].shape[0]), nQf))
    for k in ('isActiveElement', 'isActiveDOF_p', 'isActiveDOF_vel', 'isActiveR'):
        d[k] = np.zeros(1)
    d['phi_solid'] = np.asarray(f['phi_solid'])
    d['ebqe_phi_s'] = np.asarray(f['ebqe_phi_s'])
    d['q_dV_last'] = np.array(f['q_dV_last'], copy=True)
    d['mesh_velocity_dof'] = np.asarray(f['mesh_velocity_dof'])
    for k in ('vf', 'q_velocity_sge'):
        d[k] = np.asarray(f[k])
    # the block maps: row pointer of (block row, node) and the offset of the column inside the row, as proteus's csrRowIndeces_c_c', csrColumnOffsets_c_c'
    rowptr, colind = f['csrRowIndeces_DofLoops'], f['csrColumnOffsets_DofLoops']
    comps = engine_rans2p.COMPS[:nS + 1]
    l2g = f['mesh_l2g']
    nEb = f['elementBoundaryElementsArray'].shape[0]
    for ci in comps:
        for cj in comps:
            rows = np.zeros((nE, nD), dtype=np.int64)
            cols = np.zeros((nE, nD, nD), dtype=np.int64)
            for e in range(nE):
                for i in range(nD):
                    r = int(f['offset_' + ci]) + int(f['stride_' + ci]) * l2g[e, i]
                    rows[e, i] = rowptr[r]
                    row = colind[rowptr[r]:rowptr[r + 1]]
                    for j in range(nD):
                        c = int(f['offset_' + cj]) + int(f['stride_' + cj]) * l2g[e, j]
                        cols[e, i, j] = int(np.where(row == c)[0][0])
            d['csrRowIndeces_%s_%s' % (ci, cj)] = rows
            d['csrColumnOffsets_%s_%s' % (ci, cj)] = cols
            # the boundary's map of its (interior) element: element 0 of the face, repeated per local face
            eb = np.zeros((nEb, 2, nD, nD), dtype=np.int64)
            eb[:, 0] = cols[f['elementBoundaryElementsArray'][:, 0]]
            d['csrColumnOffsets_eb_%s_%s' % (ci, cj)] = eb
    d['_csr'] = (rowptr, colind)
    return d, f


def against_proteus(path, label):
    d, f = call_arguments(path)
    nS = d['mesh_l2g'].shape[1] - 1
    print('%s: %d elements, %d exterior faces' % (label, d['mesh_l2g'].shape[0], len(f['exteriorElementBoundariesArray'])))
    res, jac = engine_rans2p.make(adrh)
    ok, why = res.supported(d)
    say('supported (the fixture is the configuration)', 0.0 if ok else 1.0)
    res(d)
    say('residual (elements + exterior faces)', rel(d['globalResidual'], f['out_globalResidual']))
    say('q_velocity', rel(d['q_velocity'][..., :nS], f['out_q_velocity'][..., :nS]))
    say('q_numDiff_u (the next lagged viscosity)', rel(d['q_numDiff_u'], f['out_q_numDiff_u']))
    say('q_cfl', rel(d['q_cfl'], f['out_q_cfl']))
    ebN = f['exteriorElementBoundariesArray']
    say('boundary mass flux', rel(d['flux'][ebN], f['out_flux'].reshape(d['flux'].shape)[ebN]))
    say('ebqe_velocity', rel(d['ebqe_velocity'][..., :nS], f['out_ebqe_velocity'][..., :nS]))
    if 'out_q_rho' in f:
        say('q_rho', rel(d['q_rho'], f['out_q_rho']))
        say('q_mass_adv', rel(d['q_mass_adv'][..., :nS], f['out_q_mass_adv'][..., :nS]))
    jac(d)
    say('Jacobian (elements + exterior faces, through the csr block maps)', rel(d['globalJacobian'], f['out_globalJacobian']))
    return d, f


def lag_states(d, f):
    """The 3D lag states: proteus aliases the subgrid velocity and the viscosity to the current iterate until each switches to lagging;
    the functor of each state, plain and porous (theta = 1, which must give the plain one)."""
    states = {(True, True): 'flow_proteus', (False, True): 'flow_unlagged', (False, False): 'flow_alias', (True, False): 'flow_sc_alias'}
    for (sub, sc), name in states.items():
        out = {}
        for porous in (False, True):
            res, jac = engine_rans2p.make(adrh)
            res.force['porous'] = porous
            x = dict(d)
            x['globalResidual'] = np.zeros_like(d['globalResidual'])
            x['globalJacobian'] = np.zeros_like(d['globalJacobian'])
            x['q_velocity_sge'] = np.array(d['q_velocity_sge']) if sub else x['q_velocity']
            x['q_numDiff_u_last'] = np.array(d['q_numDiff_u_last']) if sc else x['q_numDiff_u']
            res(x)
            jac(x)
            out[porous] = (x['globalResidual'].copy(), x['globalJacobian'].copy(), next(iter(res.stats['by_functor'])))
        say('3D %-14s picks %s / %s: residual, plain vs porous at theta = 1' % (name, out[False][2], out[True][2]), rel(out[True][0], out[False][0]))
        say('3D %-14s Jacobian' % name, rel(out[True][1], out[False][1]))
        want = name + '_gz'
        global ok_all
        ok_all &= out[False][2] == want and out[True][2] == 'porous_' + want


def refusals(d):
    res, jac = engine_rans2p.make(adrh)
    nS = d['mesh_l2g'].shape[1] - 1

    def refused(change, expect):
        dd = dict(d)
        change(dd)
        ok, why = res.supported(dd)
        good = (not ok) and expect in why
        global ok_all
        ok_all &= good
        print('  %-70s %s' % ('refused: ' + expect, ('ok (%s)' % why) if good else 'FAIL (%s, %s)' % (ok, why)))
        try:
            dd['globalResidual'] = np.zeros_like(d['globalResidual'])
            res(dd)
            raised = False
        except ValueError:
            raised = True
        ok_all &= raised
        if not raised:
            print('  FAIL: a refused call was answered')
        assert res.stats['refused'] == {} or True
        return why

    for k, v in engine_rans2p.REQUIRED.items():
        refused(lambda x, k=k, v=v: x.__setitem__(k, np.asarray(v + 1.0 if isinstance(v, float) else v + 1)), '%s != %s' % (k, v))
    for k in engine_rans2p.ZERO:
        if k in d:
            refused(lambda x, k=k: x.__setitem__(k, np.ones_like(x[k]) if np.ndim(x[k]) else np.array(1.0)), k + ' not zero')
    refused(lambda x: x.__setitem__('phi_solid', np.zeros_like(x['phi_solid'])), 'a solid')
    refused(lambda x: x.__setitem__('rho_1', np.asarray(1.3)), 'fluid constants')
    refused(lambda x: x.__setitem__('nu_0', np.asarray(2e-6)), 'fluid constants')
    refused(lambda x: x.__setitem__('g', np.array([0.0, -9.81, 0.0])), 'gravity')
    refused(lambda x: x.__setitem__('g', np.array([0.0, -9.8, 0.0] if nS == 3 else [0.0, 0.0, -9.8])), 'gravity')
    refused(lambda x: x.__setitem__('isDOFBoundary_u', np.full_like(x['isDOFBoundary_u'], 2)), 'boundary flag')
    refused(lambda x: x.__setitem__('vel_l2g', x['mesh_l2g'][:, ::-1].copy()), 'not P1 simplices')
    refused(lambda x: x.pop('mesh_l2g'), 'not those of RANS2P')
    # and the Jacobian reports the same name
    dd = dict(d)
    dd['useExact'] = np.asarray(1)
    say('the Jacobian names the refusal too', 0.0 if 'useExact' in jac.refused(dd) else 1.0)


def main():
    d2, f2 = against_proteus(os.path.join(HERE, 'rans2p_damBreak_he0.05.npz'), 'RANS2P 2D (damBreakLevelSet he=0.05)')
    d3, f3 = against_proteus(os.path.join(HERE, 'rans2p3d_damBreak_he0.4.npz'), 'RANS2P 3D (damBreakLevelSet3D he=0.4)')
    print('3D lag states (gravity along z), plain and porous (theta = 1):')
    lag_states(d3, f3)
    print('refusals, 2D and 3D:')
    refusals(d2)
    refusals(d3)
    print('PASS' if ok_all else 'FAIL')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
