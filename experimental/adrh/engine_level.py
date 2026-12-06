"""RDLS's and MCorr's residual and Jacobian calls (the 2D kernels' `calculateResidual(args, useExact)` and
`calculateJacobian(args, useExact)`) answered by their generated functors, from the arguments proteus hands the kernel (recorded by
engine_run.py's ArgumentsDict), as engine_scalar.py does for VOF and NCLS. make(adrh, name) returns (residual, jacobian) for the
sub-problem `name` ('rdls' | 'mcorr'), each taking the recorded arguments of one call and doing what the C++ kernel does to its
output arrays.

  rdls   the generated `rdls_proteus` functor (generator/make_inputs.py: the spec's redistancing + the background diffusion proteus
         adds and the spec does not state, as a diffusion term; SUPG template, Hamiltonian S |grad u| with proteus's frozen-a Jacobian,
         shock capturing at the current u). Written: globalResidual / globalJacobian (+=), q_numDiff_u, q_cfl, q_m, q_u, and the face
         kernel's trace and normalized gradient ebqe_u, ebqe_n (the kernel has no boundary term).
         NOT the functor's: the interface pin (RDLS.h freezeLevelSet: after an element's quadrature the rows of its nodes whose frozen
         value is within eps of zero become (u - u_last) weakDirichletFactor h_e), which is an operation on rows, not a term of the
         weak form (gap note G9; ymf has no word for it), done here in numpy; and q_dH (read only by the subgrid-error lag: a call
         with lag_subgridError set stays proteus's).
  mcorr  the generated `mcorr` functor (Galerkin, engine.h's element kernel; the spec's regularized Heaviside and Dirac of width
         1.5 h, the diffusion 10 h), with q_u, q_r (the functor's reaction) and q_n (grad u / sqrt(1e-8 + |grad u|^2)) at the points
         from the same functor (module `generated_galerkin_points`), and the active marks (1: no solid). NOT the functor's: MCorr's
         mass sum, its Newton-with-a-constraint bookkeeping and the write-back into VOF and NCLS (MCorr.py's coefficients), which
         stay proteus's, as do the solid's cut-cell path (useExact_s: the call stays proteus's).
What the spec states is checked against what the deck set on the kernel, as engine_scalar's is: the engine does not guess.
`supported(d, *extra)` says (True, '') or (False, the reason): the call then stays proteus's and is reported.
"""
import json
import os
import re
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _spec(name):
    with open(os.path.join(HERE, 'generator', 'inputs', name + '_2d.json'), encoding='utf-8') as fh:
        return json.load(fh)


def _node_diameters(d):
    """h_phi at every point: the node diameters interpolated to the point, in CompKernel calculateH_element's summation order."""
    l2g, psi = d['mesh_l2g'], d['u_trial_ref']
    nE, nD = l2g.shape
    h_phi = np.zeros((nE, psi.shape[0]))
    for j in range(nD):
        h_phi += d['nodeDiametersArray'][l2g[:, j]][:, None] * psi[None, :, j]
    return h_phi


class _Timed(object):
    """The module's calls, timed: how much of an engine call is the generated functors and how much the numpy around them."""

    def __init__(self, adrh):
        self.adrh, self.seconds = adrh, 0.0

    def __getattr__(self, name):
        f = getattr(self.adrh, name)
        if not callable(f):
            return f

        def timed(*a, **k):
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                self.seconds += time.perf_counter() - t0
        return timed


def _scatter(target, index, vals):
    """target[index] += vals, summed in the order of the entries (np.add.at's order, without its per-entry overhead)."""
    target += np.bincount(index.ravel(), weights=vals.ravel(), minlength=target.shape[0])


def _csr_add(G, rows, cols, vals):
    _scatter(G, rows[:, :, None] + cols, vals)


def make(adrh, name):
    """(residual, jacobian), each with `.supported` and, on the residual, `.clock` (seconds spent in the module's calls)."""
    clock = _Timed(adrh)
    pair = {'rdls': _make_rdls, 'mcorr': _make_mcorr}[name](clock)
    pair[0].clock = clock
    return pair


# ---------------------------------------------------------------------------------------------------------------------
def _make_rdls(adrh):
    functor = 'rdls_proteus'
    spec = _spec('rdls_proteus')
    eps_fact = float(spec['regularized']['sign']['width'].split('*')[0])       # eps = 0.75 h_phi
    background = float(re.match(r'([0-9.eE+-]+)\*h_e', spec['adr']['equations'][0]['diffusion']['φ']['a'][0]).group(1))
    seen = {}

    def supported(d, useExact=0):
        nS = d['mesh_l2g'].shape[1] - 1
        why = []
        if int(useExact) != 0 or int(d['ELLIPTIC_REDISTANCING']) != 0:
            why.append('useExact / ELLIPTIC_REDISTANCING: the sharp-Heaviside and elliptic paths are proteus\'s')
        if int(d['freezeLevelSet']) != 1:
            why.append('freezeLevelSet 0: the pin is the engine\'s only form')
        if int(d['useTimeIntegration']) != 0:
            why.append('a time term (useTimeIntegration): the spec\'s redistancing is steady')
        if int(d['lag_shockCapturing']) != 0:
            why.append('lag_shockCapturing: the spec states a scalar SUPG lag as no word yet (C19: waits on cekees)')
        # q_dH (aliased by q_dH_last) is the one array of the kernel's the engine does not write: only a subgrid-error lag reads it,
        # and a call that reads what the engine left would be silently wrong, so this is an error and not a fall-back
        assert int(d['lag_subgridError']) == 0, 'lag_subgridError: the engine does not write q_dH, which the lag reads'
        if float(d['useMetrics']) != 1.0:
            why.append('useMetrics != 1')
        if nS != 2:
            why.append('%dD: the generated rdls_proteus is read in 2D' % nS)
        return (not why), '; '.join(why)

    def check_configuration(d):
        nS = d['mesh_l2g'].shape[1] - 1
        info = adrh.functor_info(functor, nS)
        assert info['nFields'] == 3 and not info['scLagged']
        stated = {'shockCapturingDiffusion': info['scFactor'], 'epsFact_redist': eps_fact, 'backgroundDiffusionFactor': background}
        for k, v in stated.items():
            assert float(d[k]) == v, '%s: the deck sets %r, the spec states %r' % (k, d[k], v)
        assert int(d['offset_u']) == 0 and int(d['stride_u']) == 1 and (d['u_l2g'] == d['mesh_l2g']).all()

    def fields(d):
        nE, nQ = d['phi_ls'].shape
        he = np.broadcast_to(d['elementDiameter'][:, None], (nE, nQ))
        return np.ascontiguousarray(np.stack([d['phi_ls'], _node_diameters(d), he], axis=-1))

    def elements(d, fld=None):
        """The generated element integrals with the pin applied: R (nE, nD), J (nE, nD, nD), numDiff, cfl (nE, nQ), ue (nE, nD)."""
        if not seen:
            check_configuration(d)
            seen[True] = True
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        nE, nQ = d['phi_ls'].shape
        fld = fields(d) if fld is None else fld
        xn, ue = d['mesh_dof'][l2g], d['u_dof'][l2g]
        qp = np.ascontiguousarray(d['u_trial_ref'][:, 1:])
        z = np.zeros((nE, nQ))
        R, J, numDiff, cfl = adrh.generated_supg(functor, nS, xn, ue, qp, d['dV_ref'], fld, z, z, d['elementDiameter'], 0.0, False)[:4]
        R, J = np.array(R), np.array(J)
        # the pin: eps is the element's value at its LAST quadrature point (RDLS.h reuses the loop variable)
        last = d['u_weak_internal_bc_dofs'][l2g]
        pinned = np.abs(last) < (eps_fact * fld[:, -1, 1])[:, None]
        wdf_he = float(d['weakDirichletFactor']) * d['elementDiameter']
        R = np.where(pinned, (ue - last) * wdf_he[:, None], R)
        J = np.where(pinned[:, :, None], 0.0, J)
        diag = np.arange(l2g.shape[1])
        J[:, diag, diag] = np.where(pinned, wdf_he[:, None], J[:, diag, diag])
        return R, J, numDiff, cfl, ue

    def residual(d, useExact=0):
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        R, J, numDiff, cfl, ue = elements(d)
        _scatter(d['globalResidual'], l2g, R)
        uq = ue @ np.asarray(d['u_trial_ref']).T
        d['q_u'][:] = uq.reshape(d['q_u'].shape)
        d['q_m'][:] = uq.reshape(d['q_m'].shape)
        d['q_numDiff_u'][:] = np.asarray(numDiff).reshape(d['q_numDiff_u'].shape)
        d['q_cfl'][:] = np.asarray(cfl).reshape(d['q_cfl'].shape)
        # the faces: no boundary term, the trace and its normalized gradient (the functor's face kind is None)
        nExt = int(d['nExteriorElementBoundaries_global'])
        ebN = d['exteriorElementBoundariesArray'][:nExt]
        eN = d['elementBoundaryElementsArray'][ebN, 0]
        k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
        xi = np.ascontiguousarray(d['u_trial_trace_ref'][:, :, 1:])
        nQf = xi.shape[1]
        zf = np.zeros((nExt, nQf))
        out = adrh.generated_faces(functor, nS, d['mesh_dof'][l2g[eN]], d['u_dof'][l2g[eN]], k, xi, d['dS_ref'],
                                   np.zeros((nExt, nQf, 3)), np.zeros((nExt, nQf), dtype=np.int32), zf,
                                   np.zeros((nExt, nQf), dtype=np.int32), zf, zf)
        uT, gN = out[2], out[3]
        d['ebqe_u'][:nExt] = np.asarray(uT).reshape(d['ebqe_u'][:nExt].shape)
        d['ebqe_n'][:nExt, :, :nS] = gN

    def jacobian(d, useExact=0):
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        J = elements(d)[1]
        rows = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)
        cols = np.asarray(d['csrColumnOffsets_u_u']).reshape(nE, nD, nD)
        _csr_add(d['globalJacobian'], rows, cols, J)

    residual.supported = jacobian.supported = supported
    return residual, jacobian


# ---------------------------------------------------------------------------------------------------------------------
def _make_mcorr(adrh):
    functor = 'mcorr'
    spec = _spec('mcorr')
    seen = {}

    def spec_constants():
        """The widths the spec states: the smoothed Heaviside's (the reaction) and Dirac's (its derivative) factor of h, and the
        diffusion's factor of h."""
        eq = spec['adr']['equations'][0]
        width = r'numpy\.less\(([0-9.eE+-]+)\*h'
        heaviside = float(re.search(width, eq['reaction']['r']).group(1))
        dirac = float(re.search(width, eq['reaction']['dr']['φc']).group(1))
        return heaviside, dirac, float(re.match(r'([0-9.eE+-]+)\*h', eq['diffusion']['φc']['a'][0]).group(1))

    heaviside_fact, dirac_fact, diffusion_fact = spec_constants()

    def supported(d, useExact=0):
        why = []
        if int(useExact) != 0 or int(d['useExact_s']) != 0:
            why.append('useExact / useExact_s: the sharp-Heaviside and cut-cell paths are proteus\'s')
        if not (np.all(d['q_porosity'] == 1.0) and (d['phi_solid'] > 0).all()):
            why.append('porosity or a solid in the domain: the generated mcorr states neither')
        if float(d['useMetrics']) != 1.0:
            why.append('useMetrics != 1')
        if d['mesh_l2g'].shape[1] - 1 != 2:
            why.append('the generated mcorr is read in 2D')
        return (not why), '; '.join(why)

    def check_configuration(d):
        assert (float(d['epsFactHeaviside']), float(d['epsFactDirac'])) == (heaviside_fact, dirac_fact), \
            'epsFactHeaviside/Dirac: the deck sets %r/%r, the spec states %r/%r' % (d['epsFactHeaviside'], d['epsFactDirac'], heaviside_fact, dirac_fact)
        assert float(d['epsFactDiffusion']) == diffusion_fact, 'epsFactDiffusion: the deck sets %r, the spec states %r' % (d['epsFactDiffusion'], diffusion_fact)
        assert int(d['offset_u']) == 0 and int(d['stride_u']) == 1 and (d['u_l2g'] == d['mesh_l2g']).all() and (d['r_l2g'] == d['mesh_l2g']).all()

    def fields(d):
        return np.ascontiguousarray(np.stack([d['q_phi'], d['q_H'], _node_diameters(d)], axis=-1))

    def elements(d):
        if not seen:
            check_configuration(d)
            seen[True] = True
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        qp = np.ascontiguousarray(d['x_ref'][:, :nS])
        xn, ue = d['mesh_dof'][l2g], d['u_dof'][l2g]
        fld = fields(d)
        R, J = adrh.generated_galerkin(functor, nS, xn, ue, qp, d['dV_ref'], fld)
        return np.asarray(R), np.asarray(J), (xn, ue, qp, fld)

    def residual(d, useExact=0):
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        R, J, (xn, ue, qp, fld) = elements(d)
        _scatter(d['globalResidual'], l2g, R)
        qu, qr, qg = adrh.generated_galerkin_points(functor, nS, xn, ue, qp, fld)
        d['q_u'][:] = np.asarray(qu).reshape(d['q_u'].shape)
        d['q_r'][:] = np.asarray(qr).reshape(d['q_r'].shape)
        qg = np.asarray(qg)
        norm = np.sqrt(1.0e-8 + (qg * qg).sum(axis=-1))                  # MCorr.h's q_n: grad u / sqrt(1e-8 + |grad u|^2)
        d['q_n'][..., :nS] = qg / norm[..., None]
        for key in ('isActiveR', 'isActiveDOF', 'isActiveElement'):
            d[key][:] = 1
        # the trace on the exterior faces and its normalized gradient (MCorr.py adds them to NCLS's): the same two numbers every
        # level-set model hands on, from the helper RDLS's faces use (grad u / sqrt(1e-8 + |grad u|^2))
        nExt = int(d['nExteriorElementBoundaries_global'])
        ebN = d['exteriorElementBoundariesArray'][:nExt]
        eN = d['elementBoundaryElementsArray'][ebN, 0]
        k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
        xi = np.ascontiguousarray(d['u_trial_trace_ref'][:, :, 1:])
        uT, gN = adrh.rdls_faces(nS, xn[eN], ue[eN], k, xi)
        d['ebqe_u'][:nExt] = np.asarray(uT).reshape(d['ebqe_u'][:nExt].shape)
        d['ebqe_n'][:nExt, :, :nS] = gN

    def jacobian(d, useExact=0):
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        J = elements(d)[1]
        rows = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)
        cols = np.asarray(d['csrColumnOffsets_u_u']).reshape(nE, nD, nD)
        _csr_add(d['globalJacobian'], rows, cols, J)

    residual.supported = jacobian.supported = supported
    return residual, jacobian
