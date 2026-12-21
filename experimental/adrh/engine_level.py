"""RDLS's and MCorr's residual and Jacobian calls (the 2D kernels' `calculateResidual(args, useExact)` and
`calculateJacobian(args, useExact)`) answered by their generated functors, from the arguments proteus hands the kernel (recorded by
engine_run.py's ArgumentsDict), as engine_scalar.py does for VOF and NCLS. make(adrh, name) returns (residual, jacobian) for the
sub-problem `name` ('rdls' | 'mcorr'), each taking the recorded arguments of one call and doing what the C++ kernel does to its
output arrays.

  rdls   the generated `rdls_proteus` functor (generator/make_inputs.py: the spec's redistancing + the background diffusion proteus
         adds and the spec does not state, as a diffusion term; SUPG template, Hamiltonian S |grad u| with proteus's frozen-a Jacobian,
         shock capturing at the current u). Written: globalResidual / globalJacobian (+=), q_numDiff_u, q_cfl, q_m, q_u, and the face
         kernel's trace and normalized gradient ebqe_u, ebqe_n (the kernel has no boundary term).
         The scalar SUPG lag: `lag_subgridError` = 1 (tau's dH from q_dH_last, the previous step's; the strong residual and the adjoint
         the current one) is the spec's `stabilization: {lagged: true}`, the functor `rdls_proteus_sglag`, with q_dH_last as its aLast;
         q_dH (dH at the points) is written, as the kernel does. `lag_subgridError` = 2 (the strong residual lagged too) is not the
         spec's meaning: the call stays proteus's.
         NOT the functor's: the interface pin (RDLS.h freezeLevelSet: after an element's quadrature the rows of its nodes whose frozen
         value is within eps of zero become (u - u_last) weakDirichletFactor h_e), which is an operation on rows, not a term of the
         weak form (gap note G9; ymf has no word for it), done here in numpy.
  mcorr  the generated `mcorr` functor (Galerkin, engine.h's element kernel; the spec's regularized Heaviside and Dirac of width
         1.5 h, the diffusion 10 h), with q_u, q_r (the functor's reaction) and q_n (grad u / sqrt(1e-8 + |grad u|^2)) at the points
         from the same functor (module `generated_galerkin_points`), and the active marks (1: no solid). NOT the functor's: MCorr's
         mass sum, its Newton-with-a-constraint bookkeeping and the write-back into VOF and NCLS (MCorr.py's coefficients), which
         stay proteus's, as do the solid's cut-cell path (a solid in the domain: the call stays proteus's).
         The porosity (`q_porosity` not 1 anywhere) is the `mcorr_theta` functor, in 2D and 3D (a per-point input, ymf's `via: driver`).
         useExact (MCorr.h: the Heaviside of the iterate phi + u is the cut-cell Heaviside of the element's nodal phi + u, exact on the cut
         elements, sharp 0/1 elsewhere): the `mcorr_exact` / `mcorr_theta_exact` functors read it, and the coefficient of the Jacobian's
         reaction term, as per-point inputs H_phi_phic and D_phi_phic (ymf: exact_cut_cells of phi + phic; phi is read too) (module `mcorr_exact`: proteus's own equivalent_polynomials on phi + u, as RDLS's
         `rdls_sign` for its sign). The Jacobian is proteus's ANALYTIC route, dr = porosity D / max(|grad(phi + u)|, 1e-12) with D the
         surface Dirac of the same fit (`exactJacobian` 'analytic', and 'auto' when the quadrature is exact to degree 4, as the deck's
         useExact rule, order 6, is). The nodal finite-difference route (`exact_jacobian_fd` = 1, the quadrature of degree < 4 under 'auto'
         or `exactJacobian='fd'`) is not the engine's: `jacobian.refused` says so and that call stays proteus's, reported by name.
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
    functors = ('rdls_proteus', 'rdls_proteus_sglag')           # by lag_subgridError 0 | 1
    exact_functors = ('rdls_proteus_exact', 'rdls_proteus_exact_sglag')     # the same with useExact: the sign's Heaviside H_phi_s a per-point input (ymf's `exact_cut_cells`)
    spec = _spec('rdls_proteus')
    eps_fact = float(spec['regularized']['sign']['width'].split('*')[0])       # eps = 0.75 h_phi
    background = float(re.match(r'([0-9.eE+-]+)\*h_e', spec['adr']['equations'][0]['diffusion']['φ']['a'][0]).group(1))
    seen = {}

    def supported(d, useExact=0):
        nS = d['mesh_l2g'].shape[1] - 1
        why = []
        if int(d['ELLIPTIC_REDISTANCING']) != 0:
            why.append('ELLIPTIC_REDISTANCING: the elliptic path is proteus\'s')
        if int(useExact) != 0 and d['phi_ls'].shape[1] not in (3, 4, 5, 6, 7, 12):
            why.append('useExact with %d points per element: the moment fit is built for 3-7 and 12' % d['phi_ls'].shape[1])
        if int(d['freezeLevelSet']) != 1:
            why.append('freezeLevelSet 0: the pin is the engine\'s only form')
        if int(d['useTimeIntegration']) != 0:
            why.append('a time term (useTimeIntegration): the spec\'s redistancing is steady')
        if int(d['lag_shockCapturing']) != 0:
            why.append('lag_shockCapturing: the generated rdls_proteus states the viscosity at the current iterate (the spec: lagged false)')
        if int(d['lag_subgridError']) not in (0, 1):
            why.append('lag_subgridError %d: only tau\'s lag (1) is the spec\'s `lagged`; lagging the strong residual too is proteus\'s' % int(d['lag_subgridError']))
        if float(d['useMetrics']) != 1.0:
            why.append('useMetrics != 1')
        return (not why), '; '.join(why)

    def functor_of(d, useExact=0):
        return (exact_functors if int(useExact) != 0 else functors)[int(d['lag_subgridError'])]

    def exact_sign(d, nS, fld):
        """RDLS.h's S = H - ImH with useExact, per point: gf.calculate on the element's nodal phi_dof, then gf.H / gf.ImH of
        (eps, phi_ls at the point) (freezeLevelSet: u0 = phi_ls). mcorr.h's RdlsSign, the same equivalent_polynomials code."""
        l2g = d['mesh_l2g']
        xn = np.ascontiguousarray(d['mesh_dof'][l2g])
        phi_e = np.ascontiguousarray(d['phi_dof'][d['u_l2g']])
        eps = eps_fact * fld[:, :, 1]                                       # epsFact_redist h_phi (useMetrics 1)
        xref = np.ascontiguousarray(d['x_ref'], dtype=np.float64)
        S, icase = adrh.rdls_sign(nS, xn, phi_e, xref, np.ascontiguousarray(eps), np.ascontiguousarray(d['phi_ls']), 1)
        return np.asarray(S), np.asarray(icase)

    def check_configuration(d):
        nS = d['mesh_l2g'].shape[1] - 1
        for functor in functors + exact_functors:
            info = adrh.functor_info(functor, nS)
            assert info['nFields'] == (4 if functor in exact_functors else 3) and not info['scLagged']
            assert info['subgridLagged'] == (functor in (functors[1], exact_functors[1]))
        stated = {'shockCapturingDiffusion': info['scFactor'], 'epsFact_redist': eps_fact, 'backgroundDiffusionFactor': background}
        for k, v in stated.items():
            assert float(d[k]) == v, '%s: the deck sets %r, the spec states %r' % (k, d[k], v)
        assert int(d['offset_u']) == 0 and int(d['stride_u']) == 1 and (d['u_l2g'] == d['mesh_l2g']).all()

    def fields(d):
        nE, nQ = d['phi_ls'].shape
        he = np.broadcast_to(d['elementDiameter'][:, None], (nE, nQ))
        return np.ascontiguousarray(np.stack([d['phi_ls'], _node_diameters(d), he], axis=-1))

    def elements(d, fld=None, useExact=0):
        """The generated element integrals with the pin applied: R (nE, nD), J (nE, nD, nD), numDiff, cfl (nE, nQ), ue (nE, nD).
        useExact: the sign is the cut-cell Heaviside (exact_sign), the fields (phi_s, H_phi_s, h_phi, h_e)."""
        if not seen:
            check_configuration(d)
            seen[True] = True
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        nE, nQ = d['phi_ls'].shape
        fld = fields(d) if fld is None else fld
        if int(useExact) != 0:
            S, _ = exact_sign(d, nS, fld)
            # ymf's exact_cut_cells word: the functor reads the Heaviside H_phi_s (sign = 2 H - 1), RDLS.h's S = H - ImH = 2 H - 1
            fld = np.ascontiguousarray(np.stack([fld[..., 0], (S + 1.0) / 2.0, fld[..., 1], fld[..., 2]], axis=-1))
        xn, ue = d['mesh_dof'][l2g], d['u_dof'][l2g]
        qp = np.ascontiguousarray(d['u_trial_ref'][:, 1:])
        z = np.zeros((nE, nQ))
        args = (functor_of(d, useExact), nS, xn, ue, qp, d['dV_ref'], fld, z, z, d['elementDiameter'], 0.0, False)
        # aLast: the previous step's dH, read by the lagging functor only (the other ignores it); aOut is dH at this iterate (q_dH)
        aLast = np.ascontiguousarray(d['q_dH_last'][..., :nS]) if int(d['lag_subgridError']) == 1 else np.zeros((nE, nQ, nS))
        R, J, numDiff, cfl, _, dH = adrh.generated_supg_lag(*args, aLast)
        R, J = np.array(R), np.array(J)
        # the pin: eps is the element's value at its LAST quadrature point (RDLS.h reuses the loop variable)
        last = d['u_weak_internal_bc_dofs'][l2g]
        h_last = fld[:, -1, 2 if int(useExact) != 0 else 1]                 # h_phi at the last point
        pinned = np.abs(last) < (eps_fact * h_last)[:, None]
        wdf_he = float(d['weakDirichletFactor']) * d['elementDiameter']
        R = np.where(pinned, (ue - last) * wdf_he[:, None], R)
        J = np.where(pinned[:, :, None], 0.0, J)
        diag = np.arange(l2g.shape[1])
        J[:, diag, diag] = np.where(pinned, wdf_he[:, None], J[:, diag, diag])
        return R, J, numDiff, cfl, ue, np.asarray(dH)

    def residual(d, useExact=0):
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        R, J, numDiff, cfl, ue, dH = elements(d, useExact=useExact)
        _scatter(d['globalResidual'], l2g, R)
        uq = ue @ np.asarray(d['u_trial_ref']).T
        d['q_u'][:] = uq.reshape(d['q_u'].shape)
        d['q_m'][:] = uq.reshape(d['q_m'].shape)
        d['q_numDiff_u'][:] = np.asarray(numDiff).reshape(d['q_numDiff_u'].shape)
        d['q_cfl'][:] = np.asarray(cfl).reshape(d['q_cfl'].shape)
        d['q_dH'][..., :nS] = dH
        # the faces: no boundary term, the trace and its normalized gradient (the functor's face kind is None)
        nExt = int(d['nExteriorElementBoundaries_global'])
        ebN = d['exteriorElementBoundariesArray'][:nExt]
        eN = d['elementBoundaryElementsArray'][ebN, 0]
        k = np.ascontiguousarray(d['elementBoundaryLocalElementBoundariesArray'][ebN, 0], dtype=np.int32)
        xi = np.ascontiguousarray(d['u_trial_trace_ref'][:, :, 1:])
        nQf = xi.shape[1]
        zf = np.zeros((nExt, nQf))
        out = adrh.generated_faces(functor_of(d), nS, d['mesh_dof'][l2g[eN]], d['u_dof'][l2g[eN]], k, xi, d['dS_ref'],
                                   np.zeros((nExt, nQf, 3)), np.zeros((nExt, nQf), dtype=np.int32), zf,
                                   np.zeros((nExt, nQf), dtype=np.int32), zf, zf)
        uT, gN = out[2], out[3]
        d['ebqe_u'][:nExt] = np.asarray(uT).reshape(d['ebqe_u'][:nExt].shape)
        d['ebqe_n'][:nExt, :, :nS] = gN

    def jacobian(d, useExact=0):
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        J = elements(d, useExact=useExact)[1]
        rows = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)
        cols = np.asarray(d['csrColumnOffsets_u_u']).reshape(nE, nD, nD)
        _csr_add(d['globalJacobian'], rows, cols, J)

    def configure(d):
        if not seen:
            check_configuration(d)
            seen[True] = True

    residual.supported = jacobian.supported = supported
    residual.configure, residual.functor_of, residual.eps_fact = configure, functor_of, eps_fact       # the C++ driver's hooks (engine_driver.py)
    return residual, jacobian


# ---------------------------------------------------------------------------------------------------------------------
def _make_mcorr(adrh):
    spec = _spec('mcorr')
    seen = {}
    functors = ('mcorr', 'mcorr_theta')                   # by the porosity: 1 everywhere | a field
    exact_functors = ('mcorr_exact', 'mcorr_theta_exact')   # the same with useExact: the Heaviside of the iterate Hx and its derivative Dx per-point inputs

    def spec_constants():
        """The widths the spec states: the smoothed Heaviside's (the reaction) and Dirac's (its derivative) factor of h, and the
        diffusion's factor of h."""
        eq = spec['adr']['equations'][0]
        width = r'numpy\.less\(([0-9.eE+-]+)\*h'
        heaviside = float(re.search(width, eq['reaction']['r']).group(1))
        dirac = float(re.search(width, eq['reaction']['dr']['φc']).group(1))
        return heaviside, dirac, float(re.match(r'([0-9.eE+-]+)\*h', eq['diffusion']['φc']['a'][0]).group(1))

    heaviside_fact, dirac_fact, diffusion_fact = spec_constants()

    def has_solid(d):
        """A solid in the call: the solid's level set is not above 0 (points) or 1e-8 (nodes) everywhere (proteus's MCorr.h takes the cut-cell path
        for every element; with none of them cut or inside, it is the plain one)."""
        return not ((d['phi_solid'] > 0).all() and (d['phi_solid_nodes'] > 1.0e-8).all())

    def supported(d, useExact=0):
        why = []
        if int(useExact) != 0 and d['x_ref'].shape[0] not in (1, 3, 4, 5, 6, 7, 12, 14, 15, 24):
            why.append('useExact with %d points per element: no moment-fit instance for it' % d['x_ref'].shape[0])
        if has_solid(d):
            # the solid's cut-cell path (C19 close-out, item a): H_s per point (module mcorr_solid_case) in the functor `mcorr_theta_solid`, the
            # ghost penalty on the cut faces, the active marks; MCorr.py's masking stays proteus's
            if int(d['useExact_s']) == 0:
                why.append('a solid with useExact_s = 0: the cut-cell path is the engine\'s only with the moment fit')
            if int(useExact) != 0:
                why.append('MCorr useExact together with a solid: the iterate\'s and the solid\'s moment fits in one call are proteus\'s')
            if d['x_ref'].shape[0] not in (3, 4, 5, 6, 7):
                why.append('a solid with %d points per element: no moment-fit instance for it' % d['x_ref'].shape[0])
            for k in ('elementBoundaryDiameter', 'ghost_penalty_constant', 'elementBoundariesArray'):
                if k not in d:
                    why.append('a solid: the ghost penalty needs %s' % k)
        if float(d['useMetrics']) != 1.0:
            why.append('useMetrics != 1')
        return (not why), '; '.join(why)

    def refused(d, useExact=0):
        """The Jacobian's own refusal: the nodal finite-difference route of the exact Heaviside's derivative is proteus's (the design note's
        route b); the analytic one is the engine's. With a solid the Jacobian needs the face CSR offsets (csrColumnOffsets_eb_u_u)."""
        if has_solid(d) and 'csrColumnOffsets_eb_u_u' not in d:
            return 'a solid: the ghost penalty\'s CSR offsets (csrColumnOffsets_eb_u_u) are not in the call'
        if int(useExact) != 0 and int(d.get('exact_jacobian_fd', 0)) == 1:
            return 'useExact with exact_jacobian_fd = 1 (the quadrature is exact to degree < 4 under exactJacobian auto, or fd was asked): the nodal finite-difference Jacobian is proteus\'s'
        return ''

    def check_configuration(d):
        assert (float(d['epsFactHeaviside']), float(d['epsFactDirac'])) == (heaviside_fact, dirac_fact), \
            'epsFactHeaviside/Dirac: the deck sets %r/%r, the spec states %r/%r' % (d['epsFactHeaviside'], d['epsFactDirac'], heaviside_fact, dirac_fact)
        assert float(d['epsFactDiffusion']) == diffusion_fact, 'epsFactDiffusion: the deck sets %r, the spec states %r' % (d['epsFactDiffusion'], diffusion_fact)
        assert int(d['offset_u']) == 0 and int(d['stride_u']) == 1 and (d['u_l2g'] == d['mesh_l2g']).all() and (d['r_l2g'] == d['mesh_l2g']).all()
        nS = d['mesh_l2g'].shape[1] - 1
        assert [adrh.functor_info(f, nS)['nFields'] for f in functors + exact_functors + ('mcorr_theta_solid',)] == [3, 4, 5, 6, 5]

    def functor_of(d, useExact=0):
        if has_solid(d):
            return 'mcorr_theta_solid'
        return (exact_functors if int(useExact) != 0 else functors)[0 if np.all(d['q_porosity'] == 1.0) else 1]

    def exact_fields(d, nS, xn, ue):
        """The Heaviside of the iterate and the Jacobian's reaction coefficient at the points (module `mcorr_exact`, proteus's
        equivalent_polynomials on the element's nodal phi + u, as MCorr.h's `element_phi`): Hx, Dx (nE, nQ)."""
        l2g = d['u_l2g']
        phi_e = np.ascontiguousarray(d['phi_dof'][l2g] + d['u_dof'][l2g])
        xref = np.ascontiguousarray(d['x_ref'], dtype=np.float64)
        Hx, Dx, _ = adrh.mcorr_exact(nS, np.ascontiguousarray(xn), phi_e, xref, np.ascontiguousarray(xref[:, :nS]))
        return np.asarray(Hx), np.asarray(Dx)

    solid_cache = {}

    def solid_case(d):
        """(icase (nE), H_s (nE, nQ)) of the solid at the call's points: MCorr.h's gf_s.calculate on the element's nodal phi_solid_nodes, then
        gf_s.H(0, phi_solid) per point. Cached for the call (the residual's and the Jacobian's share it)."""
        key = (id(d['phi_solid_nodes']), id(d['phi_solid']))
        if solid_cache.get('key') != key or not np.array_equal(solid_cache['phi_s'], d['phi_solid_nodes']) or not np.array_equal(solid_cache['phi_q'], d['phi_solid']):
            l2g = d['mesh_l2g']
            nS = l2g.shape[1] - 1
            icase, Hs = adrh.mcorr_solid_case(nS, np.ascontiguousarray(d['mesh_dof'][l2g]), np.ascontiguousarray(d['phi_solid_nodes']), l2g,
                                              np.ascontiguousarray(d['x_ref'], dtype=np.float64), np.ascontiguousarray(d['phi_solid']), int(d['useExact_s']))
            solid_cache.update(key=key, phi_s=np.array(d['phi_solid_nodes'], copy=True), phi_q=np.array(d['phi_solid'], copy=True),
                               icase=np.asarray(icase), Hs=np.asarray(Hs))
        return solid_cache['icase'], solid_cache['Hs']

    def fields(d, nS, xn, ue, useExact=0):
        h = _node_diameters(d)
        if int(useExact) != 0:                  # the spec's reads in order: phi (read, not used by the functor), chi_h, [theta,] H_phi_phic, D_phi_phic, h
            Hx, Dx = exact_fields(d, nS, xn, ue)
            cols = [d['q_phi'], d['q_H']] + ([d['q_porosity']] if functor_of(d, useExact) == exact_functors[1] else []) + [Hx, Dx, h]
        elif has_solid(d):                    # the spec's reads in order: phi, chi_h, theta, Hs, h
            cols = [d['q_phi'], d['q_H'], d['q_porosity'], solid_case(d)[1], h]
        elif functor_of(d) == functors[0]:
            cols = [d['q_phi'], d['q_H'], h]
        else:
            cols = [d['q_phi'], d['q_H'], d['q_porosity'], h]
        return np.ascontiguousarray(np.stack(cols, axis=-1))

    def elements(d, useExact=0):
        if not seen:
            check_configuration(d)
            seen[True] = True
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        qp = np.ascontiguousarray(d['x_ref'][:, :nS])
        xn, ue = d['mesh_dof'][l2g], d['u_dof'][l2g]
        fld = fields(d, nS, xn, ue, useExact)
        R, J = adrh.generated_galerkin(functor_of(d, useExact), nS, xn, ue, qp, d['dV_ref'], fld)
        return np.asarray(R), np.asarray(J), (xn, ue, qp, fld)

    def ghost(d, nS, xn, ue):
        """The ghost penalty on the solid's cut faces (MCorr.h's cutfem_boundaries loop): (faces, Rf (nF, 2, nD), Jf (nF, 2, nD, 2, nD))."""
        l2g = d['mesh_l2g']
        return adrh.mcorr_ghost(nS, xn, ue, np.ascontiguousarray(d['phi_solid_nodes']), l2g, np.ascontiguousarray(solid_case(d)[0], dtype=np.int32),
                                d['elementBoundariesArray'], d['elementBoundaryElementsArray'],
                                d['elementBoundaryLocalElementBoundariesArray'], d['elementBoundaryDiameter'], float(d['ghost_penalty_constant']))

    def ghost_residual(d, nS, xn, ue):
        faces, Rf, Jf = ghost(d, nS, xn, ue)
        side = d['mesh_l2g'][d['elementBoundaryElementsArray'][faces]]            # (nF, 2, nD): the dofs of each side's element
        _scatter(d['globalResidual'], side, Rf)

    def ghost_jacobian(d, nS, xn, ue):
        """The ghost penalty's blocks into proteus's CSR: row of (side s, dof i) + csrColumnOffsets_eb_u_u[face, s, t, i, j] (MCorr.h u_u_nz)."""
        l2g = d['mesh_l2g']
        nE, nD = l2g.shape
        faces, Rf, Jf = ghost(d, nS, xn, ue)
        if len(faces) == 0:
            return
        rows = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)
        offs = np.asarray(d['csrColumnOffsets_eb_u_u']).reshape(-1, 2, 2, nD, nD)[faces]
        eN = d['elementBoundaryElementsArray'][faces]                           # (nF, 2)
        idx = rows[eN][:, :, :, None, None] + offs.transpose(0, 1, 3, 2, 4)      # (nF, s, i, t, j), the layout of Jf
        _scatter(d['globalJacobian'], idx, Jf)

    def residual(d, useExact=0):
        l2g = d['mesh_l2g']
        nS = l2g.shape[1] - 1
        residual.used[functor_of(d, useExact)] = residual.used.get(functor_of(d, useExact), 0) + 1
        R, J, (xn, ue, qp, fld) = elements(d, useExact)
        _scatter(d['globalResidual'], l2g, R)
        solid = has_solid(d)
        if solid:
            ghost_residual(d, nS, xn, ue)
            # q_r is r without H_s (MCorr.h): the point outputs are the plain functor's, on the fields without H_s
            fld = np.ascontiguousarray(np.delete(fld, 3, axis=-1))
            functor_pts = functors[1]                  # the solid path's fields always carry theta
        else:
            functor_pts = functor_of(d, useExact)
        qu, qr, qg = adrh.generated_galerkin_points(functor_pts, nS, xn, ue, qp, fld)
        d['q_u'][:] = np.asarray(qu).reshape(d['q_u'].shape)
        d['q_r'][:] = np.asarray(qr).reshape(d['q_r'].shape)
        qg = np.asarray(qg)
        norm = np.sqrt(1.0e-8 + (qg * qg).sum(axis=-1))                  # MCorr.h's q_n: grad u / sqrt(1e-8 + |grad u|^2)
        d['q_n'][..., :nS] = qg / norm[..., None]
        if solid:
            icase = solid_case(d)[0]
            active = (icase == 0) | (icase == 1)
            d['isActiveElement'][:] = active.astype(d['isActiveElement'].dtype)
            d['isActiveR'][:] = 0
            d['isActiveDOF'][:] = 0
            d['isActiveR'][l2g[active].ravel()] = 1.0          # offset_u 0, stride_u 1 (check_configuration)
            d['isActiveDOF'][l2g[active].ravel()] = 1.0
        else:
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
        _, J, (xn, ue, qp, fld) = elements(d, useExact)
        rows = np.asarray(d['csrRowIndeces_u_u']).reshape(nE, nD)
        cols = np.asarray(d['csrColumnOffsets_u_u']).reshape(nE, nD, nD)
        _csr_add(d['globalJacobian'], rows, cols, J)
        if has_solid(d):
            ghost_jacobian(d, nD - 1, xn, ue)

    def configure(d):
        if not seen:
            check_configuration(d)
            seen[True] = True

    residual.supported = jacobian.supported = supported
    residual.configure, residual.functor_of, residual.has_solid = configure, functor_of, has_solid       # the C++ driver's hooks (engine_driver.py)
    residual.used = {}          # the functors that answered a residual call, and how many times
    jacobian.refused = refused
    return residual, jacobian
