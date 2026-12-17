// The exterior faces of the flow system (vms.h's functors), as one template over the spec's slots: C19 faces round (2026-12-02).
// rans2p.h's navierStokesExteriorFace is the hand-written original (RANS2P2D.h's exterior loops); this template does what it does
// from the same slots the element template reads (m, dm, f, df, a of every equation: the functor's `evaluate` at the face's
// quadrature point, over the dual numbers of vmsElement) and from what the spec's boundary declaration says. Nothing is named after a
// model. The Jacobian is the exact derivative of the face residual by forward-mode AD (dual.h), as for the elements: the upwinded
// inflow differentiates the normal speed too.
//
// What the spec states (generator constants of the functor): the form of a weak Dirichlet condition (`form: symmetric | nonsymmetric |
// incomplete`: the adjoint consistency sign sigma = +1 | -1 | 0) and a penalty if it names one (C_b, else the driver's); the
// diffusion tensors' stored entries (the penalty's coefficient is the largest stored entry of a block, proteus's max a).
// What the engine supplies per face point (VMSFaceFields): which components have a Dirichlet value, a prescribed advective or
// diffusive flux, and the values (the boundary data of the declaration's regions, which the driver or Dispatch sets).
//
// The face terms (all times w dS), with n the outward normal, s = sum_I n_I A_I[c0][c0] the normal speed of the subgrid linearization
// (vms.h's A: rho v_I for the non-conservative momentum rows):
//   continuity     F_p = f_p . n  (the spec's flux of the constraint), or the prescribed mass flux
//   momentum c     F_c = (g_c - u_c) s on inflow (s < 0), g_c the Dirichlet value or 0 where u_c has none, 0 on outflow (the
//                        non-conservative form has no advective flux), + (A[c][p] . n)(p_bc - p) where p has a Dirichlet value;
//                        the prescribed flux where the component has one
//                  + the diffusive flux of each block (c, d) of the diffusion tensor: -(a_IJ d_J u_d) n_I + max(a) (C_b / h_n) (u_d - g_d)
//                    where u_d has a Dirichlet value, the prescribed flux where it has one (d = c), h_n = (n . G n)^(-1/2)
//                  + the adjoint (consistency) term sigma (u_d - g_d) a[d][c][J][I] n_J d_I w where u_d has a Dirichlet value
//                    and the row's own component c has no prescribed diffusive flux (proteus tests c's flag, not d's)
// The velocity at the face (ebqe_velocity) is the continuity flux / c_p with the prescribed mass flux's correction along n.
// Only the non-conservative inertia form has a boundary term here (the conservative form's inflow flux is another model-specific
// term, not generated: Co::facesAvailable says so).
#pragma once
#include <cmath>
#include "portable.h"
#include "dual.h"
#include "spaces.h"
#include "vms.h"

namespace adrh
{
  // Per face point, after the functor's reads (nF of them): the boundary data, as proteus hands them to RANS2P's kernel. Flags are
  // stored as doubles (0 or 1); component k is the k-th velocity of the functor (Co::vel[k]).
  template <int nS, int nF>
  struct VMSFaceFields
  {
    static constexpr int reads = 0, isDOF_p = nF, isAdvFlux_p = nF + 1, bc_p = nF + 2, bc_flux_mass = nF + 3,
                         isDOF = nF + 4, isAdvFlux = nF + 4 + nS, isDiffFlux = nF + 4 + 2 * nS, bc = nF + 4 + 3 * nS,
                         bc_flux_adv = nF + 4 + 4 * nS, bc_flux_diff = nF + 4 + 5 * nS, nFields = nF + 4 + 6 * nS;
  };

  struct VMSFaceParams
  {
    double C_b;   // the penalty constant when the spec states none (proteus's C_b, divided by h_n)
  };

  // One exterior face of an element: X (nD, 3), ue (nc, nD) the DOFs in the functor's component order, k the element's local face,
  // xi (nQf, nS) the face's points in the element's reference coordinates, qwf (nQf) the reference face weights, ff (nQf, nFields).
  // R (nc, nD) and J (nc, nD, nc, nD) are written (not added to); flux (nQf) the mass flux and vel (nQf, nS) the face velocity.
  template <class Co, class Space>
  ADRH_FN void vmsExteriorFace(const Co &C, const VMSFaceParams &P, const double *X, const double *ue, int k, int nQf, const double *xi,
                               const double *qwf, const double *ff, double *R, double *J, double *flux, double *vel)
  {
    constexpr int nS = Space::nS, nD = Space::nDOF, nc = Co::nc, N = nc * nD;
    static_assert(Co::nSpace == nS && nc == nS + 1, "a pressure and nS velocities");
    static_assert(Co::facesAvailable, "the faces are generated for the non-conservative inertia form, and for a diffusion tensor "
                                      "among the velocities only");
    using S = Dual<N>;
    using F = VMSFaceFields<nS, Co::nFields>;
    constexpr int pr = Co::pressure;
    S Rl[nc][nD];
    for (int q = 0; q < nQf; ++q)
    {
      const double *f = ff + q * F::nFields;
      PointGeometry<Space> G;
      G.compute(X, xi + q * nS);
      double n[3], vn;
      G.faceNormal(k, n, vn);
      const double dS = qwf[q] * vn;
      // the penalty's length scale (CompKernel calculateG, calculateGScale)
      double hn = 0.0;
      for (int I = 0; I < nS; ++I)
        for (int K = 0; K < nS; ++K)
        {
          double Gm = 0.0;
          for (int L = 0; L < nS; ++L) Gm += G.Jinv[L][I] * G.Jinv[L][K];
          hn += n[I] * Gm * n[K];
        }
      hn = 1.0 / std::sqrt(hn + 1.0e-16);
      const double penalty = (Co::penalty >= 0.0 ? Co::penalty : P.C_b) / hn;
      // the trace and its gradients, seeded on the element's DOFs
      S U[nc], gU[nc][nS];
      for (int j = 0; j < nc; ++j)
        for (int b = 0; b < nD; ++b)
        {
          U[j].v += ue[j * nD + b] * G.w[b];
          U[j].d[j * nD + b] = G.w[b];
          for (int I = 0; I < nS; ++I)
          {
            gU[j][I].v += ue[j * nD + b] * G.gw[b][I];
            gU[j][I].d[j * nD + b] = G.gw[b][I];
          }
        }
      FlowTerms<S, nc, nS> T;
      C.template evaluate<S>(f, G.x, U, gU, T);
      auto isDOF = [&](int kk) { return f[F::isDOF + kk] == 1.0; };
      auto isDiffFlux = [&](int kk) { return f[F::isDiffFlux + kk] == 1.0; };
      auto bcu = [&](int kk) { return isDOF(kk) ? S(f[F::bc + kk]) : U[Co::vel[kk]]; };
      const bool dofP = f[F::isDOF_p] == 1.0;
      const S bc_p = dofP ? S(f[F::bc_p]) : U[pr];
      // the convective matrix of the subgrid linearization at the iterate (vms.h's A): the normal speed and the pressure's coefficient
      const int c0 = Co::vel[0];
      S s;
      const double inv_cp = 1.0 / T.df[pr][c0][0].v;       // the porosity of the continuity flux (1 without one)
      for (int I = 0; I < nS; ++I) s = s + (T.df[c0][c0][I] - T.dm[c0] * U[c0] * T.df[pr][c0][I] * inv_cp) * n[I];
      // the advective fluxes: the mass flux of the constraint, then each momentum row
      S flux_mass;
      for (int I = 0; I < nS; ++I) flux_mass = flux_mass + T.f[pr][I] * n[I];
      double vI[nS];
      for (int I = 0; I < nS; ++I) vI[I] = T.f[pr][I].v;
      if (f[F::isAdvFlux_p] == 1.0)
      {
        for (int I = 0; I < nS; ++I) vI[I] += (f[F::bc_flux_mass] - flux_mass.v) * n[I];
        flux_mass = S(f[F::bc_flux_mass]);
      }
      const double cp = T.df[pr][c0][0].v;       // the porosity: the continuity flux's coefficient
      flux[q] = flux_mass.v;
      for (int kk = 0; kk < nS; ++kk) vel[q * nS + kk] = vI[kk] / cp;
      // the pressure Dirichlet term is n (p_bc - p), proteus's (RANS2P2D.h exteriorNumericalAdvectiveFlux): the pressure force of a porous
      // momentum row is a Hamiltonian theta grad p, whose face term proteus writes without theta (dH / theta: inv_cp)
      S flux_mom[nS];
      for (int kk = 0; kk < nS; ++kk)
      {
        const int c = Co::vel[kk];
        S fm;
        if (s.v < 0.0) fm = (S(isDOF(kk) ? f[F::bc + kk] : 0.0) - U[c]) * s;     // inflow: upwind to the Dirichlet value (0 where none)
        if (dofP)
        {
          S pc;
          for (int I = 0; I < nS; ++I) pc = pc + (T.df[c][pr][I] - T.dm[c] * U[c] * T.df[pr][pr][I] * inv_cp + T.dH[c][pr][I] * inv_cp) * n[I];
          fm = fm + pc * (bc_p - U[pr]);
        }
        if (f[F::isAdvFlux + kk] == 1.0) fm = S(f[F::bc_flux_adv + kk]);
        flux_mom[kk] = fm;
      }
      // the diffusive fluxes of each block (c, d) of the stress, over the stored entries of a[c][d]
      S flux_diff[nS][nS];
      for (int kk = 0; kk < nS; ++kk)
        for (int kd = 0; kd < nS; ++kd)
        {
          const int c = Co::vel[kk], d = Co::vel[kd];
          S fl;
          double ma = 0.0;
          for (int I = 0; I < nS; ++I)
            for (int Jx = 0; Jx < nS; ++Jx)
              if (Co::aStored(c, d, I, Jx))
              {
                fl = fl + (-T.a[c][d][I][Jx] * gU[d][Jx]) * n[I];
                ma = std::fmax(ma, T.a[c][d][I][Jx].v);
              }
          if (isDiffFlux(kd))
            flux_diff[kk][kd] = S(kk == kd ? f[F::bc_flux_diff + kk] : 0.0);
          else if (isDOF(kd))
            flux_diff[kk][kd] = fl + (U[d] - bcu(kd)) * (ma * penalty);
          else
            flux_diff[kk][kd] = S(0.0);     // proteus warns: no boundary condition for the diffusion
        }
      // residual
      for (int a = 0; a < nD; ++a)
      {
        const double w_dS = G.w[a] * dS;
        double gw_dS[nS];
        for (int I = 0; I < nS; ++I) gw_dS[I] = G.gw[a][I] * dS;
        Rl[pr][a] = Rl[pr][a] + flux_mass * w_dS;
        for (int kk = 0; kk < nS; ++kk)
        {
          const int c = Co::vel[kk];
          S r = flux_mom[kk] * w_dS;
          for (int kd = 0; kd < nS; ++kd) r = r + flux_diff[kk][kd] * w_dS;
          // the adjoint consistency term (the transposed block of the weak form, as RANS2P2D.h's ExteriorElementBoundaryDiffusionAdjoint)
          for (int kd = 0; kd < nS; ++kd)
          {
            const double on = (1.0 - f[F::isDiffFlux + kk]) * f[F::isDOF + kd] * Co::adjointSigma;
            if (on == 0.0) continue;
            const int d = Co::vel[kd];
            S t;
            for (int I = 0; I < nS; ++I)
              for (int Jx = 0; Jx < nS; ++Jx)
                if (Co::aStored(d, c, Jx, I)) t = t + (U[d] - bcu(kd)) * on * T.a[d][c][Jx][I] * n[Jx] * gw_dS[I];
            r = r + t;
          }
          Rl[c][a] = Rl[c][a] + r;
        }
      }
    }
    for (int i = 0; i < nc; ++i)
      for (int a = 0; a < nD; ++a)
      {
        R[i * nD + a] = Rl[i][a].v;
        for (int kk = 0; kk < N; ++kk) J[(i * nD + a) * N + kk] = Rl[i][a].d[kk];
      }
  }
} // namespace adrh
