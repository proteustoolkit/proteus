// A residual-based (ASGS / VMS) stabilized element for a system of equations whose coefficients a generated functor supplies.
// C19 RANS2P round (2026-11-30): rans2p.h is the hand-written original for damBreakLevelSet's configuration; this template does
// what it does from the slots of ymf's ADR form (m, dm, f, df, a, r of every equation) and nothing named after a model.
//
// The functor (generate.py's `vms` flavor) says, as constants: nc, nSpace, nFields (the per-point reads), which unknown is the
// pressure (the equation with no time term: the incompressibility constraint) and which are the velocities (the equations with a
// time term), the inertia form (the spec's `from_weak_form`), whether the subgrid error is lagged (`stabilization.lagged`) and the
// shock-capturing factor (`shock_capturing.factor`) and whether it is lagged. It evaluates the slots at one point over a scalar
// type S (double, or Dual: the Jacobian of this template is the exact derivative of its residual by forward-mode AD, which is
// proteus's Jacobian where proteus differentiates exactly and its Picard Jacobian where the subgrid velocity is lagged: lagged
// quantities enter as constants).
//
// Weak form, row i, test function w (momentum rows c; the pressure row q):
//   conservative:     (acc_t,c) w  - f_c . grad w  + a grad u . grad w + r_c w                      acc = m_c
//   nonconservative:  dm_c (acc_t,c) w + H_c w  + a grad u . grad w + r_c w                         acc = u_c, H_c as below
//   continuity:       - f_p . grad q
// The nonconservative form is the conservative one rewritten with the continuity row (div v = 0, the interface equation moves
// the density with the flow): H_c = sum_{I,d} df_cId d_I U_d - dm_c u_c (sum_{I,d} df_pId d_I U_d), the coefficients' own gradients
// dropped. For m_c = rho u_c, f_c = p e_c + rho u_c u, this is rho u.grad u_c + dp/dx_c.
// ASGS (the linearization at the subgrid state U*: the lagged velocity v_sge, the pressure of the iterate):
//   A_I[e][d] = d(flux of e)_I / d U_d at U*      (nonconservative momentum rows: df - dm_c u*_c df_p, which is rho v*_I and the
//                                                  pressure gradient; the continuity row: df_p)
//   R_c = dm_c (acc_t,c) + sum A_I[c][d] d_I U_d + r_c,        R_p = sum A_I[p][d] d_I U_d
//   tau_v = 1 / sqrt(Ct (alpha dm)^2 + a* G a* + 1e-12 + Cd nu_a^2 G:G)     a*_I = A_I[c0][c0], c0 the first velocity,
//   tau_p = 1 / (c_p tr(G) tau_v)                                           nu_a the smallest diagonal entry of the self diffusion
//                                                                           a[c0][c0][I][I] (the viscosity), c_p = df_p[v0][0]
//   residual rows get  sum_e s_{e,i} (-tau_e R_e) (-sum_I A_I[e][i] d_I w)    s = 1 (momentum e, pressure row), MOMENTUM_SGE VELOCITY_SGE
//   (momentum e, velocity row), MOMENTUM_SGE PRESSURE_SGE (continuity e, velocity row): proteus's three switches.
// Shock capturing: + nu_sc,c grad u_c . grad w in velocity row c; nu_sc from the previous step (a per-point input) when the spec
// lags it. The next one, C_dc |R| / sqrt(G:G + 1e-12), is an output (proteus's q_numDiff). Both taus are the metric forms (the
// spec's `tau: metric`); proteus also evaluates the element-size forms and mixes them by useMetrics, which the spec states as 1.
//
// Per-point inputs (nFields = Co::nFields + 1 + 3 nS): the functor's reads, then dV_last, the BDF history beta_c (velocities),
// nu_sc,c of the previous step, and the lagged velocity v_sge: as proteus hands them to its kernel.
#pragma once
#include <cmath>
#include "portable.h"
#include "dual.h"
#include "spaces.h"

namespace adrh
{
  enum class Inertia { Conservative, Nonconservative };

  // the slots of the system at one point (every entry zero unless the functor assigns it)
  template <class S, int nc, int nS>
  struct FlowTerms
  {
    S m[nc] = {}, dm[nc] = {}, r[nc] = {};       // accumulation m_c, d m_c / d u_c (diagonal), source
    S f[nc][nS] = {}, df[nc][nc][nS] = {};       // flux, d f / d U_d
    S H[nc] = {}, dH[nc][nc][nS] = {};           // a Hamiltonian linear in the gradients (H = dH . grad U: theta grad p of a porous momentum row) and dH_c / d(d_I U_d)
    S a[nc][nc][nS][nS] = {};                    // diffusion: flux_I of equation c from potential d = a[c][d][I][J] d_J U_d
  };

  struct VMSParams
  {
    double alphaBDF, Ct_sge, Cd_sge, hFactor, MOMENTUM_SGE, PRESSURE_SGE, VELOCITY_SGE;
    int exactJacobian;   // subgrid error not lagged: 0 = the velocity of the iterate as a constant (proteus's Picard), 1 = differentiated
  };

  template <int nS, int nF>
  struct VMSFields
  {
    static constexpr int reads = 0, dV_last = nF, beta = nF + 1, numDiff_last = nF + 1 + nS, v_sge = nF + 1 + 2 * nS,
                         nFields = nF + 1 + 3 * nS;
  };

  // One element: X (nD, 3) the nodes, ue (nc, nD) the DOFs in the functor's component order, fq (nQ, nFields), h_e the element
  // diameter (for the CFL only). R (nc, nD), J (nc, nD, nc, nD); q_vel (nQ, nS), q_numDiff (nQ), q_cfl (nQ).
  template <class Co, class Space>
  ADRH_FN void vmsElement(const Co &C, const VMSParams &P, const double *X, const double *ue, int nQ, const double *qp,
                          const double *qw, const double *fq, double h_e, double *R, double *J, double *q_vel,
                          double *q_numDiff, double *q_cfl)
  {
    constexpr int nS = Space::nS, nD = Space::nDOF, nc = Co::nc, N = nc * nD;
    static_assert(Co::nSpace == nS && nc == nS + 1, "a pressure and nS velocities");
    using S = Dual<N>;
    using V = VMSFields<nS, Co::nFields>;
    constexpr int pr = Co::pressure;
    constexpr bool nonconservative = Co::inertia == Inertia::Nonconservative;
    S Rl[nc][nD];
    for (int q = 0; q < nQ; ++q)
    {
      PointGeometry<Space> G;
      G.compute(X, qp + q * nS);
      const double *f = fq + q * V::nFields;
      const double dV = G.adet * qw[q];
      double Gm[nS][nS], G_dd_G = 0.0, tr_G = 0.0;
      for (int I = 0; I < nS; ++I)
        for (int K = 0; K < nS; ++K)
        {
          Gm[I][K] = 0.0;
          for (int L = 0; L < nS; ++L) Gm[I][K] += G.Jinv[L][I] * G.Jinv[L][K];
        }
      for (int I = 0; I < nS; ++I)
      {
        for (int K = 0; K < nS; ++K) G_dd_G += Gm[I][K] * Gm[I][K];
        tr_G += Gm[I][I];
      }
      // the solution, seeded on the element's DOFs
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
      double w_dV[nD], gw_dV[nD][nS];
      for (int a = 0; a < nD; ++a)
      {
        w_dV[a] = G.w[a] * dV;
        for (int I = 0; I < nS; ++I) gw_dV[a][I] = G.gw[a][I] * dV;
      }
      FlowTerms<S, nc, nS> T;
      C.template evaluate<S>(f, G.x, U, gU, T);
      // the time term of each velocity row (BDF with proteus's per-point history)
      S mt[nc];
      for (int k = 0; k < nS; ++k)
      {
        const int c = Co::vel[k];
        S t = (nonconservative ? U[c] : T.m[c]);
        t = t * P.alphaBDF + (f[V::beta + k] * f[V::dV_last] / dV);
        mt[c] = nonconservative ? t * T.dm[c] : t;
      }
      // the continuity row's coefficient: the porosity theta of div(theta v) = 0 (1 without one); the density the rewrite below divides
      // out of the momentum row is dm_c / theta
      const double inv_cp = 1.0 / T.df[pr][Co::vel[0]][0].v;
      // the Hamiltonian of the nonconservative form (the pressure gradient and the convection)
      S H[nc];
      if constexpr (nonconservative)
      {
        S div;
        for (int I = 0; I < nS; ++I)
          for (int d = 0; d < nc; ++d) div = div + T.df[pr][d][I] * gU[d][I];
        for (int k = 0; k < nS; ++k)
        {
          const int c = Co::vel[k];
          S h;
          for (int I = 0; I < nS; ++I)
            for (int d = 0; d < nc; ++d) h = h + T.df[c][d][I] * gU[d][I];
          H[c] = h - T.dm[c] * U[c] * div * inv_cp + T.H[c];
        }
      }
      // the subgrid state and the operator linearized there
      S Us[nc];
      constexpr bool lagged = Co::subgridLagged;
      for (int k = 0; k < nS; ++k)
      {
        const int c = Co::vel[k];
        if (lagged) Us[c] = S(f[V::v_sge + k]);
        else if (P.exactJacobian) Us[c] = U[c];
        else Us[c] = S(U[c].v);
      }
      Us[pr] = U[pr];
      FlowTerms<S, nc, nS> Ts;
      C.template evaluate<S>(f, G.x, Us, gU, Ts);
      S A[nS][nc][nc];
      for (int I = 0; I < nS; ++I)
        for (int e = 0; e < nc; ++e)
          for (int d = 0; d < nc; ++d)
          {
            A[I][e][d] = Ts.df[e][d][I];
            if (nonconservative && e != pr) A[I][e][d] = A[I][e][d] - Ts.dm[e] * Us[e] * Ts.df[pr][d][I] * inv_cp;
            A[I][e][d] = A[I][e][d] + Ts.dH[e][d][I];
          }
      S Rs[nc];
      for (int k = 0; k < nS; ++k)
      {
        const int c = Co::vel[k];
        S s = mt[c];
        for (int I = 0; I < nS; ++I)
          for (int d = 0; d < nc; ++d) s = s + A[I][c][d] * gU[d][I];
        Rs[c] = s + T.r[c];
      }
      {
        S s;
        for (int I = 0; I < nS; ++I)
          for (int d = 0; d < nc; ++d) s = s + A[I][pr][d] * gU[d][I];
        Rs[pr] = s;
      }
      // tau (metric form)
      const int c0 = Co::vel[0];
      S astar[nS];
      for (int I = 0; I < nS; ++I) astar[I] = A[I][c0][c0];
      double nrm = 0.0;
      for (int I = 0; I < nS; ++I) nrm += astar[I].v * astar[I].v;
      nrm = std::sqrt(nrm);
      q_cfl[q] = nrm / (P.hFactor * h_e * T.dm[c0].v);
      const S dm_t = T.dm[c0] * P.alphaBDF;
      S vGv;
      for (int I = 0; I < nS; ++I)
        for (int K = 0; K < nS; ++K) vGv = vGv + astar[I] * astar[K] * Gm[I][K];   // a*_I G_IK a*_K
      S nu_a = Ts.a[c0][c0][0][0];
      for (int I = 1; I < nS; ++I)
        if (Ts.a[c0][c0][I][I].v < nu_a.v) nu_a = Ts.a[c0][c0][I][I];
      const S tau_v = 1.0 / fn::sqrt((dm_t * dm_t * P.Ct_sge + vGv + 1.0e-12) + nu_a * nu_a * (P.Cd_sge * G_dd_G));
      const S tau_p = 1.0 / (Ts.df[pr][c0][0] * (tr_G) * tau_v);
      S sge[nc];
      for (int k = 0; k < nS; ++k) sge[Co::vel[k]] = tau_v * Rs[Co::vel[k]] * (-1.0);
      sge[pr] = tau_p * Rs[pr] * (-1.0);
      // the next shock-capturing viscosity (an output) and the one this residual uses
      double nR = 0.0;
      for (int k = 0; k < nS; ++k) nR += Rs[Co::vel[k]].v * Rs[Co::vel[k]].v;
      nR = std::sqrt(nR);
      q_numDiff[q] = Co::scFactor * nR / std::sqrt(G_dd_G + 1.0e-12);
      for (int c = 0; c < nS; ++c) q_vel[q * nS + c] = U[Co::vel[c]].v;
      // residual
      for (int a = 0; a < nD; ++a)
        for (int i = 0; i < nc; ++i)
        {
          S s;
          const bool isP = i == pr;
          // the Galerkin part
          for (int I = 0; I < nS; ++I)
          {
            if (isP || !nonconservative) s = s - T.f[i][I] * gw_dV[a][I];
            for (int d = 0; d < nc; ++d)
              for (int Jx = 0; Jx < nS; ++Jx) s = s + T.a[i][d][I][Jx] * gU[d][Jx] * gw_dV[a][I];
          }
          if (!isP)
          {
            s = s + mt[i] * w_dV[a] + T.r[i] * w_dV[a];
            if constexpr (nonconservative) s = s + H[i] * w_dV[a];
            else s = s + T.H[i] * w_dV[a];
          }
          // the subgrid error: sum_e s_ei (-tau_e R_e)(-sum_I A_I[e][i] d_I w)
          for (int e = 0; e < nc; ++e)
          {
            const double scale = (i == pr) ? 1.0 : (e == pr ? P.MOMENTUM_SGE * P.PRESSURE_SGE : P.MOMENTUM_SGE * P.VELOCITY_SGE);
            S L;
            for (int I = 0; I < nS; ++I) L = L - A[I][e][i] * gw_dV[a][I];
            s = s + sge[e] * L * scale;
          }
          // shock capturing
          if (!isP)
          {
            int k = 0;
            for (int kk = 0; kk < nS; ++kk)
              if (Co::vel[kk] == i) k = kk;
            double nu_sc = Co::scLagged ? f[V::numDiff_last + k] : q_numDiff[q];
            for (int I = 0; I < nS; ++I) s = s + gU[i][I] * (nu_sc * gw_dV[a][I]);
          }
          Rl[i][a] = Rl[i][a] + s;
        }
    }
    for (int i = 0; i < nc; ++i)
      for (int a = 0; a < nD; ++a)
      {
        R[i * nD + a] = Rl[i][a].v;
        for (int k = 0; k < N; ++k) J[(i * nD + a) * N + k] = Rl[i][a].d[k];
      }
  }
} // namespace adrh
