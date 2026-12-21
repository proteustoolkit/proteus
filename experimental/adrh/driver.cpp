// The C++ model driver of the scalar engine models (C18 E1): VOF, NCLS, RDLS and MCorr, 2D and 3D, on the generated functors.
//
// One call answers one `calculateResidual` / `calculateJacobian` of proteus's kernel: it reads the kernel's own argument arrays
// (proteus's ArgumentsDict, or any mapping of the same names to numpy arrays), gathers each element's nodes and dofs into local
// storage, runs the functor's element kernel, evaluates the exterior faces, writes the point and face outputs and scatters into
// globalResidual / globalJacobian through proteus's own dof and CSR maps. No array is allocated per element, and nothing but the
// argument lookups goes through Python. What the numpy layers of engine_scalar.py / engine_level.py did with temporaries,
// fancy indexing and bincount scatters is here a loop over the elements.
//
// Python-facing (engine_driver.py is the user):  driver(model, jacobian, kernel, nd, d, params) -> None
//   model     'vof' | 'ncls' | 'rdls' | 'mcorr'
//   jacobian  False: residual call; True: Jacobian call
//   kernel    the generated functor's name ('vof', 'vof_theta_sglag', 'rdls_proteus', 'mcorr_theta', ...)
//   nd        2 or 3
//   d         the call's arguments (see above)
//   params    dict: 'aLast' (nE, nQ, nS) / 'aOut' (nE, nQ, nS) the scalar SUPG lag's previous and current a (vof, ncls, rdls (aLast
//             only: q_dH_last)); 'epsFact' RDLS's pin width factor; both optional.
// The call's scalar and array names are the kernel's (VOF.h, NCLS.h, RDLS.h, MCorr.h). What the driver does not do (a solid in the
// domain, useExact, RDLS's elliptic redistancing ...) is refused by the caller (engine_driver.py's `supported`), not handled here.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <type_traits>
#include "coefficients.h"
#include "boundary.h"
#include "engine.h"
#include "richards.h"
#include "lowOrder.h"
#include "vof.h"
#include "ncls.h"
#include "rdls.h"
#include "mcorr.h"
#include "rans2p.h"
#include "vms.h"
#include "vms_faces.h"
#include "generated.h"

namespace py = pybind11;

namespace
{
using adrh::P1Simplex;

inline bool isF64(const py::array &a) { return a.dtype().kind() == 'f' && a.itemsize() == 8; }
inline bool isI32(const py::array &a) { return a.dtype().kind() == 'i' && a.itemsize() == 4; }

// ---- argument access --------------------------------------------------------------------------------------------------------
// An index array of either width (proteus's mesh and CSR index types are 32 or 64 bits wide).
struct Idx
{
  const void *p = nullptr;
  bool wide = false;
  inline long operator[](std::size_t i) const { return wide ? (long)static_cast<const std::int64_t *>(p)[i] : (long)static_cast<const std::int32_t *>(p)[i]; }
};

class Args
{
 public:
  explicit Args(py::object d) : d_(std::move(d)), typed_(py::hasattr(d_, "darray")) {}

  py::object raw(const char *key) const
  {
    if (typed_)
    {
      for (const char *t : {"darray", "iarray", "larray", "dscalar", "iscalar", "lscalar"})
      {
        try
        {
          return d_.attr(t)[key];
        }
        catch (py::error_already_set &)
        {
        }
      }
      throw std::invalid_argument(std::string("the call's arguments have no '") + key + "'");
    }
    try
    {
      return d_[key];
    }
    catch (py::error_already_set &)
    {
      throw std::invalid_argument(std::string("the call's arguments have no '") + key + "'");
    }
  }
  bool has(const char *key) const
  {
    try
    {
      raw(key);
      return true;
    }
    catch (std::invalid_argument &)
    {
      return false;
    }
  }
  double *d(const char *key, std::vector<py::ssize_t> *shape = nullptr) const
  {
    py::object o = raw(key);
    py::array a = py::reinterpret_borrow<py::array>(o);
    if (!py::isinstance<py::array>(o) || !isF64(a) || !(a.flags() & py::array::c_style))
      throw std::invalid_argument(std::string("'") + key + "' must be a C-contiguous float64 array");
    if (shape) shape->assign(a.shape(), a.shape() + a.ndim());
    return static_cast<double *>(a.mutable_data());
  }
  // an (n, nQ, k) array of vectors: its pointer and k (proteus's vector arrays have nSpace components: 2 in 2D, 3 in 3D)
  double *dv(const char *key, int &stride) const
  {
    std::vector<py::ssize_t> sh;
    double *p = d(key, &sh);
    stride = (int)sh.back();
    return p;
  }
  const int *i32(const char *key) const
  {
    py::object o = raw(key);
    py::array a = py::reinterpret_borrow<py::array>(o);
    if (!py::isinstance<py::array>(o) || !isI32(a) || !(a.flags() & py::array::c_style))
      throw std::invalid_argument(std::string("'") + key + "' must be a C-contiguous int32 array");
    return static_cast<const int *>(a.data());
  }
  Idx idx(const char *key) const
  {
    py::object o = raw(key);
    py::array a = py::reinterpret_borrow<py::array>(o);
    if (!py::isinstance<py::array>(o) || !(a.flags() & py::array::c_style)) throw std::invalid_argument(std::string("'") + key + "' must be a C-contiguous index array");
    Idx r;
    r.p = a.data();
    if (isI32(a)) r.wide = false;
    else if (a.dtype().kind() == 'i' && a.itemsize() == 8) r.wide = true;
    else throw std::invalid_argument(std::string("'") + key + "' must be int32 or int64");
    return r;
  }
  double scalar(const char *key) const { return raw(key).cast<double>(); }
  long iscalar(const char *key) const { return raw(key).cast<long>(); }
  void fill(const char *key, int v) const { raw(key).attr("fill")(v); }

 private:
  py::object d_;
  bool typed_;
};

// ---- what every model's call shares -----------------------------------------------------------------------------------------
template <class S>
struct Call
{
  static constexpr int nS = S::nS, nD = S::nDOF;
  Args A;
  bool jacobian;
  int nE, nQ, nQf = 0, nExt = 0;
  Idx mesh_l2g, u_l2g, r_l2g;
  double *mesh_dof, *u_dof, *dV_ref;
  std::vector<double> qp;                       // (nQ, nS): the points in reference coordinates
  std::vector<double> psi;                      // (nQ, nD): the P1 basis at the points (u_trial_ref)
  const double *dS_ref = nullptr, *xi = nullptr;
  Idx extFaces, faceElements, faceLocal;
  double *R = nullptr, *G = nullptr;
  Idx csrRows, csrCols, csrColsEb;

  Call(py::object d, bool jac) : A(std::move(d)), jacobian(jac)
  {
    std::vector<py::ssize_t> sh;
    mesh_l2g = A.idx("mesh_l2g");
    py::object l2gObj = A.raw("mesh_l2g");
    nE = (int)py::reinterpret_borrow<py::array>(l2gObj).shape(0);
    if ((int)py::reinterpret_borrow<py::array>(l2gObj).shape(1) != nD) throw std::invalid_argument("mesh_l2g: not a P1 element of this dimension");
    u_l2g = A.has("u_l2g") ? A.idx("u_l2g") : mesh_l2g;
    r_l2g = A.has("r_l2g") ? A.idx("r_l2g") : mesh_l2g;
    mesh_dof = A.d("mesh_dof");
    u_dof = A.d("u_dof");
    dV_ref = A.d("dV_ref", &sh);
    nQ = (int)sh[0];
    qp.resize((std::size_t)nQ * nS);
    psi.resize((std::size_t)nQ * nD);
    const char *basis = A.has("u_trial_ref") ? "u_trial_ref" : "x_ref";
    if (std::string(basis) == "u_trial_ref")
    {
      const double *ut = A.d("u_trial_ref");
      for (int q = 0; q < nQ; ++q)
        for (int b = 0; b < nD; ++b) psi[q * nD + b] = ut[q * nD + b];
      for (int q = 0; q < nQ; ++q)
        for (int I = 0; I < nS; ++I) qp[q * nS + I] = ut[q * nD + 1 + I];
    }
    else
    {
      const double *xr = A.d("x_ref");
      for (int q = 0; q < nQ; ++q)
      {
        for (int I = 0; I < nS; ++I) qp[q * nS + I] = xr[q * 3 + I];
        psi[q * nD] = 1.0;
        for (int I = 0; I < nS; ++I)
        {
          psi[q * nD + 1 + I] = xr[q * 3 + I];
          psi[q * nD] -= xr[q * 3 + I];
        }
      }
    }
    if (jacobian)
    {
      G = A.d("globalJacobian");
      csrRows = A.idx("csrRowIndeces_u_u");
      csrCols = A.idx("csrColumnOffsets_u_u");
    }
    else
      R = A.d("globalResidual");
  }

  // exterior faces: the faces' own arrays are indexed by the exterior counter i, the mesh's by the global face number
  void faces()
  {
    nExt = (int)A.iscalar("nExteriorElementBoundaries_global");
    extFaces = A.idx("exteriorElementBoundariesArray");
    faceElements = A.idx("elementBoundaryElementsArray");
    faceLocal = A.idx("elementBoundaryLocalElementBoundariesArray");
    std::vector<py::ssize_t> sh;
    xi = A.d("u_trial_trace_ref", &sh);       // (nD, nQf, nD): barycentric; the reference coordinates are columns 1..nS
    nQf = (int)sh[1];
    dS_ref = A.d("dS_ref");
    xiRef.resize((std::size_t)nD * nQf * nS);
    for (int k = 0; k < nD; ++k)
      for (int q = 0; q < nQf; ++q)
        for (int I = 0; I < nS; ++I) xiRef[(k * nQf + q) * nS + I] = xi[(k * nQf + q) * nD + 1 + I];
    if (jacobian) csrColsEb = A.idx("csrColumnOffsets_eb_u_u");
  }
  std::vector<double> xiRef;                     // (nD faces, nQf, nS)

  void gatherElement(int e, double *X, double *ue) const
  {
    for (int j = 0; j < nD; ++j)
    {
      const long node = mesh_l2g[(std::size_t)e * nD + j];
      for (int c = 0; c < 3; ++c) X[j * 3 + c] = mesh_dof[node * 3 + c];
      ue[j] = u_dof[u_l2g[(std::size_t)e * nD + j]];
    }
  }
  void scatterR(int e, const double *Re) const
  {
    for (int a = 0; a < nD; ++a) R[r_l2g[(std::size_t)e * nD + a]] += Re[a];
  }
  void scatterJ(int e, const double *Je) const
  {
    for (int a = 0; a < nD; ++a)
    {
      const long row = csrRows[(std::size_t)e * nD + a];
      for (int b = 0; b < nD; ++b) G[row + csrCols[((std::size_t)e * nD + a) * nD + b]] += Je[a * nD + b];
    }
  }
  // the face block of side 0: csrColumnOffsets_eb_u_u (nFaces, 2, 2, nD, nD)[ebN, 0, 0]
  void scatterJFace(int e, long ebN, const double *Jf) const
  {
    for (int a = 0; a < nD; ++a)
    {
      const long row = csrRows[(std::size_t)e * nD + a];
      for (int b = 0; b < nD; ++b) G[row + csrColsEb[(std::size_t)ebN * 4 * nD * nD + (std::size_t)a * nD + b]] += Jf[a * nD + b];
    }
  }
  double traceValue(int q, const double *ue) const
  {
    double u = 0.0;
    for (int b = 0; b < nD; ++b) u += ue[b] * psi[q * nD + b];
    return u;
  }
  // |det J| of the (affine) element: the point volumes' factor
  double detJ(const double *X) const
  {
    adrh::PointGeometry<S> g;
    g.compute(X, qp.data());
    return g.adet;
  }
};

// q_dV = |det J| dV_ref at every point; q_dV_last's sentinel (<= -100 until the first call) is initialised to it (VOF.h, NCLS.h)
template <class S>
void writeVolumes(Call<S> &c, bool withLast)
{
  if (!c.A.has("q_dV")) return;
  double *dV = c.A.d("q_dV");
  double *last = withLast && c.A.has("q_dV_last") ? c.A.d("q_dV_last") : nullptr;
  constexpr int nD = S::nDOF;
  double X[nD * 3], ue[nD];
  for (int e = 0; e < c.nE; ++e)
  {
    c.gatherElement(e, X, ue);
    const double det = c.detJ(X);
    for (int q = 0; q < c.nQ; ++q)
    {
      const double v = det * c.dV_ref[q];
      if (last && last[e * c.nQ + q] <= -100.0) last[e * c.nQ + q] = v;
      dV[e * c.nQ + q] = v;
    }
  }
}

template <class S>
bool allOnes(const double *a, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i)
    if (a[i] != 1.0) return false;
  return true;
}

// ---- VOF and NCLS: the scalar SUPG element template, the functor's face kernel ------------------------------------------------
template <class C, class S, bool jac>
void scalarModel(bool ncls, py::object dObj, const double *aLast, double *aOut)
{
  constexpr int nS = S::nS, nD = S::nDOF, nF = C::nFields;
  // fields = the velocity (nS), then the porosity when the functor reads one
  constexpr bool porous = (nF == nS + 1);
  static_assert(nF == nS || nF == nS + 1, "a level-set transport functor reads the velocity and at most a porosity");
  Call<S> c(std::move(dObj), jac);
  c.faces();                 // the Jacobian's face blocks need the face maps too
  const double alpha = c.A.scalar("alphaBDF");
  const adrh::SUPGParameters P = C::supgParameters(alpha, false);
  if (P.lag_tau && !aLast) throw std::invalid_argument("the functor lags tau: the previous level's a is an input (aLast)");
  std::vector<py::ssize_t> sh;
  int velS, ebVS;
  const double *vel = c.A.dv("velocity", velS);
  const double *theta = porous ? c.A.d("q_porosity") : nullptr;
  const double *beta = c.A.d("q_m_betaBDF"), *nuLast = c.A.d("q_numDiff_u_last"), *he = c.A.d("elementDiameter");
  const int nQ = c.nQ;
  double *qNd = nullptr, *qCfl = nullptr, *qU = nullptr, *qM = nullptr;
  if (!jac)
  {
    qNd = c.A.d("q_numDiff_u");
    qCfl = c.A.d("cfl");
    qU = c.A.d("q_u");
    qM = c.A.d("q_m");
  }
  std::vector<double> fld((std::size_t)nQ * nF), ndS(nQ), cflS(nQ);
  double X[nD * 3], ue[nD], Re[nD], Je[nD * nD];
  // the exterior faces' arrays
  const int nExt = c.nExt, nQf = c.nQf;
  const double *ebV = c.A.dv("ebqe_velocity_ext", ebVS);
  const double *ebTheta = porous ? c.A.d("ebqe_porosity_ext") : nullptr;
  const int *isD = c.A.i32("isDOFBoundary_u");
  const double *gB = c.A.d("ebqe_bc_u_ext");
  const int *isF = nullptr;
  const double *gF = nullptr, *rd = nullptr;
  if (ncls) rd = c.A.d("ebqe_rd_u_ext");
  else
  {
    isF = c.A.i32("isFluxBoundary_u");
    gF = c.A.d("ebqe_bc_flux_u_ext");
  }
  double *ebU = jac ? nullptr : c.A.d("ebqe_u");
  double *ebFlux = (jac || ncls) ? nullptr : c.A.d("ebqe_flux");
  int ebGS = 0, qnS = 0, qdHS = 0;
  double *ebGrad = (jac || !ncls) ? nullptr : c.A.dv("ebqe_grad_u", ebGS);
  double *qN = (jac || !ncls) ? nullptr : c.A.dv("q_n", qnS);
  double *qdH = (jac || !ncls) ? nullptr : c.A.dv("q_dH", qdHS);
  double *locator = (jac || !ncls) ? nullptr : c.A.d("interface_locator");

  for (int e = 0; e < c.nE; ++e)
  {
    c.gatherElement(e, X, ue);
    for (int q = 0; q < nQ; ++q)
    {
      for (int I = 0; I < nS; ++I) fld[q * nF + I] = vel[(std::size_t)(e * nQ + q) * velS + I];
      if constexpr (porous) fld[q * nF + nS] = theta[e * nQ + q];
    }
    double *ndp = jac ? ndS.data() : qNd + (std::size_t)e * nQ;
    double *cflp = jac ? cflS.data() : qCfl + (std::size_t)e * nQ;
    adrh::scalarSUPGElement<C, S, !jac, jac>(C(), P, X, ue, nQ, c.qp.data(), c.dV_ref, fld.data(), beta + (std::size_t)e * nQ, nuLast + (std::size_t)e * nQ,
                                  he[e], Re, Je, ndp, cflp, aLast ? aLast + (std::size_t)e * nQ * nS : nullptr,
                                  aOut ? aOut + (std::size_t)e * nQ * nS : nullptr, nullptr);
    if (jac) c.scatterJ(e, Je);
    else
    {
      c.scatterR(e, Re);
      for (int q = 0; q < nQ; ++q)
      {
        const double uq = c.traceValue(q, ue);
        qU[e * nQ + q] = uq;
        qM[e * nQ + q] = porous ? uq * theta[e * nQ + q] : uq;
      }
      if (ncls)
      {
        // grad u of the P1 element, the value proteus stores at every point (q_n); the velocity (q_dH); the interface locator
        adrh::PointGeometry<S> g;
        g.compute(X, c.qp.data());
        double gu[nS] = {};
        for (int b = 0; b < nD; ++b)
          for (int I = 0; I < nS; ++I) gu[I] += ue[b] * g.gw[b][I];
        for (int q = 0; q < nQ; ++q)
          for (int I = 0; I < nS; ++I)
          {
            qN[(std::size_t)(e * nQ + q) * qnS + I] = gu[I];
            qdH[(std::size_t)(e * nQ + q) * qdHS + I] = vel[(std::size_t)(e * nQ + q) * velS + I];
          }
        if (adrh::signChangeElement<nD>(ue))
          for (int j = 0; j < nD; ++j) locator[c.mesh_l2g[(std::size_t)e * nD + j]] = 1.0;
      }
    }
  }
  // the exterior faces, after every element (the order of the numpy layers' scatters)
  std::vector<double> ffld((std::size_t)nQf * nF), fU(nQf), fG((std::size_t)nQf * nS), fFlux(nQf);
  double Rf[nD], Jf[nD * nD];
  for (int i = 0; i < nExt; ++i)
  {
    const long ebN = c.extFaces[i];
    const int e = (int)c.faceElements[(std::size_t)ebN * 2], k = (int)c.faceLocal[(std::size_t)ebN * 2];
    c.gatherElement(e, X, ue);
    for (int q = 0; q < nQf; ++q)
    {
      for (int I = 0; I < nS; ++I) ffld[q * nF + I] = ebV[(std::size_t)(i * nQf + q) * ebVS + I];
      if constexpr (porous) ffld[q * nF + nS] = ebTheta[i * nQf + q];
    }
    for (int a = 0; a < nD; ++a) Rf[a] = 0.0;
    for (int a = 0; a < nD * nD; ++a) Jf[a] = 0.0;
    const double *xik = c.xiRef.data() + (std::size_t)k * nQf * nS;
    if constexpr (C::face == adrh::FaceKind::Upwind)
    {
      adrh::scalarUpwindFace<C, S>(C(), X, ue, k, nQf, xik, c.dS_ref, ffld.data(), isD + (std::size_t)i * nQf, gB + (std::size_t)i * nQf,
                                   isF + (std::size_t)i * nQf, gF + (std::size_t)i * nQf, Rf, Jf, fFlux.data(), fU.data(), nullptr);
      if (!jac)
        for (int q = 0; q < nQf; ++q)
        {
          ebFlux[i * nQf + q] = fFlux[q];
          ebU[i * nQf + q] = fU[q];
        }
    }
    else if constexpr (C::face == adrh::FaceKind::InflowPenalty)
    {
      adrh::scalarInflowPenaltyFace<C, S>(C(), X, ue, k, nQf, xik, c.dS_ref, ffld.data(), isD + (std::size_t)i * nQf, gB + (std::size_t)i * nQf,
                                          rd + (std::size_t)i * nQf, Rf, Jf, fU.data(), fG.data());
      if (!jac)
        for (int q = 0; q < nQf; ++q)
        {
          ebU[i * nQf + q] = fU[q];
          for (int I = 0; I < nS; ++I) ebGrad[(std::size_t)(i * nQf + q) * ebGS + I] = fG[q * nS + I];
        }
    }
    if (jac) c.scatterJFace(e, ebN, Jf);
    else c.scatterR(e, Rf);
  }
  if (!jac)
  {
    writeVolumes(c, true);
    for (const char *key : {"isActiveR", "isActiveDOF", "isActiveElement"})
      if (!ncls && c.A.has(key)) c.A.fill(key, 1);
  }
}

// ---- RDLS: the SUPG template with the Hamiltonian S |grad u|, the interface pin, the trace faces ----------------------------------
template <class C, class S, bool jac>
void rdlsModel(py::object dObj, const double *aLast, int lastStride, double epsFact)
{
  constexpr int nS = S::nS, nD = S::nDOF, nF = C::nFields;
  static_assert(nF == 3, "RDLS's functor reads (phi, h_phi, h_e)");
  Call<S> c(std::move(dObj), jac);
  if (!jac) c.faces();
  const adrh::SUPGParameters P = C::supgParameters(0.0, false);
  if (P.lag_tau && !aLast) throw std::invalid_argument("the functor lags tau: q_dH_last is an input");
  const int nQ = c.nQ;
  const double *phi = c.A.d("phi_ls"), *nodeD = c.A.d("nodeDiametersArray"), *he = c.A.d("elementDiameter");
  const double *uLastBC = c.A.d("u_weak_internal_bc_dofs");
  const double wDF = c.A.scalar("weakDirichletFactor");
  double *qNd = nullptr, *qCfl = nullptr, *qU = nullptr, *qM = nullptr, *qdH = nullptr;
  int qdHS = 0;
  if (!jac)
  {
    qNd = c.A.d("q_numDiff_u");
    qCfl = c.A.d("q_cfl");
    qU = c.A.d("q_u");
    qM = c.A.d("q_m");
    qdH = c.A.dv("q_dH", qdHS);
  }
  std::vector<double> fld((std::size_t)nQ * nF), zero(nQ, 0.0), ndS(nQ), cflS(nQ), aOutS((std::size_t)nQ * nS), aLastS((std::size_t)nQ * nS, 0.0);
  double X[nD * 3], ue[nD], Re[nD], Je[nD * nD], uLastE[nD];
  const double *qdHlast = aLast;
  const int lastS = lastStride;
  for (int e = 0; e < c.nE; ++e)
  {
    c.gatherElement(e, X, ue);
    for (int q = 0; q < nQ; ++q)
    {
      double hphi = 0.0;
      for (int j = 0; j < nD; ++j) hphi += nodeD[c.mesh_l2g[(std::size_t)e * nD + j]] * c.psi[q * nD + j];      // CompKernel calculateH_element's order
      fld[q * nF] = phi[e * nQ + q];
      fld[q * nF + 1] = hphi;
      fld[q * nF + 2] = he[e];
    }
    if (qdHlast)
      for (int q = 0; q < nQ; ++q)
        for (int I = 0; I < nS; ++I) aLastS[q * nS + I] = qdHlast[(std::size_t)(e * nQ + q) * lastS + I];
    double *ndp = jac ? ndS.data() : qNd + (std::size_t)e * nQ;
    double *cflp = jac ? cflS.data() : qCfl + (std::size_t)e * nQ;
    adrh::scalarSUPGElement<C, S, !jac, jac>(C(), P, X, ue, nQ, c.qp.data(), c.dV_ref, fld.data(), zero.data(), zero.data(), he[e], Re, Je, ndp, cflp,
                                  qdHlast ? aLastS.data() : nullptr, aOutS.data(), nullptr);
    // the pin: eps is the element's value at its LAST quadrature point (RDLS.h reuses the loop variable)
    for (int j = 0; j < nD; ++j) uLastE[j] = uLastBC[c.mesh_l2g[(std::size_t)e * nD + j]];
    adrh::rdlsPinElement<nD>(ue, uLastE, epsFact * fld[(nQ - 1) * nF + 1], wDF, he[e], Re, Je);
    if (jac) c.scatterJ(e, Je);
    else
    {
      c.scatterR(e, Re);
      for (int q = 0; q < nQ; ++q)
      {
        const double uq = c.traceValue(q, ue);
        qU[e * nQ + q] = uq;
        qM[e * nQ + q] = uq;
        for (int I = 0; I < nS; ++I) qdH[(std::size_t)(e * nQ + q) * qdHS + I] = aOutS[q * nS + I];
      }
    }
  }
  if (!jac)
  {
    // the faces: no boundary term; the trace and its normalized gradient
    int enS;
    double *ebU = c.A.d("ebqe_u"), *ebN_ = c.A.dv("ebqe_n", enS);
    std::vector<double> fU(c.nQf), fG((std::size_t)c.nQf * nS);
    for (int i = 0; i < c.nExt; ++i)
    {
      const long ebN = c.extFaces[i];
      const int e = (int)c.faceElements[(std::size_t)ebN * 2], k = (int)c.faceLocal[(std::size_t)ebN * 2];
      c.gatherElement(e, X, ue);
      adrh::rdlsTraceFace<S>(X, ue, c.nQf, c.xiRef.data() + (std::size_t)k * c.nQf * nS, fU.data(), fG.data());
      for (int q = 0; q < c.nQf; ++q)
      {
        ebU[i * c.nQf + q] = fU[q];
        for (int I = 0; I < nS; ++I) ebN_[(std::size_t)(i * c.nQf + q) * enS + I] = fG[q * nS + I];
      }
    }
  }
}

// ---- MCorr: the Galerkin functor on the generic element kernel, the point outputs, the trace faces ----------------------------
template <class C, class S, bool jac>
void mcorrModel(py::object dObj)
{
  constexpr int nS = S::nS, nD = S::nDOF, nF = C::nFields;
  constexpr bool porous = (nF == 4);
  static_assert(nF == 3 || nF == 4, "MCorr's plain functors read (phi, chi, [theta,] h)");
  Call<S> c(std::move(dObj), jac);
  if (!jac) c.faces();
  const int nQ = c.nQ;
  const double *qphi = c.A.d("q_phi"), *qH = c.A.d("q_H"), *nodeD = c.A.d("nodeDiametersArray");
  const double *theta = porous ? c.A.d("q_porosity") : nullptr;
  double *qU = nullptr, *qR = nullptr, *qN = nullptr;
  int qnS = 0;
  if (!jac)
  {
    qU = c.A.d("q_u");
    qR = c.A.d("q_r");
    qN = c.A.dv("q_n", qnS);
  }
  std::vector<double> fld((std::size_t)nQ * nF);
  double X[nD * 3], ue[nD], Re[nD], Je[nD * nD];
  for (int e = 0; e < c.nE; ++e)
  {
    c.gatherElement(e, X, ue);
    for (int q = 0; q < nQ; ++q)
    {
      double hphi = 0.0;
      for (int j = 0; j < nD; ++j) hphi += nodeD[c.mesh_l2g[(std::size_t)e * nD + j]] * c.psi[q * nD + j];
      int m = 0;
      fld[q * nF + m++] = qphi[e * nQ + q];
      fld[q * nF + m++] = qH[e * nQ + q];
      if constexpr (porous) fld[q * nF + m++] = theta[e * nQ + q];
      fld[q * nF + m++] = hphi;
    }
    C coef;
    coef.fields = fld.data();
    coef.nQ = nQ;
    adrh::elementSpaceOne<C, S, !jac, jac>(coef, X, ue, nullptr, nQ, c.qp.data(), c.dV_ref, 0.0, 0.0, Re, Je, 0);
    if (jac) c.scatterJ(e, Je);
    else
    {
      c.scatterR(e, Re);
      // the point outputs: u, the functor's reaction r, and grad u / sqrt(1e-8 + |grad u|^2)
      const C Ce = coef.bindElement(0);
      adrh::PointGeometry<S> G;
      for (int q = 0; q < nQ; ++q)
      {
        G.compute(X, c.qp.data() + q * nS);
        double uq[1] = {0.0}, gu[1][nS] = {};
        for (int b = 0; b < nD; ++b)
        {
          uq[0] += ue[b] * G.w[b];
          for (int I = 0; I < nS; ++I) gu[0][I] += ue[b] * G.gw[b][I];
        }
        adrh::Terms<1, nS> T;
        T.zero();
        Ce.bindPoint(q).evaluate(0.0, G.x, uq, gu, T);
        qU[e * nQ + q] = uq[0];
        qR[e * nQ + q] = T.r[0];
        double norm = 1.0e-8;
        for (int I = 0; I < nS; ++I) norm += gu[0][I] * gu[0][I];
        norm = std::sqrt(norm);
        for (int I = 0; I < nS; ++I) qN[(std::size_t)(e * nQ + q) * qnS + I] = gu[0][I] / norm;
      }
    }
  }
  if (!jac)
  {
    int enS;
    double *ebU = c.A.d("ebqe_u"), *ebN_ = c.A.dv("ebqe_n", enS);
    std::vector<double> fU(c.nQf), fG((std::size_t)c.nQf * nS);
    for (int i = 0; i < c.nExt; ++i)
    {
      const long ebN = c.extFaces[i];
      const int e = (int)c.faceElements[(std::size_t)ebN * 2], k = (int)c.faceLocal[(std::size_t)ebN * 2];
      c.gatherElement(e, X, ue);
      adrh::rdlsTraceFace<S>(X, ue, c.nQf, c.xiRef.data() + (std::size_t)k * c.nQf * nS, fU.data(), fG.data());
      for (int q = 0; q < c.nQf; ++q)
      {
        ebU[i * c.nQf + q] = fU[q];
        for (int I = 0; I < nS; ++I) ebN_[(std::size_t)(i * c.nQf + q) * enS + I] = fG[q * nS + I];
      }
    }
    for (const char *key : {"isActiveR", "isActiveDOF", "isActiveElement"})
      if (c.A.has(key)) c.A.fill(key, 1);
  }
}

// ---- the functors by name -------------------------------------------------------------------------------------------------------
template <int nS, class F>
bool withPlainFunctor(const std::string &name, F &&f)
{
  namespace g = adrh::generated;
  if (name == "vof") { f(g::VOFCoefficients<nS>{}); return true; }
  if (name == "vof_unlagged") { f(g::VofUnlaggedCoefficients<nS>{}); return true; }
  if (name == "vof_sglag") { f(g::VofSglagCoefficients<nS>{}); return true; }
  if (name == "vof_unlagged_sglag") { f(g::VofUnlaggedSglagCoefficients<nS>{}); return true; }
  if (name == "vof_theta") { f(g::VofThetaCoefficients<nS>{}); return true; }
  if (name == "vof_theta_unlagged") { f(g::VofThetaUnlaggedCoefficients<nS>{}); return true; }
  if (name == "vof_theta_sglag") { f(g::VofThetaSglagCoefficients<nS>{}); return true; }
  if (name == "vof_theta_unlagged_sglag") { f(g::VofThetaUnlaggedSglagCoefficients<nS>{}); return true; }
  if (name == "ncls") { f(g::NCLSCoefficients<nS>{}); return true; }
  if (name == "ncls_unlagged") { f(g::NclsUnlaggedCoefficients<nS>{}); return true; }
  if (name == "ncls_sglag") { f(g::NclsSglagCoefficients<nS>{}); return true; }
  if (name == "ncls_unlagged_sglag") { f(g::NclsUnlaggedSglagCoefficients<nS>{}); return true; }
  if (name == "rdls_proteus") { f(g::RdlsProteusCoefficients<nS>{}); return true; }
  if (name == "rdls_proteus_sglag") { f(g::RdlsProteusSglagCoefficients<nS>{}); return true; }
  if (name == "mcorr") { f(g::MCORRCoefficients<nS>{}); return true; }
  if (name == "mcorr_theta") { f(g::MCorrThetaCoefficients<nS>{}); return true; }
  return false;
}

template <class T, class = void> struct HasNFields : std::false_type {};
template <class T> struct HasNFields<T, std::void_t<decltype(T::nFields)>> : std::true_type {};

template <int nS>
void driveDim(const std::string &model, bool jac, const std::string &kernel, py::object d, const double *aLast, int lastStride, double *aOut, double epsFact)
{
  using S = P1Simplex<nS>;
  const bool found = withPlainFunctor<nS>(kernel, [&](auto functor) {
    using C = decltype(functor);
    if constexpr (!adrh::Available<C>::value) throw std::invalid_argument("no generated functor '" + kernel + "' in " + std::to_string(nS) + "D");
    else
    {
      constexpr bool galerkin = std::is_base_of_v<adrh::DenseMasks, C>;
      if constexpr (galerkin)
      {
        if (model != "mcorr") throw std::invalid_argument("functor '" + kernel + "' is not a " + model + " functor");
        if constexpr (C::nFields == 3 || C::nFields == 4) (jac ? mcorrModel<C, S, true>(d) : mcorrModel<C, S, false>(d));
        else throw std::invalid_argument("MCorr functor '" + kernel + "': unsupported fields");
      }
      else
      {
        if (model == "vof" || model == "ncls")
        {
          if constexpr (C::nFields == nS || C::nFields == nS + 1) (jac ? scalarModel<C, S, true>(model == "ncls", d, aLast, aOut) : scalarModel<C, S, false>(model == "ncls", d, aLast, aOut));
          else throw std::invalid_argument("functor '" + kernel + "' is not a " + model + " functor");
        }
        else if (model == "rdls")
        {
          if constexpr (C::nFields == 3) (jac ? rdlsModel<C, S, true>(d, aLast, lastStride, epsFact) : rdlsModel<C, S, false>(d, aLast, lastStride, epsFact));
          else throw std::invalid_argument("functor '" + kernel + "' is not an rdls functor");
        }
        else throw std::invalid_argument("model '" + model + "' has no SUPG driver");
      }
    }
  });
  if (!found) throw std::invalid_argument("the driver has no functor '" + kernel + "'");
}
}  // namespace

void register_driver(py::module_ &m)
{
  m.def(
      "driver",
      [](const std::string &model, bool jacobian, const std::string &kernel, int nd, py::object d, py::dict params) {
        py::array aLastA, aOutA;
        const double *aLast = nullptr;
        double *aOut = nullptr;
        if (params.contains("aLast") && !params["aLast"].is_none())
        {
          aLastA = py::reinterpret_borrow<py::array>(params["aLast"]);
          if (!isF64(aLastA) || !(aLastA.flags() & py::array::c_style)) throw std::invalid_argument("aLast must be C-contiguous float64");
          aLast = static_cast<const double *>(aLastA.data());
        }
        if (params.contains("aOut") && !params["aOut"].is_none())
        {
          aOutA = py::reinterpret_borrow<py::array>(params["aOut"]);
          if (!isF64(aOutA) || !(aOutA.flags() & py::array::c_style)) throw std::invalid_argument("aOut must be C-contiguous float64");
          aOut = static_cast<double *>(aOutA.mutable_data());
        }
        // RDLS's lag input is q_dH_last (nE, nQ, 3), taken from the call's arguments
        std::vector<double> dummy;
        const double epsFact = params.contains("epsFact") ? params["epsFact"].cast<double>() : 0.75;
        int lastStride = nd;
        if (model == "rdls" && kernel.find("sglag") != std::string::npos)
        {
          Args A(d);
          aLast = A.dv("q_dH_last", lastStride);
        }
        if (nd == 2) driveDim<2>(model, jacobian, kernel, d, aLast, lastStride, aOut, epsFact);
        else if (nd == 3) driveDim<3>(model, jacobian, kernel, d, aLast, lastStride, aOut, epsFact);
        else throw std::invalid_argument("nd must be 2 or 3");
      },
      py::arg("model"), py::arg("jacobian"), py::arg("kernel"), py::arg("nd"), py::arg("d"), py::arg("params") = py::dict());
}
