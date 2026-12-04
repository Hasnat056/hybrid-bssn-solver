// BSSN equations (Section 6 of the explainer). This file computes the finite
// differences at each point and calls the SymPy-generated kernels in
// generated/bssn_kernels.h. It contains no MPI: the driver does that.
//
// Tier 1 tests (Apples with Apples):
//   gauge_wave        flat space in wavy coordinates, exact solution known
//   robust_stability  flat space plus small random noise
#include <cmath>
#include <cstdint>
#include <string>

#include "physics/fd.h"
#include "physics/bssn/generated/bssn_kernels.h"
#include "core/par.h"
#include "physics/physics.h"

namespace {

using namespace bssn;

// Hash-based random numbers that depend only on (seed, global point, variable),
// so the noise is the same for any number of ranks.
double noise(uint64_t seed, long long gi, long long gj, long long gk, int v) {
  uint64_t z = seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(gi) * 0xBF58476D1CE4E5B9ull +
               static_cast<uint64_t>(gj) * 0x94D049BB133111EBull + static_cast<uint64_t>(gk) * 0x2545F4914F6CDD1Dull +
               static_cast<uint64_t>(v) * 0x632BE59BD9B4E019ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z = z ^ (z >> 31);
  return 2.0 * (static_cast<double>(z >> 11) * 0x1.0p-53) - 1.0;  // uniform in [-1, 1)
}

// ADM variables at one point -> BSSN variables (Gt^i is set later from derivatives).
void adm_to_bssn(const double g[3][3], const double K[3][3], double alpha, const double beta[3], double* u) {
  double det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
               g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
  double gu[3][3];
  gu[0][0] = (g[1][1] * g[2][2] - g[1][2] * g[2][1]) / det;
  gu[0][1] = gu[1][0] = (g[0][2] * g[2][1] - g[0][1] * g[2][2]) / det;
  gu[0][2] = gu[2][0] = (g[0][1] * g[1][2] - g[0][2] * g[1][1]) / det;
  gu[1][1] = (g[0][0] * g[2][2] - g[0][2] * g[2][0]) / det;
  gu[1][2] = gu[2][1] = (g[0][2] * g[1][0] - g[0][0] * g[1][2]) / det;
  gu[2][2] = (g[0][0] * g[1][1] - g[0][1] * g[1][0]) / det;
  double chi = 1.0 / std::cbrt(det);
  double trK = 0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) trK += gu[a][b] * K[a][b];
  const int pa[6] = {0, 0, 0, 1, 1, 2}, pb[6] = {0, 1, 2, 1, 2, 2};
  u[i_chi] = chi;
  u[i_trK] = trK;
  for (int q = 0; q < 6; ++q) {
    int a = pa[q], b = pb[q];
    u[i_gt11 + q] = chi * g[a][b];
    u[i_At11 + q] = chi * (K[a][b] - g[a][b] * trK / 3.0);
  }
  u[i_Gt1] = u[i_Gt2] = u[i_Gt3] = 0;
  u[i_alpha] = alpha;
  for (int a = 0; a < 3; ++a) {
    u[i_beta1 + a] = beta[a];
    u[i_B1 + a] = 0;
  }
}

class Bssn : public Physics {
 public:
  explicit Bssn(const Params& p) {
    test_ = p.str("bssn_test", "gauge_wave");
    std::string lapse = p.str("lapse", test_ == "gauge_wave" ? "harmonic" : "1+log");
    std::string shift = p.str("shift", "none");
    if (lapse != "harmonic" && lapse != "1+log") par::abort("lapse must be harmonic or 1+log");
    if (shift != "none" && shift != "gammadriver") par::abort("shift must be none or gammadriver");
    gauge_.harmonic = (lapse == "harmonic") ? 1.0 : 0.0;
    gauge_.shift = (shift == "gammadriver") ? 1.0 : 0.0;
    gauge_.shift_advect = p.num("shift_advect", gauge_.shift);
    gauge_.eta = p.num("eta", 2.0);
    sigma_ = p.num("ko_sigma", 0.0);
    amp_ = p.num("gw_amp", 0.01);
    dlen_ = p.num("gw_d", 1.0);
    noise_amp_ = p.num("noise_amp", 1e-10);
    seed_ = static_cast<uint64_t>(p.integer("seed", 1));
    chi_floor_ = p.num("chi_floor", 1e-6);
    auto dir = p.list("gw_dir", {1, 0, 0});
    double len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    for (int a = 0; a < 3; ++a) n_[a] = dir[a] / len;
    if (test_ != "gauge_wave" && test_ != "robust_stability" && test_ != "minkowski")
      par::abort("unknown bssn_test: " + test_);
  }

  std::string name() const override { return "bssn"; }
  std::vector<std::string> var_names() const override {
    std::vector<std::string> n;
    for (int v = 0; v < NV; ++v) n.push_back(var_name(v));
    return n;
  }

  // ---- exact gauge wave travelling along the unit vector n:
  //   ds^2 = -H dt^2 + (delta_ij + (H - 1) n_i n_j) dx^i dx^j,  H = 1 - A sin(2 pi (n.x - t) / d)
  // n = (1,0,0) is the standard 1D test; a diagonal n checks every direction
  // and the mixed derivatives (the box must then be d / n_i long in each direction).
  void gauge_wave_exact(double x, double y, double z, double t, double* u) const {
    double s = n_[0] * x + n_[1] * y + n_[2] * z;
    double ph = 2 * M_PI * (s - t) / dlen_;
    double H = 1 - amp_ * std::sin(ph);
    double Kss = -M_PI * amp_ / dlen_ * std::cos(ph) / std::sqrt(H);
    double g[3][3], K[3][3];
    for (int a = 0; a < 3; ++a)
      for (int c = 0; c < 3; ++c) {
        g[a][c] = (a == c ? 1.0 : 0.0) + (H - 1) * n_[a] * n_[c];
        K[a][c] = Kss * n_[a] * n_[c];
      }
    double beta[3] = {0, 0, 0};
    adm_to_bssn(g, K, std::sqrt(H), beta, u);
    // Gt^i = -d_j gt^ij = (2/3) H^(-5/3) dH/ds n^i
    double dH = -amp_ * std::cos(ph) * 2 * M_PI / dlen_;
    for (int a = 0; a < 3; ++a) u[i_Gt1 + a] = 2.0 / 3.0 * std::pow(H, -5.0 / 3.0) * dH * n_[a];
  }

  void initial_data(const Block& b, Fields& f) override {
#pragma omp parallel for collapse(2)
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          double uu[NV];
          if (test_ == "gauge_wave") {
            gauge_wave_exact(b.x(0, i), b.x(1, j), b.x(2, k), 0.0, uu);
          } else {  // flat space
            double g[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, K[3][3] = {{0}}, beta[3] = {0, 0, 0};
            adm_to_bssn(g, K, 1.0, beta, uu);
          }
          size_t p = b.idx(i, j, k);
          for (int v = 0; v < NV; ++v) f.var(v)[p] = uu[v];
        }
  }

  // Gt^i from finite differences of the metric (ghosts are filled), then the noise.
  bool finish_initial_data(const Block& b, Fields& f) override {
    Fields tmp(3, b.npts);
#pragma omp parallel for collapse(2)
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          double uu[NV], d1[3 * NV], g[3];
          load(b, f, b.idx(i, j, k), uu, d1);
          gamma_from_metric(uu, d1, g);
          for (int a = 0; a < 3; ++a) tmp.var(a)[b.idx(i, j, k)] = g[a];
        }
    for (int a = 0; a < 3; ++a) {
      const double* src = tmp.var(a);
      double* dst = f.var(i_Gt1 + a);
#pragma omp parallel for collapse(2)
      for (int k = NG; k < NG + b.n[2]; ++k)
        for (int j = NG; j < NG + b.n[1]; ++j)
          for (int i = NG; i < NG + b.n[0]; ++i) dst[b.idx(i, j, k)] = src[b.idx(i, j, k)];
    }
    if (test_ == "robust_stability") {
#pragma omp parallel for collapse(2)
      for (int k = NG; k < NG + b.n[2]; ++k)
        for (int j = NG; j < NG + b.n[1]; ++j)
          for (int i = NG; i < NG + b.n[0]; ++i)
            for (int v = 0; v < NV; ++v)
              f.var(v)[b.idx(i, j, k)] += noise_amp_ * noise(seed_, b.gidx(0, i), b.gidx(1, j), b.gidx(2, k), v);
    }
    return true;
  }

  void rhs(const Block& b, const Fields& f, Fields& r, const Region& reg) override {
    const fd::idx_t st[3] = {1, b.s[0], static_cast<fd::idx_t>(b.s[0]) * b.s[1]};
    const double ih[3] = {1 / b.dx[0], 1 / b.dx[1], 1 / b.dx[2]};
    const double ko_fac[3] = {sigma_ / 64 * ih[0], sigma_ / 64 * ih[1], sigma_ / 64 * ih[2]};
    // Dynamic scheduling: threads on fast cores take more rows (the i5 and
    // the M2 mix fast and slow cores). Results do not depend on the schedule.
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
    for (int k = reg.lo[2]; k < reg.hi[2]; ++k)
      for (int j = reg.lo[1]; j < reg.hi[1]; ++j) {
        double uu[NV], d1[3 * NV], d2[6 * N_D2], adv[NV], rr[NV];
        for (int i = reg.lo[0]; i < reg.hi[0]; ++i) {
          const fd::idx_t p = b.idx(i, j, k);
          load(b, f, p, uu, d1);
          for (int s = 0; s < N_D2; ++s) {
            const double* fv = f.var(D2_VARS[s]);
            double* o = d2 + 6 * s;
            o[0] = fd::d2(fv, p, st[0], ih[0] * ih[0]);
            o[1] = fd::d11(fv, p, st[0], st[1], ih[0], ih[1]);
            o[2] = fd::d11(fv, p, st[0], st[2], ih[0], ih[2]);
            o[3] = fd::d2(fv, p, st[1], ih[1] * ih[1]);
            o[4] = fd::d11(fv, p, st[1], st[2], ih[1], ih[2]);
            o[5] = fd::d2(fv, p, st[2], ih[2] * ih[2]);
          }
          const double beta[3] = {uu[i_beta1], uu[i_beta2], uu[i_beta3]};
          const bool moving = beta[0] != 0.0 || beta[1] != 0.0 || beta[2] != 0.0;
          for (int v = 0; v < NV; ++v) {
            double a = 0;
            if (moving) {
              const double* fv = f.var(v);
              for (int d = 0; d < 3; ++d) a += beta[d] * fd::up(fv, p, st[d], ih[d], beta[d]);
            }
            adv[v] = a;
          }
          rhs_point(uu, d1, d2, adv, gauge_, rr);
          if (sigma_ != 0.0) {
            for (int v = 0; v < NV; ++v) {
              const double* fv = f.var(v);
              rr[v] += ko_fac[0] * fd::ko(fv, p, st[0]) + ko_fac[1] * fd::ko(fv, p, st[1]) + ko_fac[2] * fd::ko(fv, p, st[2]);
            }
          }
          for (int v = 0; v < NV; ++v) r.var(v)[p] = rr[v];
        }
      }
  }

  // Algebraic constraints after each stage: det(gt) = 1, At trace-free, chi > 0.
  void after_update(const Block& b, Fields& f) override {
    double* g[6];
    double* A[6];
    for (int q = 0; q < 6; ++q) {
      g[q] = f.var(i_gt11 + q);
      A[q] = f.var(i_At11 + q);
    }
    double* chi = f.var(i_chi);
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          size_t p = b.idx(i, j, k);
          double xx = g[0][p], xy = g[1][p], xz = g[2][p], yy = g[3][p], yz = g[4][p], zz = g[5][p];
          double det = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
          double s = 1.0 / std::cbrt(det);
          xx *= s; xy *= s; xz *= s; yy *= s; yz *= s; zz *= s;
          g[0][p] = xx; g[1][p] = xy; g[2][p] = xz; g[3][p] = yy; g[4][p] = yz; g[5][p] = zz;
          // inverse of a unit-determinant metric is its adjugate
          double uxx = yy * zz - yz * yz, uxy = xz * yz - xy * zz, uxz = xy * yz - xz * yy;
          double uyy = xx * zz - xz * xz, uyz = xy * xz - xx * yz, uzz = xx * yy - xy * xy;
          double tr = uxx * A[0][p] + uyy * A[3][p] + uzz * A[5][p] + 2 * (uxy * A[1][p] + uxz * A[2][p] + uyz * A[4][p]);
          A[0][p] -= xx * tr / 3; A[1][p] -= xy * tr / 3; A[2][p] -= xz * tr / 3;
          A[3][p] -= yy * tr / 3; A[4][p] -= yz * tr / 3; A[5][p] -= zz * tr / 3;
          if (chi[p] < chi_floor_) chi[p] = chi_floor_;
        }
  }

  std::vector<NormEntry> diagnostics(const Block& b, const Fields& f, double t) override {
    const int nk = b.n[2];
    // One partial sum per k-plane, added up in order afterwards, so the
    // result does not depend on the number of threads.
    const int NQ = 7 + 3;  // H, M1..3, G1..3, and 3 gauge wave errors
    std::vector<NormEntry> part(static_cast<size_t>(nk) * NQ);
    const fd::idx_t st[3] = {1, b.s[0], static_cast<fd::idx_t>(b.s[0]) * b.s[1]};
    const double ih[3] = {1 / b.dx[0], 1 / b.dx[1], 1 / b.dx[2]};
    const bool gw = (test_ == "gauge_wave");
#pragma omp parallel for schedule(static)
    for (int kk = 0; kk < nk; ++kk) {
      const int k = NG + kk;
      NormEntry* e = &part[static_cast<size_t>(kk) * NQ];
      double uu[NV], d1[3 * NV], d2[6 * N_D2], c[NC], ex[NV];
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          const fd::idx_t p = b.idx(i, j, k);
          load(b, f, p, uu, d1);
          for (int s = 0; s < N_D2; ++s) {
            const double* fv = f.var(D2_VARS[s]);
            double* o = d2 + 6 * s;
            o[0] = fd::d2(fv, p, st[0], ih[0] * ih[0]);
            o[1] = fd::d11(fv, p, st[0], st[1], ih[0], ih[1]);
            o[2] = fd::d11(fv, p, st[0], st[2], ih[0], ih[2]);
            o[3] = fd::d2(fv, p, st[1], ih[1] * ih[1]);
            o[4] = fd::d11(fv, p, st[1], st[2], ih[1], ih[2]);
            o[5] = fd::d2(fv, p, st[2], ih[2] * ih[2]);
          }
          constraints_point(uu, d1, d2, c);
          for (int q = 0; q < NC; ++q) accumulate(e[q], c[q]);
          if (gw) {
            gauge_wave_exact(b.x(0, i), b.x(1, j), b.x(2, k), t, ex);
            accumulate(e[7], uu[i_alpha] - ex[i_alpha]);
            accumulate(e[8], uu[i_gt11] - ex[i_gt11]);
            accumulate(e[9], uu[i_trK] - ex[i_trK]);
          }
        }
    }
    const char* names[NQ] = {"H", "M1", "M2", "M3", "G1", "G2", "G3", "err_alpha", "err_gt11", "err_trK"};
    std::vector<NormEntry> out(gw ? NQ : 7);
    for (size_t q = 0; q < out.size(); ++q) {
      out[q].name = names[q];
      for (int kk = 0; kk < nk; ++kk) {
        const NormEntry& e = part[static_cast<size_t>(kk) * NQ + q];
        out[q].sumsq += e.sumsq;
        if (e.maxabs > out[q].maxabs || e.maxabs != e.maxabs) out[q].maxabs = e.maxabs;
      }
    }
    return out;
  }

 private:
  // Values and centred first derivatives of all variables at point p.
  static void load(const Block& b, const Fields& f, fd::idx_t p, double* uu, double* d1) {
    const fd::idx_t st[3] = {1, b.s[0], static_cast<fd::idx_t>(b.s[0]) * b.s[1]};
    for (int v = 0; v < NV; ++v) {
      const double* fv = f.var(v);
      uu[v] = fv[p];
      d1[3 * v + 0] = fd::d1(fv, p, st[0], 1 / b.dx[0]);
      d1[3 * v + 1] = fd::d1(fv, p, st[1], 1 / b.dx[1]);
      d1[3 * v + 2] = fd::d1(fv, p, st[2], 1 / b.dx[2]);
    }
  }

  std::string test_;
  GaugeParams gauge_{};
  double sigma_, amp_, dlen_, noise_amp_, chi_floor_, n_[3];
  uint64_t seed_;
};

}  // namespace

std::unique_ptr<Physics> make_bssn(const Params& p) { return std::make_unique<Bssn>(p); }
