// BSSN equations as a Physics for the driver (Section 6 of the explainer).
// This file only wires things together:
//   point_derivs   values and derivatives at one point
//   generated/     the SymPy kernels (right hand side, constraints, Gt)
//   algebraic      fixes after each RK4 stage
//   initial_data/  the test problems
// It contains no MPI: the driver does that.
//
// Tests (parameter bssn_test):
//   gauge_wave        flat space in wavy coordinates, exact solution known (tier 1)
//   robust_stability  flat space plus small random noise (tier 1)
//   minkowski         plain flat space
//   pulse             flat space with a bump in the lapse (tests the outer boundary)
//   puncture          one or more black holes, Brill-Lindquist data, or
//                     Bowen-York data with momentum and spin (tier 2/3)
#include <cmath>
#include <cstdint>
#include <string>

#include "core/par.h"
#include "mesh/interp.h"
#include "physics/bssn/algebraic.h"
#include "physics/bssn/generated/bssn_kernels.h"
#include "physics/bssn/horizon.h"
#include "physics/bssn/initial_data/flat_noise.h"
#include "physics/bssn/initial_data/gauge_wave.h"
#include "physics/bssn/initial_data/pulse.h"
#include "physics/bssn/initial_data/puncture.h"
#include "physics/bssn/point_derivs.h"
#include "physics/bssn/psi4.h"
#include "physics/bssn/sommerfeld.h"
#include "physics/physics.h"

namespace {

using namespace bssn;

// Loops over the owned points of a block: body(i, j, k), threads over (k, j).
// Used where the work per point is small and the same for every point.
template <class F>
void for_owned(const Block& b, F body) {
#pragma omp parallel for collapse(2) schedule(static)
  for (int k = NG; k < NG + b.n[2]; ++k)
    for (int j = NG; j < NG + b.n[1]; ++j)
      for (int i = NG; i < NG + b.n[0]; ++i) body(i, j, k);
}

class Bssn : public Physics {
 public:
  explicit Bssn(const Params& p) {
    test_ = p.str("bssn_test", "gauge_wave");
    if (test_ != "gauge_wave" && test_ != "robust_stability" && test_ != "minkowski" && test_ != "pulse" &&
        test_ != "puncture")
      par::abort("unknown bssn_test: " + test_);
    std::string lapse = p.str("lapse", test_ == "gauge_wave" ? "harmonic" : "1+log");
    std::string shift = p.str("shift", "none");
    if (lapse != "harmonic" && lapse != "1+log") par::abort("lapse must be harmonic or 1+log");
    if (shift != "none" && shift != "gammadriver") par::abort("shift must be none or gammadriver");
    gauge_.harmonic = (lapse == "harmonic") ? 1.0 : 0.0;
    gauge_.shift = (shift == "gammadriver") ? 1.0 : 0.0;
    gauge_.shift_advect = p.num("shift_advect", gauge_.shift);
    gauge_.eta = p.num("eta", 2.0);
    sigma_ = p.num("ko_sigma", 0.0);
    chi_floor_ = p.num("chi_floor", 1e-6);
    // Defence in depth for the Simulation validation: BSSN can also be
    // built on its own (unit tests, other drivers), so reject the same
    // bad values here rather than trusting the caller.
    if (!std::isfinite(gauge_.eta) || gauge_.eta < 0)
      par::abort("eta must be >= 0, got " + std::to_string(gauge_.eta));
    if (!std::isfinite(sigma_) || sigma_ < 0)
      par::abort("ko_sigma must be >= 0, got " + std::to_string(sigma_));
    if (!std::isfinite(chi_floor_) || !(chi_floor_ > 0))
      par::abort("chi_floor must be > 0, got " + std::to_string(chi_floor_));
    gw_ = read_gauge_wave(p);
    noise_amp_ = p.num("noise_amp", 1e-10);
    seed_ = static_cast<uint64_t>(p.integer("seed", 1));
    pulse_ = read_pulse(p);
    if (test_ == "puncture") bh_ = read_punctures(p);
    // Bowen-York data (nonzero bh_momentum or bh_spin): the conformal
    // factor must be solved for, not assumed (see puncture.h). The
    // u-solve has no halo exchange, so it is serial-only in this
    // version; abort here, before any work, rather than mid-run.
    by_active_ = (test_ == "puncture") && bowen_york_active(bh_);
    if (by_active_ && par::size() != 1)
      par::abort("bowen-york initial data is serial-only in this version: the u-solve has no halo exchange, "
                 "so it cannot run with " +
                 std::to_string(par::size()) + " ranks; run with 1 rank");
    by_cfg_.tol = p.num("by_tol", 1e-10);
    by_cfg_.max_iter = p.integer("by_max_iter", 20000);
    by_cfg_.omega = p.num("by_omega", 0.0);
    r_mask_ = p.num("r_mask", 2.0);
    if (!std::isfinite(r_mask_) || r_mask_ < 0)
      par::abort("r_mask must be >= 0, got " + std::to_string(r_mask_));
    // Psi4 extraction (iteration 3): off by default, so existing runs
    // are bit-identical; enabled in params/head_on.par.
    psi4_ = Psi4Extractor(read_psi4(p));
    // Apparent-horizon finder (iteration 3): off by default, so
    // existing runs are bit-identical; enabled in
    // params/single_puncture.par and params/head_on.par.
    horizon_ = read_horizon(p);
  }

  std::string name() const override { return "bssn"; }
  std::vector<std::string> var_names() const override {
    std::vector<std::string> n;
    for (int v = 0; v < NV; ++v) n.push_back(var_name(v));
    return n;
  }

  // ---- setup

  void initial_data(const Block& b, Fields& f) override {
    if (test_ == "puncture") {
      // FR6.3, now enforced (C3): no grid point may sit on (or almost on)
      // a puncture, where psi is infinite and chi = alpha = 0. With an odd
      // number of points the puncture lands exactly on a grid point and
      // the run goes NaN within a few steps, while the step-0 norms look
      // fine because that point is inside the masked sphere. Each rank
      // checks its own owned points; the offending rank aborts for all.
      const double dxmin = std::fmin(b.dx[0], std::fmin(b.dx[1], b.dx[2]));
      const double thresh = 0.5 * dxmin;
      for (int k = NG; k < NG + b.n[2]; ++k)
        for (int j = NG; j < NG + b.n[1]; ++j)
          for (int i = NG; i < NG + b.n[0]; ++i) {
            const double x = b.x(0, i), y = b.x(1, j), z = b.x(2, k);
            for (size_t a = 0; a < bh_.pos.size(); ++a) {
              const double dx = x - bh_.pos[a][0], dy = y - bh_.pos[a][1], dz = z - bh_.pos[a][2];
              const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
              if (r < thresh)
                par::abort("grid point (" + std::to_string(x) + ", " + std::to_string(y) + ", " +
                           std::to_string(z) + ") is " + std::to_string(r) + " from puncture " +
                           std::to_string(a) + " at (" + std::to_string(bh_.pos[a][0]) + ", " +
                           std::to_string(bh_.pos[a][1]) + ", " + std::to_string(bh_.pos[a][2]) +
                           "), closer than 0.5*dx = " + std::to_string(thresh) +
                           "; use an even number of points (or move the puncture off the grid)");
            }
          }
    }
    for_owned(b, [&](int i, int j, int k) {
      double u[NV];
      const double x = b.x(0, i), y = b.x(1, j), z = b.x(2, k);
      if (test_ == "gauge_wave") gauge_wave_point(gw_, x, y, z, 0.0, u);
      else if (test_ == "puncture") puncture_point(bh_, x, y, z, u);
      else if (test_ == "pulse") pulse_point(pulse_, x, y, z, u);
      else flat_point(u);
      const size_t p = b.idx(i, j, k);
      for (int v = 0; v < NV; ++v) f.var(v)[p] = u[v];
    });
  }

  // Gt^i from finite differences of the metric (ghosts are filled), so it
  // matches what the evolution sees; then the noise for robust stability.
  bool finish_initial_data(const Block& b, Fields& f) override {
    if (by_active_) {
      // Correct the Brill-Lindquist starting values with the solved
      // conformal factor before Gt is computed from the metric: chi,
      // alpha and At all change with psi = psi_BL + u, while gt stays
      // delta and trK stays 0. The driver refills the ghosts after this
      // (it returns true), so the corrected values are what the first
      // RHS sees.
      std::vector<double> u;
      double max_res = 0;
      solve_bowen_york_u(b, bh_, by_cfg_, u, max_res);
      for_owned(b, [&](int i, int j, int k) {
        const size_t p = b.idx(i, j, k);
        const double x = b.x(0, i), y = b.x(1, j), z = b.x(2, k);
        const double psi = psi_bl(bh_, x, y, z) + u[p];
        double A[6];
        bowen_york_atilde(bh_, x, y, z, A);
        double uu[NV];
        puncture_point_by(bh_, psi, A, uu);
        // Only chi, At and alpha change (gt, trK, beta, B were already
        // right); copy those, so no other variable is touched.
        f.var(i_chi)[p] = uu[i_chi];
        for (int q = 0; q < 6; ++q) f.var(i_At11 + q)[p] = uu[i_At11 + q];
        f.var(i_alpha)[p] = uu[i_alpha];
      });
    }
    const Stencil s(b, sigma_);
    Fields gt(3, b.npts);
    for_owned(b, [&](int i, int j, int k) {
      const size_t p = b.idx(i, j, k);
      double u[NV], d1[3 * NV], g[3];
      values_and_d1(f, p, s, u, d1);
      gamma_from_metric(u, d1, g);
      for (int a = 0; a < 3; ++a) gt.var(a)[p] = g[a];
    });
    for (int a = 0; a < 3; ++a)
      for_owned(b, [&](int i, int j, int k) {
        const size_t p = b.idx(i, j, k);
        f.var(i_Gt1 + a)[p] = gt.var(a)[p];
      });
    if (test_ == "robust_stability")
      for_owned(b, [&](int i, int j, int k) {
        const size_t p = b.idx(i, j, k);
        for (int v = 0; v < NV; ++v)
          f.var(v)[p] += noise_amp_ * noise(seed_, b.gidx(0, i), b.gidx(1, j), b.gidx(2, k), v);
      });
    return true;
  }

  // ---- time evolution

  void rhs(const Block& b, const Fields& f, Fields& r, const Region& reg) override {
    const Stencil s(b, sigma_);
    // Dynamic scheduling: threads on fast cores take more rows (the i5 and
    // the M2 mix fast and slow cores). Results do not depend on the schedule.
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
    for (int k = reg.lo[2]; k < reg.hi[2]; ++k)
      for (int j = reg.lo[1]; j < reg.hi[1]; ++j) {
        double u[NV], d1[3 * NV], d2[6 * N_D2], adv[NV], ko[NV], rr[NV];
        for (int i = reg.lo[0]; i < reg.hi[0]; ++i) {
          const fd::idx_t p = b.idx(i, j, k);
          // P3 item 11: one fused pass over the field per point instead of
          // four separate passes (values_and_d1, second_derivs, advection,
          // dissipation), each re-reading the same neighbours. rhs_derivs
          // uses exactly the same derivative arithmetic, so the results
          // are bit-identical; see point_derivs.h.
          rhs_derivs(f, p, s, sigma_ != 0.0, u, d1, d2, adv, ko);
          rhs_point(u, d1, d2, adv, gauge_, rr);
          if (sigma_ != 0.0)
            for (int v = 0; v < NV; ++v) rr[v] += ko[v];
          for (int v = 0; v < NV; ++v) r.var(v)[p] = rr[v];
        }
      }
  }

  void outer_rhs(const Block& b, const Fields& f, Fields& r) override { sommerfeld_rhs(b, f, r); }

  void after_update(const Block& b, Fields& f) override { enforce_algebraic(b, f, chi_floor_); }

  // ---- diagnostics

  // Constraint norms (H, M^i, Gt^i - Gt^i from the metric), plus for the
  // gauge wave the errors against the exact solution, and for the pulse
  // the change of the lapse, alpha - 1. Left out of the constraints:
  // points closer than r_mask to a tracked point (puncture), and the NG
  // outermost layers next to an outer face, whose derivatives use the
  // extrapolated ghosts and which are evolved by Sommerfeld, not by BSSN
  // (design.md, section 6.7).
  std::vector<NormEntry> norms(const Block& b, const Fields& f, double t, const std::vector<Point>& tracked) override {
    const Stencil s(b, sigma_);
    const bool gw = (test_ == "gauge_wave"), pulse = (test_ == "pulse");
    const int NQ = NC + 3;  // H, M1..3, G1..3, and up to 3 test-specific values
    const int nk = b.n[2];
    // One partial sum per k-plane, added up in order afterwards, so the
    // result does not depend on the number of threads.
    std::vector<NormEntry> part(static_cast<size_t>(nk) * NQ);
#pragma omp parallel for schedule(static)
    for (int kk = 0; kk < nk; ++kk) {
      const int k = NG + kk;
      NormEntry* e = &part[static_cast<size_t>(kk) * NQ];
      double u[NV], d1[3 * NV], d2[6 * N_D2], c[NC], ex[NV];
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          const fd::idx_t p = b.idx(i, j, k);
          if (!near_any(b.x(0, i), b.x(1, j), b.x(2, k), tracked) && !near_outer_face(b, i, j, k)) {
            values_and_d1(f, p, s, u, d1);
            second_derivs(f, p, s, d2);
            constraints_point(u, d1, d2, c);
            for (int q = 0; q < NC; ++q) accumulate(e[q], c[q]);
          }
          if (gw) {
            gauge_wave_point(gw_, b.x(0, i), b.x(1, j), b.x(2, k), t, ex);
            accumulate(e[NC + 0], f.var(i_alpha)[p] - ex[i_alpha]);
            accumulate(e[NC + 1], f.var(i_gt11)[p] - ex[i_gt11]);
            accumulate(e[NC + 2], f.var(i_trK)[p] - ex[i_trK]);
          } else if (pulse) {
            accumulate(e[NC], f.var(i_alpha)[p] - 1.0);
          }
        }
    }
    std::vector<std::string> names = {"H", "M1", "M2", "M3", "G1", "G2", "G3"};
    if (gw) names.insert(names.end(), {"err_alpha", "err_gt11", "err_trK"});
    if (pulse) names.push_back("dalpha");
    std::vector<NormEntry> out(names.size());
    for (size_t q = 0; q < out.size(); ++q) {
      out[q].name = names[q];
      for (int kk = 0; kk < nk; ++kk) combine(out[q], part[static_cast<size_t>(kk) * NQ + q]);
    }
    return out;
  }

  // ---- Apparent-horizon finder

  HorizonParams horizon_params() const override {
    HorizonParams hp;
    hp.enabled = horizon_.enabled;
    hp.rmax = horizon_.rmax;
    hp.chi_max = horizon_.chi_max;
    hp.chi_width = horizon_.chi_width;
    hp.method = horizon_.method;
    return hp;
  }
  std::vector<double> horizon_values(const Block& b, const Fields& f,
                                     const std::vector<Point>& tracked) const override {
    return horizon_.enabled ? horizon_partial_bins(b, f, horizon_, tracked) : std::vector<double>{};
  }

  // ---- Psi4 extraction

  std::vector<std::string> psi4_names() const override {
    return psi4_.enabled() ? psi4_.column_names() : std::vector<std::string>{};
  }
  std::vector<double> psi4_values(const Block& b, const Fields& f, double) const override {
    return psi4_.enabled() ? psi4_.extract(b, f) : std::vector<double>{};
  }

  // ---- tracked points (punctures)

  std::vector<Point> tracked_start() const override {
    std::vector<Point> pts;
    for (const auto& c : bh_.pos) pts.push_back(c);
    return pts;
  }
  // The puncture moves with -beta (design.md, section 6.6).
  std::vector<std::string> probe_names() const override { return {"vx", "vy", "vz", "alpha", "chi"}; }
  void probe(const Block& b, const Fields& f, const Point& x, double* out) const override {
    for (int a = 0; a < 3; ++a) out[a] = -interpolate(b, f.var(i_beta1 + a), x.data());
    out[3] = interpolate(b, f.var(i_alpha), x.data());
    out[4] = interpolate(b, f.var(i_chi), x.data());
  }

 private:
  // Stored point (i, j, k) is within NG layers of an outer face of the grid.
  static bool near_outer_face(const Block& b, int i, int j, int k) {
    const int ijk[3] = {i, j, k};
    for (int d = 0; d < 3; ++d)
      if ((b.outer[d][0] && ijk[d] < 2 * NG) || (b.outer[d][1] && ijk[d] >= b.n[d])) return true;
    return false;
  }

  bool near_any(double x, double y, double z, const std::vector<Point>& pts) const {
    for (const auto& c : pts) {
      const double dx = x - c[0], dy = y - c[1], dz = z - c[2];
      if (dx * dx + dy * dy + dz * dz < r_mask_ * r_mask_) return true;
    }
    return false;
  }

  std::string test_;
  GaugeParams gauge_{};
  Psi4Extractor psi4_{Psi4Config{}};
  HorizonConfig horizon_;
  double sigma_ = 0, chi_floor_ = 1e-6;
  GaugeWave gw_;
  double noise_amp_ = 0;
  uint64_t seed_ = 1;
  Pulse pulse_;
  Punctures bh_;
  bool by_active_ = false;  // any puncture has momentum or spin
  BowenYorkSolve by_cfg_{};
  double r_mask_ = 2.0;
};

}  // namespace

std::unique_ptr<Physics> make_bssn(const Params& p) { return std::make_unique<Bssn>(p); }
