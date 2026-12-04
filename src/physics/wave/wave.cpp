// The scalar wave equation, used to test the parallel driver before BSSN.
//   d(phi)/dt = pi,   d(pi)/dt = phi_xx + phi_yy + phi_zz
// Exact solution on a periodic box: a standing wave
//   phi = sin(kx x) sin(ky y) sin(kz z) cos(w t),  w = |k|.
#include <cmath>

#include "physics/fd.h"
#include "physics/physics.h"

namespace {

class Wave : public Physics {
 public:
  explicit Wave(const Params& p) {
    auto m = p.list("wave_modes", {1, 1, 1});
    auto lo = p.list("lower", {0, 0, 0});
    auto hi = p.list("upper", {1, 1, 1});
    w_ = 0;
    for (int d = 0; d < 3; ++d) {
      k_[d] = 2 * M_PI * m[d] / (hi[d] - lo[d]);
      w_ += k_[d] * k_[d];
    }
    w_ = std::sqrt(w_);
  }
  std::string name() const override { return "wave"; }
  std::vector<std::string> var_names() const override { return {"phi", "pi"}; }

  void exact(double x, double y, double z, double t, double& phi, double& pi) const {
    double s = std::sin(k_[0] * x) * std::sin(k_[1] * y) * std::sin(k_[2] * z);
    phi = s * std::cos(w_ * t);
    pi = -w_ * s * std::sin(w_ * t);
  }

  void initial_data(const Block& b, Fields& u) override {
    double* phi = u.var(0);
    double* pi = u.var(1);
#pragma omp parallel for collapse(2)
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          size_t p = b.idx(i, j, k);
          exact(b.x(0, i), b.x(1, j), b.x(2, k), 0.0, phi[p], pi[p]);
        }
  }

  void rhs(const Block& b, const Fields& u, Fields& r, const Region& reg) override {
    const double* phi = u.var(0);
    const double* pi = u.var(1);
    double* rphi = r.var(0);
    double* rpi = r.var(1);
    const fd::idx_t sx = 1, sy = b.s[0], sz = static_cast<fd::idx_t>(b.s[0]) * b.s[1];
    const double ih2[3] = {1 / (b.dx[0] * b.dx[0]), 1 / (b.dx[1] * b.dx[1]), 1 / (b.dx[2] * b.dx[2])};
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = reg.lo[2]; k < reg.hi[2]; ++k)
      for (int j = reg.lo[1]; j < reg.hi[1]; ++j)
        for (int i = reg.lo[0]; i < reg.hi[0]; ++i) {
          fd::idx_t p = b.idx(i, j, k);
          rphi[p] = pi[p];
          rpi[p] = fd::d2(phi, p, sx, ih2[0]) + fd::d2(phi, p, sy, ih2[1]) + fd::d2(phi, p, sz, ih2[2]);
        }
  }

  std::vector<NormEntry> norms(const Block& b, const Fields& u, double t, const std::vector<Point>&) override {
    NormEntry ephi{"err_phi"}, epi{"err_pi"}, val{"phi"};
    const double* phi = u.var(0);
    const double* pi = u.var(1);
    // Serial loop: the order of the sums then does not depend on the thread count.
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          size_t p = b.idx(i, j, k);
          double ex_phi, ex_pi;
          exact(b.x(0, i), b.x(1, j), b.x(2, k), t, ex_phi, ex_pi);
          accumulate(ephi, phi[p] - ex_phi);
          accumulate(epi, pi[p] - ex_pi);
          accumulate(val, phi[p]);
        }
    return {ephi, epi, val};
  }

 private:
  double k_[3], w_;
};

}  // namespace

std::unique_ptr<Physics> make_wave(const Params& p) { return std::make_unique<Wave>(p); }
