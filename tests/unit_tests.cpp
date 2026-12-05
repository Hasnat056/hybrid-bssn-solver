// Unit tests (AC6, test_plan.md section 5). Plain checks, no framework:
// every failed check prints a line, and the program exits with 1 if any
// check failed. Built without MPI and OpenMP.
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "mesh/boundary.h"
#include "mesh/decomp.h"
#include "mesh/interp.h"
#include "physics/bssn/adm.h"
#include "physics/bssn/generated/bssn_kernels.h"
#include "physics/bssn/horizon.h"
#include "physics/bssn/initial_data/puncture.h"
#include "physics/bssn/point_derivs.h"
#include "physics/bssn/psi4.h"
#include "physics/fd.h"

static int failures = 0;

// Counts a failure; each different message is printed once.
static void check(bool ok, const char* test, const char* what) {
  static std::set<std::string> printed;
  if (ok) return;
  ++failures;
  if (printed.insert(std::string(test) + what).second) std::printf("FAIL %s: %s\n", test, what);
}

static bool close(double a, double b, double tol) { return std::fabs(a - b) <= tol * (1.0 + std::fabs(b)); }

// A single serial block of n^3 points on [lo, hi]^3, not periodic.
static Block serial_block(int n, double lo, double hi) {
  const int gn[3] = {n, n, n}, forced[3] = {0, 0, 0};
  const bool periodic[3] = {false, false, false};
  const double l[3] = {lo, lo, lo}, h[3] = {hi, hi, hi};
  return make_block(make_decomp(gn, periodic, forced), gn, l, h);
}

// One block of a layout made by hand (no MPI needed).
static Block block_of(const int gn[3], const int dims[3], const int coords[3], double lo, double hi) {
  Decomp dc;
  for (int d = 0; d < 3; ++d) {
    dc.dims[d] = dims[d];
    dc.coords[d] = coords[d];
    dc.periodic[d] = false;
    dc.nbr[d][0] = coords[d] > 0 ? 0 : -1;
    dc.nbr[d][1] = coords[d] < dims[d] - 1 ? 0 : -1;
  }
  const double l[3] = {lo, lo, lo}, h[3] = {hi, hi, hi};
  return make_block(dc, gn, l, h);
}

// Fills every stored point (ghosts too) of f with func(x, y, z).
template <class F>
static void fill_all(const Block& b, double* f, F func) {
  for (int k = 0; k < b.s[2]; ++k)
    for (int j = 0; j < b.s[1]; ++j)
      for (int i = 0; i < b.s[0]; ++i) f[b.idx(i, j, k)] = func(b.x(0, i), b.x(1, j), b.x(2, k));
}

// ---- finite differences -------------------------------------------------

static void test_fd_exact() {
  const char* T = "fd_exact";
  Block b = serial_block(12, -0.6, 0.5);
  Fields u(2, b.npts);
  // degree <= 4 in every direction
  auto f = [](double x, double y, double z) { return x * x * x * x + x * x * y * y + y * z * z * z + 2 * x * y * z + z * z * z * z; };
  auto fx = [](double x, double y, double z) { return 4 * x * x * x + 2 * x * y * y + 2 * y * z; };
  auto fy = [](double x, double y, double z) { return 2 * x * x * y + z * z * z + 2 * x * z; };
  auto fz = [](double x, double y, double z) { return 3 * y * z * z + 2 * x * y + 4 * z * z * z; };
  auto fxx = [](double x, double y, double) { return 12 * x * x + 2 * y * y; };
  auto fxy = [](double x, double y, double z) { return 4 * x * y + 2 * z; };
  auto fyz = [](double x, double, double z) { return 3 * z * z + 2 * x; };
  auto fzz = [](double, double y, double z) { return 6 * y * z + 12 * z * z; };
  auto g = [](double x, double y, double) { return x * x * x * x * x + 3 * y * y * y * y * y; };  // degree 5
  fill_all(b, u.var(0), f);
  fill_all(b, u.var(1), g);
  const fd::idx_t st[3] = {1, b.s[0], static_cast<fd::idx_t>(b.s[0]) * b.s[1]};
  const double ih = 1 / b.dx[0];
  for (int k = NG; k < NG + b.n[2]; ++k)
    for (int j = NG; j < NG + b.n[1]; ++j)
      for (int i = NG; i < NG + b.n[0]; ++i) {
        const double x = b.x(0, i), y = b.x(1, j), z = b.x(2, k);
        const fd::idx_t p = b.idx(i, j, k);
        const double* F = u.var(0);
        // centred stencils reach 2 points and the upwind ones 3: all inside the stored block
        check(close(fd::d1(F, p, st[0], ih), fx(x, y, z), 1e-9), T, "d1 x");
        check(close(fd::d1(F, p, st[1], ih), fy(x, y, z), 1e-9), T, "d1 y");
        check(close(fd::d1(F, p, st[2], ih), fz(x, y, z), 1e-9), T, "d1 z");
        check(close(fd::d2(F, p, st[0], ih * ih), fxx(x, y, z), 1e-9), T, "d2 xx");
        check(close(fd::d2(F, p, st[2], ih * ih), fzz(x, y, z), 1e-9), T, "d2 zz");
        check(close(fd::d11(F, p, st[0], st[1], ih, ih), fxy(x, y, z), 1e-9), T, "d11 xy");
        check(close(fd::d11(F, p, st[1], st[2], ih, ih), fyz(x, y, z), 1e-9), T, "d11 yz");
        check(close(fd::up(F, p, st[0], ih, +1.0), fx(x, y, z), 1e-9), T, "upwind x, beta > 0");
        check(close(fd::up(F, p, st[2], ih, -1.0), fz(x, y, z), 1e-9), T, "upwind z, beta < 0");
        check(std::fabs(fd::ko(u.var(1), p, st[0])) < 1e-12, T, "Kreiss-Oliger not zero on degree 5 (x)");
        check(std::fabs(fd::ko(u.var(1), p, st[1])) < 1e-12, T, "Kreiss-Oliger not zero on degree 5 (y)");
      }
}

static void test_fd_order() {
  const char* T = "fd_order";
  double err[2];
  for (int r = 0; r < 2; ++r) {
    const double h = 0.1 / (1 << r), x0 = 0.3;
    std::vector<double> f(11);
    for (int q = 0; q < 11; ++q) f[q] = std::sin(x0 + (q - 5) * h);
    err[r] = std::fabs(fd::d1(f.data(), 5, 1, 1 / h) - std::cos(x0));
  }
  const double ratio = err[0] / err[1];
  check(ratio > 14 && ratio < 18, T, "error ratio of d1 per halving not between 14 and 18");
}

// ---- grid ----------------------------------------------------------------

static void test_block_sizes() {
  const char* T = "block_sizes";
  for (int N = 10; N <= 100; ++N)
    for (int P = 1; P <= 7; ++P) {
      if (N / P < NG) continue;
      int total = 0, expect_off = 0;
      for (int c = 0; c < P; ++c) {
        const int gn[3] = {N, N, N}, dims[3] = {P, 1, 1}, coords[3] = {c, 0, 0};
        Block b = block_of(gn, dims, coords, 0, 1);
        check(b.off[0] == expect_off, T, "blocks overlap or leave a gap");
        check(b.n[0] >= NG, T, "block smaller than the ghost width");
        expect_off += b.n[0];
        total += b.n[0];
      }
      check(total == N, T, "block sizes do not add up to N");
    }
}

static void test_extrapolate() {
  const char* T = "extrapolate";
  // degree 2 in every direction: quadratic extrapolation is exact
  auto q = [](double x, double y, double z) { return (1 + x + x * x) * (2 - y + 3 * y * y) * (1 + z * z); };
  // a corner block of a 2 x 2 x 2 layout, and a single block
  const int gn[3] = {16, 16, 16}, dims[3] = {2, 2, 2}, coords[3] = {1, 0, 1};
  Block blocks[2] = {serial_block(10, -1, 1), block_of(gn, dims, coords, -1, 1)};
  for (const Block& b : blocks) {
    Fields u(2, b.npts);
    for (int v = 0; v < 2; ++v) {
      fill_all(b, u.var(v), q);  // exact everywhere, then spoil the outer ghosts
      for (int k = 0; k < b.s[2]; ++k)
        for (int j = 0; j < b.s[1]; ++j)
          for (int i = 0; i < b.s[0]; ++i) {
            const int ijk[3] = {i, j, k};
            bool outer_ghost = false;
            for (int d = 0; d < 3; ++d)
              if ((b.outer[d][0] && ijk[d] < NG) || (b.outer[d][1] && ijk[d] >= NG + b.n[d])) outer_ghost = true;
            if (outer_ghost) u.var(v)[b.idx(i, j, k)] = NAN;
          }
    }
    fill_outer_ghosts(b, u.ptr(), 2);
    double worst = 0;
    for (int v = 0; v < 2; ++v)
      for (int k = 0; k < b.s[2]; ++k)
        for (int j = 0; j < b.s[1]; ++j)
          for (int i = 0; i < b.s[0]; ++i) {
            const double e = std::fabs(u.var(v)[b.idx(i, j, k)] - q(b.x(0, i), b.x(1, j), b.x(2, k)));
            worst = std::isnan(e) ? INFINITY : std::fmax(worst, e);
          }
    check(worst < 1e-10, T, "ghost (edge or corner) not equal to the parabola");
  }
}

static void test_interp_exact() {
  const char* T = "interp_exact";
  auto c = [](double x, double y, double z) { return (1 + x - 2 * x * x * x) * (y * y * y + y) * (2 + z + z * z); };
  Block b = serial_block(12, -1, 1);
  Fields u(1, b.npts);
  fill_all(b, u.var(0), c);
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> pick(-1, 1);
  for (int q = 0; q < 1000; ++q) {
    const double x[3] = {pick(rng), pick(rng), pick(rng)};
    check(owns_point(b, x), T, "single block does not own a point inside it");
    check(close(interpolate(b, u.var(0), x), c(x[0], x[1], x[2]), 1e-12), T, "not exact on a cubic");
  }
}

static void test_owns_point() {
  const char* T = "owns_point";
  const int gn[3] = {20, 20, 10}, dims[3] = {2, 2, 1};
  std::vector<Block> blocks;
  for (int cy = 0; cy < 2; ++cy)
    for (int cx = 0; cx < 2; ++cx) {
      const int coords[3] = {cx, cy, 0};
      blocks.push_back(block_of(gn, dims, coords, -1, 1));
    }
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> pick(-1, 1);
  for (int q = 0; q < 1000; ++q) {
    const double x[3] = {pick(rng), pick(rng), pick(rng)};
    int owners = 0;
    for (const Block& b : blocks) owners += owns_point(b, x) ? 1 : 0;
    check(owners == 1, T, "point not owned by exactly one block");
  }
}

// ---- BSSN pieces -----------------------------------------------------------

static void test_adm() {
  using namespace bssn;
  const char* T = "adm";
  double u[NV];
  const double flat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, zero[3][3] = {{0}}, beta[3] = {0, 0, 0};
  adm_to_bssn(flat, zero, 1.0, beta, u);
  check(u[i_chi] == 1 && u[i_gt11] == 1 && u[i_gt12] == 0 && u[i_trK] == 0 && u[i_At11] == 0, T, "flat space");

  const double psi = 1.7, p4 = psi * psi * psi * psi;
  const double g[3][3] = {{p4, 0, 0}, {0, p4, 0}, {0, 0, p4}};
  adm_to_bssn(g, zero, 0.5, beta, u);
  check(close(u[i_chi], 1 / p4, 1e-14), T, "conformal metric: chi != psi^-4");
  check(close(u[i_gt11], 1, 1e-14) && close(u[i_gt33], 1, 1e-14) && u[i_gt13] == 0, T, "conformal metric: gt != delta");
  check(u[i_alpha] == 0.5, T, "lapse not copied");
}

static void test_puncture_point() {
  using namespace bssn;
  const char* T = "puncture_point";
  Punctures bh;
  bh.mass = {1.0};
  bh.pos = {{0.0, 0.0, 0.0}};
  double u[NV];
  puncture_point(bh, 0.6, 0.0, 0.8, u);  // r = 1, so psi = 1.5
  check(close(u[i_chi], 1 / std::pow(1.5, 4), 1e-14), T, "chi != psi^-4");
  check(close(u[i_alpha], 1 / (1.5 * 1.5), 1e-14), T, "alpha != psi^-2");
  check(u[i_gt11] == 1 && u[i_gt12] == 0 && u[i_trK] == 0 && u[i_beta1] == 0, T, "other variables");
}

// ---- Psi4 extraction ----------------------------------------------------
// The sign/factor convention (psi4.h) is checked on a linearised plane
// wave travelling in +x: h_yy = -h_zz = H_+(t-x), h_yz = H_x(t-x) must
// give Psi4 = d^2H_+/dt^2 - i d^2H_x/dt^2 at the evaluation point. The
// field is built on a grid with adm_to_bssn and the derivatives come
// from point_derivs, exactly as the extractor does in a run.
static void test_psi4() {
  using namespace bssn;
  const char* T = "psi4";
  const double centre[3] = {0, 0, 0};

  // Flat space: Psi4 = 0 exactly.
  {
    double u[NV] = {0}, d1[3 * NV] = {0}, d2[6 * N_D2] = {0};
    const double flat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, zero[3][3] = {{0}}, beta[3] = {0, 0, 0};
    adm_to_bssn(flat, zero, 1.0, beta, u);
    const double x[3] = {5, 0, 0};
    const auto v = psi4_at_point(u, d1, d2, x, centre);
    check(v.real() == 0 && v.imag() == 0, T, "flat space Psi4 != 0");
  }

  // Tetrad orthonormality with respect to a non-flat metric.
  {
    const double g[3][3] = {{2.0, 0.3, 0.1}, {0.3, 1.5, -0.2}, {0.1, -0.2, 1.2}};
    const double x[3] = {1.0, 2.0, 0.5};
    double er[3], et[3], ep[3], mre[3], mim[3];
    null_tetrad(g, x, centre, er, et, ep, mre, mim);
    auto ip = [&](const double* a, const double* b) {
      double s = 0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) s += g[i][j] * a[i] * b[j];
      return s;
    };
    check(close(ip(er, er), 1, 1e-14) && close(ip(et, et), 1, 1e-14) && close(ip(ep, ep), 1, 1e-14), T,
          "tetrad vectors not unit wrt gamma");
    check(std::fabs(ip(er, et)) < 1e-14 && std::fabs(ip(er, ep)) < 1e-14 && std::fabs(ip(et, ep)) < 1e-14, T,
          "tetrad vectors not orthogonal wrt gamma");
    // gamma(m, conj(m)) = 1, gamma(m, m) = 0.
    double mm_re = ip(mre, mre) - ip(mim, mim), mm_im = ip(mre, mim) + ip(mim, mre);
    check(close(ip(mre, mre) + ip(mim, mim), 1, 1e-14), T, "gamma(m, conj(m)) != 1");
    check(std::fabs(mm_re) < 1e-14 && std::fabs(mm_im) < 1e-14, T, "gamma(m, m) != 0");
  }

  // Mode list and column names.
  {
    check(psi4_modes(2).size() == 5, T, "l = 2 must have 5 modes");
    check(psi4_modes(3).size() == 12, T, "lmax = 3 must have 5 + 7 modes");
    check(psi4_modes(4).size() == 21, T, "lmax = 4 must have 5 + 7 + 9 modes");
    check(psi4_modes(4).front() == std::pair<int, int>(2, -2), T, "first mode must be (2,-2)");
    check(psi4_modes(4).back() == std::pair<int, int>(4, 4), T, "last mode at lmax = 4 must be (4,4)");
    Psi4Config cfg;
    cfg.radii = {4.0, 5.0};
    check(psi4_column_names(cfg).size() == 20, T, "2 radii x 5 modes x (re, im) must be 20 columns");
    check(psi4_column_names(cfg)[4] == "psi4_r4.00_l2m0_re", T, "column name format");
    cfg.lmax = 4;
    check(psi4_column_names(cfg).size() == 84, T, "lmax = 4: 2 radii x 21 modes x (re, im) must be 84 columns");
    check(psi4_column_names(cfg)[4] == "psi4_r4.00_l2m0_re", T, "l = 2 block must come first, unchanged");
    check(psi4_column_names(cfg).back() == "psi4_r5.00_l4m4_im", T, "last column at lmax = 4");
  }

  // Higher modes: analytic values of conj(_{-2}Y_lm) at theta = pi/2
  // (ct = 0, st = 1, phi = 0), from the Wigner-d formula in psi4.cpp.
  // These are exact identities, so the tolerance is 1e-12; the
  // orthonormality check below is the one with a quadrature tolerance.
  {
    const double pi = std::acos(-1.0);
    // (2,0): sqrt(15/32pi) (the old closed form, unchanged).
    check(close(conj_spin_weighted_harmonic(2, 0, 0.0, 1.0, 0.0).real(), std::sqrt(15.0 / (32.0 * pi)), 1e-12),
          T, "l=2 m=0 harmonic value at theta=pi/2");
    // (3,3): d^3_{3,2}(pi/2) = -sqrt(6)/8, so the value is
    // -sqrt(7/4pi) * sqrt(6)/8 = -sqrt(42)/(16 sqrt(pi)).
    check(close(conj_spin_weighted_harmonic(3, 3, 0.0, 1.0, 0.0).real(), -std::sqrt(42.0) / (16.0 * std::sqrt(pi)),
                1e-12),
          T, "l=3 m=3 harmonic value at theta=pi/2");
    check(std::fabs(conj_spin_weighted_harmonic(3, 3, 0.0, 1.0, 0.0).imag()) < 1e-14, T,
          "l=3 m=3 harmonic must be real at phi=0");
    // (3,0): d^3_{0,2}(pi/2) = 0 (proportional to cos theta).
    check(std::fabs(conj_spin_weighted_harmonic(3, 0, 0.0, 1.0, 0.0).real()) < 1e-14, T,
          "l=3 m=0 harmonic must vanish at theta=pi/2");
    // (4,0): d^4_{0,2}(pi/2) = -sqrt(10)/128, so the value is
    // -sqrt(9/4pi) * sqrt(10)/128 = -3 sqrt(10)/(256 sqrt(pi)).
    check(close(conj_spin_weighted_harmonic(4, 0, 0.0, 1.0, 0.0).real(),
                -3.0 * std::sqrt(10.0) / (256.0 * std::sqrt(pi)), 1e-12),
          T, "l=4 m=0 harmonic value at theta=pi/2");
    // l = 2 still goes through the old closed forms: the values above
    // for (2,0) and the column-name check are the bit-identity check
    // by construction (conj_spin_weighted_harmonic dispatches l = 2
    // to the original function, and the extractor uses 16 x 32
    // quadrature at lmax = 2, exactly as before).
  }

  // Higher modes: orthonormality, int conj(Y_lm) Y_l'm' dOmega = delta.
  // Midpoint rule on a 120 x 240 theta/phi grid; the tolerance is the
  // quadrature error of that grid (the analytic values above are the
  // exact checks). Y = conj(conj(Y)).
  {
    const int nth = 120, nph = 240;
    const double dth = std::acos(-1.0) / nth, dph = 2.0 * std::acos(-1.0) / nph;
    auto inner = [&](int l1, int m1, int l2, int m2) {
      std::complex<double> s(0, 0);
      for (int it = 0; it < nth; ++it) {
        const double th = (it + 0.5) * dth, ct = std::cos(th), st = std::sin(th);
        for (int ip = 0; ip < nph; ++ip) {
          const double ph = (ip + 0.5) * dph;
          const std::complex<double> a = conj_spin_weighted_harmonic(l1, m1, ct, st, ph);
          const std::complex<double> b = std::conj(conj_spin_weighted_harmonic(l2, m2, ct, st, ph));
          s += a * b * st * dth * dph;
        }
      }
      return s;
    };
    for (const auto& lm : psi4_modes(4)) {
      const auto v = inner(lm.first, lm.second, lm.first, lm.second);
      check(close(v.real(), 1.0, 2e-3) && std::fabs(v.imag()) < 2e-3, T, "harmonic norm != 1");
    }
    const std::pair<int, int> off[][2] = {{{2, 0}, {3, 0}}, {{2, 2}, {4, 2}}, {{3, 1}, {3, -1}}, {{4, 0}, {2, 0}}};
    for (const auto& pr : off) {
      const auto v = inner(pr[0].first, pr[0].second, pr[1].first, pr[1].second);
      check(std::fabs(v.real()) < 2e-3 && std::fabs(v.imag()) < 2e-3, T, "harmonics not orthogonal");
    }
  }

  // Linearised plane wave, amplitude 1e-3 (nonlinear corrections ~1e-6).
  {
    const double A = 1e-3;
    Block b = serial_block(24, -1.5, 1.5);
    Fields f(NV, b.npts);
    const double beta[3] = {0, 0, 0};
    for (int k = 0; k < b.s[2]; ++k)
      for (int j = 0; j < b.s[1]; ++j)
        for (int i = 0; i < b.s[0]; ++i) {
          const double x = b.x(0, i), y = b.x(1, j), z = b.x(2, k);
          const double uu = -x;  // u = t - x at t = 0
          const double hp = A * std::cos(uu), hx = A * std::cos(uu);
          const double g[3][3] = {{1, 0, 0}, {0, 1 + hp, hx}, {0, hx, 1 - hp}};
          // K_ij = -1/2 d_t gamma_ij, d_t H = -A sin(u) = A sin(x).
          const double s = A * std::sin(x);
          const double K[3][3] = {{0, 0, 0}, {0, -0.5 * s, -0.5 * s}, {0, -0.5 * s, 0.5 * s}};
          double uarr[NV];
          adm_to_bssn(g, K, 1.0, beta, uarr);
          const size_t p = b.idx(i, j, k);
          for (int v = 0; v < NV; ++v) f.var(v)[p] = uarr[v];
          (void)y;
          (void)z;
        }
    // Evaluation point (1, 0, 0): a grid point, u = -1. Stored indices
    // are global index + NG: x = 1 is global 20, y = z = 0 are global 12.
    const int ii = 23, jj = 15, kk = 15;  // x = 1, y = 0, z = 0
    const fd::idx_t p = b.idx(ii, jj, kk);
    const Stencil st(b, 0.0);
    double uarr[NV], d1[3 * NV], d2[6 * N_D2];
    values_and_d1(f, p, st, uarr, d1);
    second_derivs(f, p, st, d2);
    const double x[3] = {1.0, 0.0, 0.0};
    const auto v = psi4_at_point(uarr, d1, d2, x, centre);
    // d^2H/dt^2 = -A cos(u) at u = -1, for both H_+ and H_x.
    const double expect = -A * std::cos(-1.0);
    check(close(v.real(), expect, 0.05), T, "plane wave Re Psi4 != d^2H_+/dt^2");
    check(close(v.imag(), -expect, 0.05), T, "plane wave Im Psi4 != -d^2H_x/dt^2");
  }
}

// ---- apparent horizon ---------------------------------------------------
//
// NOTE: these tests are written, not run (build-only scope, 2026-12-05;
// the user verifies). Tolerances below are deliberately loose where
// the number is a property of the discretised data rather than an
// exact identity: the user should tighten them once the first run
// shows what the finder actually returns.
static void test_horizon() {
  using namespace bssn;
  const char* T = "horizon";
  const double centre[3] = {0, 0, 0};

  // Flat space: Theta = 2/r on a sphere (div s = 2/r, K = 0), no
  // horizon anywhere; the chi level function is constant, so its
  // Theta is undefined (NaN).
  {
    double u[NV] = {0}, d1[3 * NV] = {0}, d2[6 * N_D2] = {0};
    const double flat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, zero[3][3] = {{0}}, beta[3] = {0, 0, 0};
    adm_to_bssn(flat, zero, 1.0, beta, u);
    const double x[3] = {5, 0, 0};
    check(close(theta_at_point(u, d1, d2, x, centre, 0), 0.4, 1e-12), T, "flat sphere Theta != 2/r");
    check(std::isnan(theta_at_point(u, d1, d2, x, centre, 1)), T, "flat chi Theta should be NaN (d chi = 0)");
    check(std::isnan(theta_at_point(u, d1, d2, centre, centre, 0)), T, "sphere Theta at r = 0 should be NaN");
  }

  // 2nd-order derivatives: exact on quadratics (centred 2nd order is).
  {
    Block b = serial_block(12, -0.6, 0.5);
    Fields f(NV, b.npts);
    fill_all(b, f.var(0), [](double x, double, double) { return x * x; });
    const Stencil st(b, 0.0);
    const int ii = NG + 5, jj = NG + 5, kk = NG + 5;  // x = -0.6 + 8*0.1 = 0.2
    const fd::idx_t p = b.idx(ii, jj, kk);
    double u[NV], d1[3 * NV], d2[6 * N_D2];
    values_and_d1_2nd(f, p, st, u, d1);
    second_derivs_2nd(f, p, st, d2);
    check(close(d1[3 * 0 + 0], 0.4, 1e-12), T, "2nd-order d1 of x^2 != 2x");
    check(close(d2[6 * 0 + 0], 2.0, 1e-12), T, "2nd-order d2 of x^2 != 2");
    check(std::fabs(d2[6 * 0 + 1]) < 1e-12, T, "2nd-order d11 of x^2 != 0");
  }

  // Bin layout sizes for dx = 0.25, one centre.
  {
    HorizonConfig cfg;
    const double dx[3] = {0.25, 0.25, 0.25};
    const HorizonBinLayout lay = horizon_bin_layout(cfg, dx, 1);
    check(lay.nb_r == 23, T, "sphere bins for rmax 3, dx 0.25 should be 23");
    check(lay.nb_c == 139, T, "chi bins for chi_max 0.7, width 0.005 should be 139");
    check(lay.per_order == (23 + 139) * 7, T, "bin layout size");
  }

  // Single puncture, M = 1, at the origin (Brill-Lindquist, K = 0).
  // In isotropic coordinates the horizon is at r = M/2 = 0.5, so Theta
  // is negative inside (r = 0.25) and positive outside (r = 1), and
  // the areal radius is R = 2M. Block 33^3 on [-4, 4]^3: dx = 0.25,
  // grid points on multiples of 0.25 (the puncture itself sits on a
  // grid point here — forbidden in a run, harmless for filling test
  // data, since Theta is only evaluated away from it).
  {
    Block b = serial_block(33, -4.0, 4.0);
    Fields f(NV, b.npts);
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    for (int k = 0; k < b.s[2]; ++k)
      for (int j = 0; j < b.s[1]; ++j)
        for (int i = 0; i < b.s[0]; ++i) {
          double uarr[NV];
          puncture_point(bh, b.x(0, i), b.x(1, j), b.x(2, k), uarr);
          const size_t p = b.idx(i, j, k);
          for (int v = 0; v < NV; ++v) f.var(v)[p] = uarr[v];
        }
    const Stencil st(b, 0.0);
    auto theta_sphere = [&](int ii) {
      const fd::idx_t p = b.idx(ii, NG + 16, NG + 16);  // y = z = 0
      double uarr[NV], d1[3 * NV], d2[6 * N_D2];
      values_and_d1(f, p, st, uarr, d1);
      second_derivs(f, p, st, d2);
      const double x[3] = {b.x(0, ii), 0.0, 0.0};
      return theta_at_point(uarr, d1, d2, x, centre, 0);
    };
    check(theta_sphere(NG + 17) < 0, T, "puncture Theta at r = 0.25 should be < 0 (inside)");
    check(theta_sphere(NG + 20) > 0, T, "puncture Theta at r = 1 should be > 0 (outside)");

    HorizonConfig cfg;
    cfg.enabled = true;
    cfg.method = "both";
    std::vector<Point> centres = {{0.0, 0.0, 0.0}};
    const std::vector<double> bins = horizon_partial_bins(b, f, cfg, centres);
    check(bins.size() == 2 * horizon_bin_layout(cfg, b.dx, 1).per_order, T, "partial bins size");
    const std::vector<HorizonSurface> surfaces = horizon_surfaces_from_bins(bins, cfg, b.dx, centres);
    const HorizonSurface* s0 = nullptr;
    const HorizonSurface* chi = nullptr;
    for (const auto& sf : surfaces) {
      if (sf.id == "s0") s0 = &sf;
      if (sf.id == "chi") chi = &sf;
    }
    check(s0 != nullptr, T, "sphere finder found no horizon on a single puncture");
    if (s0) {
      check(close(s0->R, 2.0, 0.2), T, "single puncture sphere R != 2M (20%)");
      check(s0->r_h > 0.3 && s0->r_h < 0.8, T, "single puncture r_h outside [0.3, 0.8]");
      check(std::isfinite(s0->err_r) && s0->err_r < s0->r_h, T, "sphere err_r not finite / larger than r_h");
      check(std::isfinite(s0->err_R) && std::isfinite(s0->err_M), T, "sphere err_R / err_M not finite");
    }
    check(chi != nullptr, T, "chi finder found no horizon on a single puncture");
    if (chi && s0) check(close(chi->R, s0->R, 0.3), T, "chi and sphere R disagree by > 30%");
  }

  // Flat space through the whole finder: no surface anywhere.
  {
    Block b = serial_block(16, -4.0, 4.0);
    Fields f(NV, b.npts);
    for (int k = 0; k < b.s[2]; ++k)
      for (int j = 0; j < b.s[1]; ++j)
        for (int i = 0; i < b.s[0]; ++i) {
          const double flat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, zero[3][3] = {{0}}, beta[3] = {0, 0, 0};
          double uarr[NV];
          adm_to_bssn(flat, zero, 1.0, beta, uarr);
          const size_t p = b.idx(i, j, k);
          for (int v = 0; v < NV; ++v) f.var(v)[p] = uarr[v];
        }
    HorizonConfig cfg;
    cfg.enabled = true;
    const std::vector<Point> no_centres;
    const std::vector<double> bins = horizon_partial_bins(b, f, cfg, no_centres);
    const std::vector<HorizonSurface> surfaces = horizon_surfaces_from_bins(bins, cfg, b.dx, no_centres);
    check(surfaces.empty(), T, "flat space finder should find no horizon");
  }
}

// ---- Bowen-York punctures -------------------------------------------------
// Written, not run (build-only scope): the user verifies them. The
// hand-computed values below are the check on the Bowen-York formula
// itself; the adm_to_bssn comparison is the check on the psi^-6
// convention (header); the u-solve checks are the check on the
// puncture-method Hamiltonian-constraint solve.
static void test_bowen_york() {
  using namespace bssn;
  const char* T = "bowen_york";

  // P = S = 0 reproduces Brill-Lindquist exactly (r = 1, psi = 1.5).
  {
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    bh.momentum = {{0.0, 0.0, 0.0}};
    bh.spin = {{0.0, 0.0, 0.0}};
    check(!bowen_york_active(bh), T, "P = S = 0 must not be Bowen-York");
    double u[NV];
    puncture_point(bh, 0.6, 0.0, 0.8, u);
    check(close(u[i_chi], 1 / std::pow(1.5, 4), 1e-14), T, "BL chi != psi^-4");
    check(close(u[i_alpha], 1 / (1.5 * 1.5), 1e-14), T, "BL alpha != psi^-2");
    check(u[i_At11] == 0 && u[i_At12] == 0 && u[i_At33] == 0, T, "BL At != 0");
  }

  // Spin hand-check: S = (0, 0, 0.5) at (1, 0, 0) gives only
  // Atilde_12 = 3 S / r^3 = 1.5 (eps_120 = +1 picks out S_z n_x).
  {
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    bh.momentum = {{0.0, 0.0, 0.0}};
    bh.spin = {{0.0, 0.0, 0.5}};
    check(bowen_york_active(bh), T, "spin must be Bowen-York");
    double A[6];
    bowen_york_atilde(bh, 1.0, 0.0, 0.0, A);
    check(close(A[1], 1.5, 1e-14), T, "spin Atilde_12 != 3S/r^3");
    check(A[0] == 0 && A[2] == 0 && A[3] == 0 && A[4] == 0 && A[5] == 0, T, "spin Atilde has other components");
  }

  // Momentum hand-check: P = (0.3, 0, 0) at (0, 1, 0) gives only
  // Atilde_12 = (3/2) P_x = 0.45 (P.n = 0, so the trace term drops).
  {
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    bh.momentum = {{0.3, 0.0, 0.0}};
    bh.spin = {{0.0, 0.0, 0.0}};
    double A[6];
    bowen_york_atilde(bh, 0.0, 1.0, 0.0, A);
    check(close(A[1], 0.45, 1e-14), T, "momentum Atilde_12 != (3/2) P_x");
    check(A[0] == 0 && A[2] == 0 && A[3] == 0 && A[4] == 0 && A[5] == 0, T, "momentum Atilde has other components");
  }

  // Tracefree and transverse at a generic point.
  {
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    bh.momentum = {{0.2, -0.1, 0.05}};
    bh.spin = {{0.1, 0.2, -0.3}};
    const double x[3] = {1.3, 0.4, -0.7};
    double A[6];
    bowen_york_atilde(bh, x[0], x[1], x[2], A);
    const double tr = A[0] + A[3] + A[5];
    const double scale = std::fmax(std::fabs(A[0]), std::fmax(std::fabs(A[1]), std::fabs(A[3])));
    check(std::fabs(tr) < 1e-12 * (1.0 + scale), T, "Atilde trace != 0");
    // Divergence by central differences (h = 1e-3): the Bowen-York
    // tensor is transverse, so d_j Atilde_ij = 0 for each i.
    const double h = 1e-3;
    // Stored order (11, 12, 13, 22, 23, 33) for the pair (i, j).
    const int qof[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    for (int i = 0; i < 3; ++i) {
      double div = 0;
      for (int j = 0; j < 3; ++j) {
        double xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
        xp[j] += h;
        xm[j] -= h;
        double Ap[6], Am[6];
        bowen_york_atilde(bh, xp[0], xp[1], xp[2], Ap);
        bowen_york_atilde(bh, xm[0], xm[1], xm[2], Am);
        div += (Ap[qof[i][j]] - Am[qof[i][j]]) / (2 * h);
      }
      check(std::fabs(div) < 1e-5, T, "Atilde divergence != 0");
    }
  }

  // psi^-6 convention: puncture_point_by must agree with adm_to_bssn
  // on the same (g, K) = (psi^4 delta, psi^-2 Atilde).
  {
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    bh.momentum = {{0.1, 0.2, 0.0}};
    bh.spin = {{0.0, 0.0, 0.3}};
    const double psi = 1.5;
    double A[6];
    bowen_york_atilde(bh, 0.6, 0.0, 0.8, A);  // r = 1
    const double p4 = psi * psi * psi * psi;
    const double g[3][3] = {{p4, 0, 0}, {0, p4, 0}, {0, 0, p4}};
    double K[3][3] = {{0}};
    const int pi[6] = {0, 0, 0, 1, 1, 2}, pj[6] = {0, 1, 2, 1, 2, 2};
    for (int q = 0; q < 6; ++q) K[pi[q]][pj[q]] = K[pj[q]][pi[q]] = A[q] / (psi * psi);
    const double beta[3] = {0, 0, 0};
    double u1[NV], u2[NV];
    adm_to_bssn(g, K, 1.0 / (psi * psi), beta, u1);
    puncture_point_by(bh, psi, A, u2);
    for (int v = 0; v < NV; ++v)
      check(close(u1[v], u2[v], 1e-14), T, "puncture_point_by disagrees with adm_to_bssn");
  }

  // u-solve: P = S = 0 gives u = 0 exactly (one sweep, zero residual).
  {
    Block b = serial_block(16, -4.0, 4.0);
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    bh.momentum = {{0.0, 0.0, 0.0}};
    bh.spin = {{0.0, 0.0, 0.0}};
    std::vector<double> u;
    double max_res = -1;
    const int it = solve_bowen_york_u(b, bh, BowenYorkSolve{}, u, max_res);
    check(it == 1, T, "P = S = 0 solve must finish in one sweep");
    check(max_res == 0, T, "P = S = 0 solve residual must be 0");
    double umax = 0;
    for (double v : u) umax = std::fmax(umax, std::fabs(v));
    check(umax == 0, T, "P = S = 0 solve must give u = 0");
  }

  // u-solve: small momentum. The solve must converge with a small
  // residual, u must be small and non-negative (maximum principle:
  // -Delta u = (1/8) psi^-7 Atilde^2 > 0), and the residual must be
  // far below the Brill-Lindquist violation (u = 0) at the same points.
  {
    Block b = serial_block(16, -4.0, 4.0);
    Punctures bh;
    bh.mass = {1.0};
    bh.pos = {{0.0, 0.0, 0.0}};
    bh.momentum = {{0.1, 0.0, 0.0}};
    bh.spin = {{0.0, 0.0, 0.0}};
    std::vector<double> u;
    double max_res = -1;
    const int it = solve_bowen_york_u(b, bh, BowenYorkSolve{}, u, max_res);
    check(it > 1 && it < 20000, T, "small-P solve must converge in range");
    check(max_res < 1e-8, T, "small-P solve residual must be < 1e-8");
    double umin = 0, umax = 0;
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          const double v = u[b.idx(i, j, k)];
          umin = std::fmin(umin, v);
          umax = std::fmax(umax, v);
        }
    check(umin >= -1e-12, T, "u must not go negative");
    check(umax > 0 && umax < 0.1, T, "u must be small and positive");
    // Brill-Lindquist violation at the same points: with u = 0 the
    // residual is just the source term (1/8) psi_BL^-7 Atilde^2.
    double bl_max = 0;
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          const double psi = psi_bl(bh, b.x(0, i), b.x(1, j), b.x(2, k));
          const double s = 0.125 * std::pow(psi, -7.0) *
                           bowen_york_atilde_sq(bh, b.x(0, i), b.x(1, j), b.x(2, k));
          bl_max = std::fmax(bl_max, s);
        }
    check(bl_max > 1e-4, T, "BL violation must be large (else the test is vacuous)");
    check(max_res < 1e-4 * bl_max, T, "solve must reduce the BL violation by > 1e4");
  }
}

int main() {
  test_fd_exact();
  test_fd_order();
  test_block_sizes();
  test_extrapolate();
  test_interp_exact();
  test_owns_point();
  test_adm();
  test_puncture_point();
  test_psi4();
  test_horizon();
  test_bowen_york();
  if (failures == 0) std::printf("all unit tests passed\n");
  return failures == 0 ? 0 : 1;
}
