// Apparent-horizon finder: see horizon.h for the design, the formulas,
// the error bars, and the limitations. The plumbing (when it runs, where
// the numbers go) is in physics/bssn/bssn.cpp, driver/simulation.cpp
// and output/horizon_file.cpp.
//
// Formulas (per grid point, for a trial surface f = const)
// --------------------------------------------------------
// With gamma_ij = gt_ij / chi and K_ij = At_ij / chi + gamma_ij trK / 3
// (At is the stored conformal traceless extrinsic curvature,
// At_ij = chi * (K_ij - gamma_ij trK / 3); see adm.cpp):
//
//   s^i      = gamma^ij d_j f / |d f|_gamma,  |d f|^2 = gamma^ij d_i f d_j f
//   D_i s^i  = d_i s^i + s^i d_i ln sqrt(det gamma)
//   Theta    = D_i s^i - trK + K_ij s^i s^j
//
// d_i s^i needs d_i gamma^ij and d_i d_j f. For f = r the second
// derivatives are analytic (d_i d_j r = (delta_ij - n_i n_j) / r);
// for f = chi they are the second derivatives of chi, which the RHS
// already computes (chi is in D2_VARS). No second derivatives of K
// are needed anywhere: Theta needs only first derivatives of gamma
// and K. The derivatives used are the same 4th-order ones the RHS
// uses (point_derivs.h); the 2nd-order set in values_and_d1_2nd /
// second_derivs_2nd exists only for the err_r_disc proxy.
#include "physics/bssn/horizon.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "core/par.h"
#include "physics/bssn/generated/bssn_kernels.h"
#include "physics/bssn/point_derivs.h"
#include "physics/fd.h"

namespace bssn {

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// Symmetric pair (a, b), a <= b, for the 6 stored components of gt / At.
const int PA[6] = {0, 0, 0, 1, 1, 2}, PB[6] = {0, 1, 2, 1, 2, 2};
// Second-derivative index for (a, b): xx, xy, xz, yy, yz, zz.
int d2m(int a, int b) {
  if (a > b) std::swap(a, b);
  return a == 0 ? b : (a == 1 ? (b == 1 ? 3 : 4) : 5);
}

double det3(const double g[3][3]) {
  return g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
         g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
}

void inv3(const double g[3][3], double det, double gu[3][3]) {
  gu[0][0] = (g[1][1] * g[2][2] - g[1][2] * g[2][1]) / det;
  gu[0][1] = gu[1][0] = (g[0][2] * g[2][1] - g[0][1] * g[2][2]) / det;
  gu[0][2] = gu[2][0] = (g[0][1] * g[1][2] - g[0][2] * g[1][1]) / det;
  gu[1][1] = (g[0][0] * g[2][2] - g[0][2] * g[2][0]) / det;
  gu[1][2] = gu[2][1] = (g[0][2] * g[1][0] - g[0][0] * g[1][2]) / det;
  gu[2][2] = (g[0][0] * g[1][1] - g[0][1] * g[1][0]) / det;
}

// Theta and the quantities the binning needs, at one point. ok = false
// (theta NaN) if the point is unusable. mode 0: f = r about centre;
// mode 1: f = chi.
struct ThetaPoint {
  double theta = NaN;  // expansion
  double norm = NaN;   // |d f|_gamma
  double sqrtg = NaN;  // sqrt(det gamma)
  double chi = NaN;
  bool ok = false;
};

ThetaPoint theta_full(const double u[24], const double d1[3 * 24], const double d2[6 * 11], const double x[3],
                      const double centre[3], int mode) {
  ThetaPoint out;
  const double chi = u[i_chi];
  if (!(chi > 0) || !std::isfinite(chi)) return out;
  out.chi = chi;
  double gt[3][3], gu[3][3];
  for (int q = 0; q < 6; ++q) gt[PA[q]][PB[q]] = gt[PB[q]][PA[q]] = u[i_gt11 + q];
  const double detgt = det3(gt);
  if (!(detgt > 0) || !std::isfinite(detgt)) return out;
  inv3(gt, detgt, gu);
  const double trK = u[i_trK];
  if (!std::isfinite(trK)) return out;

  // Physical metric gamma_ij = gt_ij / chi, gamma^ij = chi * gt^ij,
  // and its first derivatives (same arithmetic as psi4.cpp).
  double g[3][3], gu_phys[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      g[i][j] = gt[i][j] / chi;
      gu_phys[i][j] = chi * gu[i][j];
    }
  const double detg = detgt / (chi * chi * chi);
  if (!(detg > 0) || !std::isfinite(detg)) return out;
  out.sqrtg = std::sqrt(detg);
  double dchi[3], dgt[6][3];
  for (int a = 0; a < 3; ++a) {
    dchi[a] = d1[3 * i_chi + a];
    for (int q = 0; q < 6; ++q) dgt[q][a] = d1[3 * (i_gt11 + q) + a];
  }
  double dg[3][3][3];
  for (int q = 0; q < 6; ++q) {
    const int i = PA[q], j = PB[q];
    for (int a = 0; a < 3; ++a) {
      const double v = dgt[q][a] / chi - gt[i][j] * dchi[a] / (chi * chi);
      dg[a][i][j] = v;
      dg[a][j][i] = v;
    }
  }

  // Level function f and its first and second derivatives.
  double df[3], ddf[3][3];
  if (mode == 0) {
    double rv[3], r2 = 0;
    for (int d = 0; d < 3; ++d) {
      rv[d] = x[d] - centre[d];
      r2 += rv[d] * rv[d];
    }
    const double r = std::sqrt(r2);
    if (!(r > 0) || !std::isfinite(r)) return out;
    for (int a = 0; a < 3; ++a) {
      df[a] = rv[a] / r;
      for (int b = 0; b < 3; ++b)
        ddf[a][b] = ((a == b ? 1.0 : 0.0) - df[a] * df[b]) / r;
    }
  } else {
    for (int a = 0; a < 3; ++a) {
      df[a] = dchi[a];
      for (int b = 0; b < 3; ++b) ddf[a][b] = d2[6 * 0 + d2m(a, b)];  // chi is D2_VARS[0]
    }
  }

  // Outward unit normal s^i = gamma^ij d_j f / |d f|.
  double n2 = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) n2 += gu_phys[i][j] * df[i] * df[j];
  if (!(n2 > 0) || !std::isfinite(n2)) return out;
  const double norm = std::sqrt(n2);
  out.norm = norm;
  double s[3];
  for (int i = 0; i < 3; ++i) {
    double v = 0;
    for (int j = 0; j < 3; ++j) v += gu_phys[i][j] * df[j];
    s[i] = v / norm;
  }

  // d_a s^i: d_a gamma^ij = -gamma^ik gamma^jl d_a gamma_kl.
  double dgu[3][3][3];
  for (int a = 0; a < 3; ++a)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double v = 0;
        for (int k = 0; k < 3; ++k)
          for (int l = 0; l < 3; ++l) v -= gu_phys[i][k] * gu_phys[j][l] * dg[a][k][l];
        dgu[a][i][j] = v;
      }
  double dn2[3] = {0, 0, 0};
  for (int a = 0; a < 3; ++a) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) dn2[a] += dgu[a][i][j] * df[i] * df[j];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) dn2[a] += 2.0 * gu_phys[i][j] * ddf[a][i] * df[j];
  }
  double ds[3][3], dlnsqrtg[3];
  for (int a = 0; a < 3; ++a) {
    const double dn = dn2[a] / (2.0 * norm);
    for (int i = 0; i < 3; ++i) {
      double v = 0;
      for (int j = 0; j < 3; ++j) v += dgu[a][i][j] * df[j] + gu_phys[i][j] * ddf[a][j];
      ds[a][i] = v / norm - s[i] * dn / norm;
    }
    double v = 0;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) v += gu_phys[j][k] * dg[a][j][k];
    dlnsqrtg[a] = 0.5 * v;
  }
  double div = 0;
  for (int a = 0; a < 3; ++a) div += ds[a][a] + s[a] * dlnsqrtg[a];

  // K_ij s^i s^j, with K_ij = At_ij / chi + gamma_ij trK / 3.
  double kss = 0;
  for (int q = 0; q < 6; ++q) {
    const int i = PA[q], j = PB[q];
    const double kij = u[i_At11 + q] / chi + g[i][j] * trK / 3.0;
    kss += (i == j ? 1.0 : 2.0) * kij * s[i] * s[j];
  }
  out.theta = div - trK + kss;
  out.ok = std::isfinite(out.theta);
  return out;
}

// One bin of summed quantities (see horizon.h for the layout).
struct Bin {
  double sum_theta = 0, sumsq_theta = 0, sum_chi = 0, sum_r = 0, sum_an = 0, count = 0;
};

void add_to_bin(double* bins, size_t off, const ThetaPoint& tp, double r) {
  bins[off + 0] += tp.theta;
  bins[off + 1] += tp.theta * tp.theta;
  bins[off + 2] += tp.chi;
  bins[off + 3] += r;
  bins[off + 4] += tp.sqrtg * tp.norm;
  bins[off + 5] += 1.0;
  bins[off + 6] = 0.0;
}

// Per-bin means from summed bins: r (shell coordinate), Theta, its
// variance, chi, and the shell-volume area estimate at the bin.
struct BinMean {
  double coord = 0, theta = 0, var = 0, chi = 0, area = 0;
  bool ok = false;
};

BinMean bin_mean(const double* bins, size_t off, double width, double dvol) {
  BinMean m;
  const double n = bins[off + 5];
  if (!(n >= 5.0)) return m;  // too few points for a trustworthy mean
  m.coord = bins[off + 3] / n;
  m.theta = bins[off + 0] / n;
  m.var = bins[off + 1] / n - m.theta * m.theta;
  if (m.var < 0) m.var = 0;
  m.chi = bins[off + 2] / n;
  m.area = bins[off + 4] * dvol / width;
  m.ok = std::isfinite(m.theta) && std::isfinite(m.area) && m.area > 0;
  return m;
}

}  // namespace

HorizonConfig read_horizon(const Params& p) {
  HorizonConfig cfg;
  const int en = p.integer("horizon_enable", 0);
  if (en != 0 && en != 1)
    par::abort("horizon_enable must be 0 or 1, got " + std::to_string(en));
  cfg.enabled = en != 0;
  cfg.rmax = p.num("horizon_rmax", 3.0);
  if (!std::isfinite(cfg.rmax) || !(cfg.rmax > 0))
    par::abort("horizon_rmax must be > 0, got " + std::to_string(cfg.rmax));
  cfg.chi_max = p.num("horizon_chi_max", 0.7);
  if (!std::isfinite(cfg.chi_max) || !(cfg.chi_max > 0) || cfg.chi_max > 1.0)
    par::abort("horizon_chi_max must be in (0, 1], got " + std::to_string(cfg.chi_max));
  cfg.chi_width = p.num("horizon_chi_width", 0.005);
  if (!std::isfinite(cfg.chi_width) || !(cfg.chi_width > 0) || cfg.chi_width >= cfg.chi_max)
    par::abort("horizon_chi_width must be > 0 and < horizon_chi_max, got " + std::to_string(cfg.chi_width));
  cfg.method = p.str("horizon_method", "both");
  if (cfg.method != "sphere" && cfg.method != "chi" && cfg.method != "both")
    par::abort("horizon_method must be sphere, chi or both, got " + cfg.method);
  return cfg;
}

double theta_at_point(const double u[24], const double d1[3 * 24], const double d2[6 * 11], const double x[3],
                      const double centre[3], int mode) {
  if (mode != 0 && mode != 1) par::abort("theta_at_point: mode must be 0 (sphere) or 1 (chi)");
  return theta_full(u, d1, d2, x, centre, mode).theta;
}

void values_and_d1_2nd(const Fields& f, fd::idx_t p, const Stencil& s, double* u, double* d1) {
  for (int v = 0; v < NV; ++v) {
    const double* fv = f.var(v);
    u[v] = fv[p];
    d1[3 * v + 0] = (fv[p + s.st[0]] - fv[p - s.st[0]]) * (s.ih[0] / 2.0);
    d1[3 * v + 1] = (fv[p + s.st[1]] - fv[p - s.st[1]]) * (s.ih[1] / 2.0);
    d1[3 * v + 2] = (fv[p + s.st[2]] - fv[p - s.st[2]]) * (s.ih[2] / 2.0);
  }
}

void second_derivs_2nd(const Fields& f, fd::idx_t p, const Stencil& s, double* d2) {
  for (int q = 0; q < N_D2; ++q) {
    const double* fv = f.var(D2_VARS[q]);
    double* o = d2 + 6 * q;
    o[0] = (fv[p - s.st[0]] - 2.0 * fv[p] + fv[p + s.st[0]]) * (s.ih[0] * s.ih[0]);
    o[1] = (fv[p + s.st[0] + s.st[1]] - fv[p + s.st[0] - s.st[1]] - fv[p - s.st[0] + s.st[1]] +
            fv[p - s.st[0] - s.st[1]]) *
           (s.ih[0] * s.ih[1] / 4.0);
    o[2] = (fv[p + s.st[0] + s.st[2]] - fv[p + s.st[0] - s.st[2]] - fv[p - s.st[0] + s.st[2]] +
            fv[p - s.st[0] - s.st[2]]) *
           (s.ih[0] * s.ih[2] / 4.0);
    o[3] = (fv[p - s.st[1]] - 2.0 * fv[p] + fv[p + s.st[1]]) * (s.ih[1] * s.ih[1]);
    o[4] = (fv[p + s.st[1] + s.st[2]] - fv[p + s.st[1] - s.st[2]] - fv[p - s.st[1] + s.st[2]] +
            fv[p - s.st[1] - s.st[2]]) *
           (s.ih[1] * s.ih[2] / 4.0);
    o[5] = (fv[p - s.st[2]] - 2.0 * fv[p] + fv[p + s.st[2]]) * (s.ih[2] * s.ih[2]);
  }
}

HorizonBinLayout horizon_bin_layout(const HorizonConfig& cfg, const double dx[3], int ncentres) {
  HorizonBinLayout lay;
  const double dxmin = std::fmin(dx[0], std::fmin(dx[1], dx[2]));
  const double width = 0.5 * dxmin;
  lay.nb_r = static_cast<int>(cfg.rmax / width) - 1;
  if (lay.nb_r < 2)
    par::abort("horizon_rmax = " + std::to_string(cfg.rmax) + " is too small for dx = " + std::to_string(dxmin) +
               " (sphere bins need at least 2 shells of width dx/2)");
  lay.nb_c = static_cast<int>(cfg.chi_max / cfg.chi_width) - 1;
  if (lay.nb_c < 2)
    par::abort("horizon_chi_max / horizon_chi_width gives fewer than 2 chi shells");
  lay.per_order = (static_cast<size_t>(ncentres) * static_cast<size_t>(lay.nb_r) + static_cast<size_t>(lay.nb_c)) * 7;
  return lay;
}

std::vector<double> horizon_partial_bins(const Block& b, const Fields& u, const HorizonConfig& cfg,
                                         const std::vector<Point>& centres) {
  const HorizonBinLayout lay = horizon_bin_layout(cfg, b.dx, static_cast<int>(centres.size()));
  std::vector<double> bins(2 * lay.per_order, 0.0);
  const double dxmin = std::fmin(b.dx[0], std::fmin(b.dx[1], b.dx[2]));
  const double width = 0.5 * dxmin;
  const Stencil s(b, 0.0);

  for (int k = NG; k < NG + b.n[2]; ++k)
    for (int j = NG; j < NG + b.n[1]; ++j)
      for (int i = NG; i < NG + b.n[0]; ++i) {
        // Skip points whose derivatives use extrapolated ghosts: within
        // 2 stored indices of an outer face.
        const int ijk[3] = {i, j, k};
        bool near_outer = false;
        for (int d = 0; d < 3; ++d)
          if ((b.outer[d][0] && ijk[d] < NG + 2) || (b.outer[d][1] && ijk[d] >= NG + b.n[d] - 2)) near_outer = true;
        if (near_outer) continue;
        const fd::idx_t p = b.idx(i, j, k);
        const double x[3] = {b.x(0, i), b.x(1, j), b.x(2, k)};
        double uu[NV], d1[3 * NV], d2[6 * N_D2];
        values_and_d1(u, p, s, uu, d1);
        second_derivs(u, p, s, d2);
        double uu2[NV], d1b[3 * NV], d2b[6 * N_D2];
        values_and_d1_2nd(u, p, s, uu2, d1b);
        second_derivs_2nd(u, p, s, d2b);
        const double chi = uu[i_chi];

        // Sphere searches, one per tracked centre.
        for (size_t c = 0; c < centres.size(); ++c) {
          double rv[3], r2 = 0;
          for (int d = 0; d < 3; ++d) {
            rv[d] = x[d] - centres[c][d];
            r2 += rv[d] * rv[d];
          }
          const double r = std::sqrt(r2);
          const int bin = static_cast<int>(r / width) - 1;
          if (bin < 0 || bin >= lay.nb_r) continue;
          const size_t base = (c * static_cast<size_t>(lay.nb_r) + static_cast<size_t>(bin)) * 7;
          const ThetaPoint t4 = theta_full(uu, d1, d2, x, centres[c].data(), 0);
          if (t4.ok) add_to_bin(bins.data(), base, t4, r);
          const ThetaPoint t2 = theta_full(uu2, d1b, d2b, x, centres[c].data(), 0);
          if (t2.ok) add_to_bin(bins.data(), lay.per_order + base, t2, r);
        }

        // Chi search: one global search, no points masked (see
        // horizon.h: masking the puncture neighbourhood would delete
        // the shells where the crossing lives).
        if (cfg.method == "chi" || cfg.method == "both") {
          if (chi >= cfg.chi_width && chi < cfg.chi_max) {
            const int bin = static_cast<int>(chi / cfg.chi_width) - 1;
            if (bin >= 0 && bin < lay.nb_c) {
              const double r0 = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
              const size_t base =
                  (centres.size() * static_cast<size_t>(lay.nb_r) + static_cast<size_t>(bin)) * 7;
              const ThetaPoint t4 = theta_full(uu, d1, d2, x, centres.empty() ? x : centres[0].data(), 1);
              if (t4.ok) add_to_bin(bins.data(), base, t4, r0);
              const ThetaPoint t2 = theta_full(uu2, d1b, d2b, x, centres.empty() ? x : centres[0].data(), 1);
              if (t2.ok) add_to_bin(bins.data(), lay.per_order + base, t2, r0);
            }
          }
        }
      }
  return bins;
}

std::vector<HorizonSurface> horizon_surfaces_from_bins(const std::vector<double>& summed, const HorizonConfig& cfg,
                                                       const double dx[3], const std::vector<Point>& centres) {
  const HorizonBinLayout lay = horizon_bin_layout(cfg, dx, static_cast<int>(centres.size()));
  if (summed.size() != 2 * lay.per_order)
    par::abort("horizon_surfaces_from_bins: summed bins have the wrong size");
  const double dxmin = std::fmin(dx[0], std::fmin(dx[1], dx[2]));
  const double width = 0.5 * dxmin;
  const double dvol = dx[0] * dx[1] * dx[2];
  std::vector<HorizonSurface> out;

  // One crossing search over a bin-mean series. The series carries, per
  // bin, the search coordinate (r or chi) in coord, the mean radius in
  // rad, the mean chi, and the area. Returns false when there is no
  // outermost negative-to-positive crossing.
  auto search = [&](const std::vector<BinMean>& ms, const std::vector<double>& rad, double& coord_h,
                    double& r_h, double& chi_h, double& area_h, double& slope, double& sigma) {
    for (int i = static_cast<int>(ms.size()) - 2; i >= 0; --i) {
      if (!ms[static_cast<size_t>(i)].ok || !ms[static_cast<size_t>(i + 1)].ok) continue;
      const double t0 = ms[static_cast<size_t>(i)].theta, t1 = ms[static_cast<size_t>(i + 1)].theta;
      if (!(t0 < 0 && t1 >= 0)) continue;
      const double c0 = ms[static_cast<size_t>(i)].coord, c1 = ms[static_cast<size_t>(i + 1)].coord;
      if (!(c1 > c0)) continue;
      const double frac = -t0 / (t1 - t0);
      coord_h = c0 + frac * (c1 - c0);
      r_h = rad[static_cast<size_t>(i)] + frac * (rad[static_cast<size_t>(i + 1)] - rad[static_cast<size_t>(i)]);
      chi_h = ms[static_cast<size_t>(i)].chi + frac * (ms[static_cast<size_t>(i + 1)].chi - ms[static_cast<size_t>(i)].chi);
      area_h = ms[static_cast<size_t>(i)].area + frac * (ms[static_cast<size_t>(i + 1)].area - ms[static_cast<size_t>(i)].area);
      slope = (t1 - t0) / (c1 - c0);
      sigma = std::sqrt(0.5 * (ms[static_cast<size_t>(i)].var + ms[static_cast<size_t>(i + 1)].var));
      return true;
    }
    return false;
  };

  auto finish = [&](HorizonSurface& sf, double coord_h, double r_h, double chi_h, double area_h, double slope,
                    double err_coord_interp, double err_coord_bin, double err_coord_disc,
                    double dr_dcoord) {
    (void)coord_h;
    (void)chi_h;
    sf.r_h = r_h;
    sf.area = area_h;
    sf.R = std::sqrt(area_h / (4.0 * PI));
    sf.m_irr = 0.5 * sf.R;
    sf.dtheta_dcoord = slope;
    sf.err_r_interp = std::fabs(dr_dcoord) * err_coord_interp;
    sf.err_r_bin = std::fabs(dr_dcoord) * err_coord_bin;
    sf.err_r_disc = std::fabs(dr_dcoord) * err_coord_disc;
    sf.err_r = std::sqrt(sf.err_r_interp * sf.err_r_interp + sf.err_r_bin * sf.err_r_bin +
                         sf.err_r_disc * sf.err_r_disc);
    sf.err_R = (r_h > 0) ? sf.R * sf.err_r / r_h : NaN;
    sf.err_M = 0.5 * sf.err_R;
    sf.found = true;
  };

  // Sphere searches.
  if (cfg.method == "sphere" || cfg.method == "both") {
    for (size_t c = 0; c < centres.size(); ++c) {
      std::vector<BinMean> ms4(static_cast<size_t>(lay.nb_r)), ms2(static_cast<size_t>(lay.nb_r));
      std::vector<double> rad4(static_cast<size_t>(lay.nb_r)), rad2(static_cast<size_t>(lay.nb_r));
      for (int i = 0; i < lay.nb_r; ++i) {
        const size_t off4 = (c * static_cast<size_t>(lay.nb_r) + static_cast<size_t>(i)) * 7;
        const size_t off2 = lay.per_order + off4;
        ms4[static_cast<size_t>(i)] = bin_mean(summed.data(), off4, width, dvol);
        ms2[static_cast<size_t>(i)] = bin_mean(summed.data(), off2, width, dvol);
        // For the sphere search the coordinate IS the radius.
        rad4[static_cast<size_t>(i)] = ms4[static_cast<size_t>(i)].coord;
        rad2[static_cast<size_t>(i)] = ms2[static_cast<size_t>(i)].coord;
        // bin_mean stores the mean point radius in coord (sumR / count);
        // keep the same value as the radius series.
        ms4[static_cast<size_t>(i)].coord = rad4[static_cast<size_t>(i)];
        ms2[static_cast<size_t>(i)].coord = rad2[static_cast<size_t>(i)];
      }
      double coord_h, r_h, chi_h, area_h, slope, sigma;
      if (!search(ms4, rad4, coord_h, r_h, chi_h, area_h, slope, sigma)) continue;
      double coord_h2, r_h2, chi_h2, area_h2, slope2, sigma2;
      const bool found2 = search(ms2, rad2, coord_h2, r_h2, chi_h2, area_h2, slope2, sigma2);
      HorizonSurface sf;
      sf.id = "s" + std::to_string(c);
      sf.method = "sphere";
      for (int d = 0; d < 3; ++d) sf.centre[d] = centres[c][d];
      finish(sf, coord_h, r_h, chi_h, area_h, slope, sigma / std::fabs(slope), width / 2.0,
             found2 ? std::fabs(r_h - r_h2) : width, 1.0);
      out.push_back(sf);
    }
  }

  // Chi search.
  if (cfg.method == "chi" || cfg.method == "both") {
    std::vector<BinMean> ms4(static_cast<size_t>(lay.nb_c)), ms2(static_cast<size_t>(lay.nb_c));
    std::vector<double> rad4(static_cast<size_t>(lay.nb_c)), rad2(static_cast<size_t>(lay.nb_c));
    for (int i = 0; i < lay.nb_c; ++i) {
      const size_t off4 = (centres.size() * static_cast<size_t>(lay.nb_r) + static_cast<size_t>(i)) * 7;
      const size_t off2 = lay.per_order + off4;
      ms4[static_cast<size_t>(i)] = bin_mean(summed.data(), off4, cfg.chi_width, dvol);
      ms2[static_cast<size_t>(i)] = bin_mean(summed.data(), off2, cfg.chi_width, dvol);
      // Search coordinate is chi (mean chi of the bin); the radius
      // series is the mean |x| of the bin.
      ms4[static_cast<size_t>(i)].coord = ms4[static_cast<size_t>(i)].chi;
      ms2[static_cast<size_t>(i)].coord = ms2[static_cast<size_t>(i)].chi;
      // Mean radius of the bin (sumR / count, from the raw bins).
      rad4[static_cast<size_t>(i)] = summed[off4 + 5] > 0 ? summed[off4 + 3] / summed[off4 + 5] : 0.0;
      rad2[static_cast<size_t>(i)] = summed[off2 + 5] > 0 ? summed[off2 + 3] / summed[off2 + 5] : 0.0;
    }
    double coord_h, r_h, chi_h, area_h, slope, sigma;
    if (search(ms4, rad4, coord_h, r_h, chi_h, area_h, slope, sigma)) {
      double coord_h2, r_h2, chi_h2, area_h2, slope2, sigma2;
      const bool found2 = search(ms2, rad2, coord_h2, r_h2, chi_h2, area_h2, slope2, sigma2);
      // dr/dchi from the bracketing bins of the 4th-order search.
      double drdc = 0;
      for (int i = static_cast<int>(ms4.size()) - 2; i >= 0; --i) {
        if (!ms4[static_cast<size_t>(i)].ok || !ms4[static_cast<size_t>(i + 1)].ok) continue;
        if (ms4[static_cast<size_t>(i)].theta < 0 && ms4[static_cast<size_t>(i + 1)].theta >= 0) {
          const double dc = ms4[static_cast<size_t>(i + 1)].coord - ms4[static_cast<size_t>(i)].coord;
          if (dc != 0) drdc = (rad4[static_cast<size_t>(i + 1)] - rad4[static_cast<size_t>(i)]) / dc;
          break;
        }
      }
      HorizonSurface sf;
      sf.id = "chi";
      sf.method = "chi";
      sf.centre[0] = sf.centre[1] = sf.centre[2] = 0.0;
      const double err_c_interp = sigma / std::fabs(slope);
      const double err_c_disc = found2 ? std::fabs(coord_h - coord_h2) : cfg.chi_width;
      finish(sf, coord_h, r_h, chi_h, area_h, slope, err_c_interp, cfg.chi_width / 2.0, err_c_disc, drdc);
      out.push_back(sf);
    }
  }
  return out;
}

}  // namespace bssn
