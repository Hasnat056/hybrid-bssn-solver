// Psi4 extraction: see psi4.h for the design, the convention, and the
// limitations. This file contains the mathematics; the plumbing (when it
// runs, where the numbers go) is in physics/bssn/bssn.cpp,
// driver/simulation.cpp and output/psi4_file.cpp.
//
// Formulas
// --------
// With gamma_ij = gt_ij / chi and K_ij = At_ij / chi + gamma_ij trK / 3
// (At is the stored conformal traceless extrinsic curvature,
// At_ij = chi * (K_ij - gamma_ij trK / 3); see adm.cpp):
//
//   Gamma^k_ij = (1/2) gamma^kl (d_i gamma_jl + d_j gamma_il - d_l gamma_ij)
//   R_ij = d_k Gamma^k_ij - d_j Gamma^k_ik
//          + Gamma^k_kl Gamma^l_ij - Gamma^k_jl Gamma^l_ik
//   E_ij = R_ij + trK K_ij - K_i^m K_mj
//   B_ij = sym( eps_i^kl D_k K_lj ),   eps_ijk = sqrt(det gamma) [ijk]
//   Psi4 = (E_ij - i B_ij) conj(m)^i conj(m)^j
//
// E_ij and B_ij are the electric and magnetic parts of the Weyl tensor
// (Baumgarte & Shapiro, "Numerical Relativity", ch. 2; Alcubierre,
// "Introduction to 3+1 Numerical Relativity", ch. 2; the extraction
// itself follows Baker et al., Phys. Rev. D 75, 124024 (2007), and the
// standard NR extraction reviewed in e.g. Bishop & Rezzolla,
// Living Rev. Relativity 19, 2 (2016)). The sign convention was checked
// by hand on a linearised plane wave travelling in +x (see the unit
// test test_psi4_wave in tests/unit_tests.cpp): for h_yy = -h_zz = H_+(t-x),
// h_yz = H_x(t-x), the formulas above give
// Psi4 = d^2H_+/dt^2 - i d^2H_x/dt^2, i.e. Psi4 = d^2/dt^2 (h_+ - i h_x)
// for an outgoing wave, so double time integration of the extracted
// Psi4 returns the strain h_+ - i h_x (up to integration constants).
// The gauge wave is a null test of the same formulas: it is flat space
// in wavy coordinates, so E_ij = B_ij = 0 and Psi4 = 0 analytically.
//
// Derivatives of gamma and K are built from the 4th-order derivatives
// of the BSSN variables (values_and_d1 / second_derivs, point_derivs.h),
// so Psi4 uses exactly the derivative arithmetic the RHS and the
// constraints use. No second derivatives of At or trK are needed: E and
// B need only first derivatives of K.
#include "physics/bssn/psi4.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

#include "core/par.h"
#include "mesh/interp.h"
#include "physics/bssn/generated/bssn_kernels.h"
#include "physics/bssn/point_derivs.h"

namespace bssn {

namespace {

constexpr double PI = 3.14159265358979323846;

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

// Inverse of a 3x3 matrix (adjugate / determinant). Caller checks det > 0.
void inv3(const double g[3][3], double det, double gu[3][3]) {
  gu[0][0] = (g[1][1] * g[2][2] - g[1][2] * g[2][1]) / det;
  gu[0][1] = gu[1][0] = (g[0][2] * g[2][1] - g[0][1] * g[2][2]) / det;
  gu[0][2] = gu[2][0] = (g[0][1] * g[1][2] - g[0][2] * g[1][1]) / det;
  gu[1][1] = (g[0][0] * g[2][2] - g[0][2] * g[2][0]) / det;
  gu[1][2] = gu[2][1] = (g[0][2] * g[1][0] - g[0][0] * g[1][2]) / det;
  gu[2][2] = (g[0][0] * g[1][1] - g[0][1] * g[1][0]) / det;
}

double inner(const double g[3][3], const double a[3], const double b[3]) {
  double s = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) s += g[i][j] * a[i] * b[j];
  return s;
}

// Gauss-Legendre nodes (x = cos theta) and weights on [-1, 1], the
// standard Newton iteration on the Legendre polynomial (Numerical
// Recipes, gauleg). Integrates polynomials in cos theta up to degree
// 2N-1 exactly; N = 16 is far more than the l = 2 harmonics need.
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(static_cast<size_t>(n), 0.0);
  w.assign(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(PI * (i + 0.75) / (n + 0.5));
    double pp = 0;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0, p1 = 0.0;
      for (int j = 0; j < n; ++j) {
        const double p2 = p1;
        p1 = p0;
        p0 = ((2 * j + 1) * z * p1 - j * p2) / (j + 1);
      }
      pp = n * (z * p0 - p1) / (z * z - 1.0);
      const double dz = -p0 / pp;
      z += dz;
      if (std::fabs(dz) < 1e-15) break;
    }
    x[static_cast<size_t>(i)] = -z;
    x[static_cast<size_t>(n - 1 - i)] = z;
    w[static_cast<size_t>(i)] = 2.0 / ((1.0 - z * z) * pp * pp);
    w[static_cast<size_t>(n - 1 - i)] = w[static_cast<size_t>(i)];
  }
}

// conj(_{-2}Y_{2m}(theta, phi)), l = 2 only. The harmonics are
//   m =  0: sqrt(15/32pi) sin^2(theta)
//   m = +1: sqrt(5/16pi) sin(theta) (1 + cos(theta)) e^{+i phi}
//   m = -1: sqrt(5/16pi) sin(theta) (1 - cos(theta)) e^{-i phi}
//   m = +2: sqrt(5/64pi) (1 + cos(theta))^2 e^{+2i phi}
//   m = -2: sqrt(5/64pi) (1 - cos(theta))^2 e^{-2i phi}
// each of unit L2 norm over the sphere (checked by hand: e.g. for
// m = 2, (5/64pi) * 2pi * int_{-1}^{1} (1+x)^4 dx = 1).
std::complex<double> conj_sylm2(int m, double ct, double st, double phi) {
  double amp = 0, f = 0;
  if (m == 0) {
    amp = std::sqrt(15.0 / (32.0 * PI));
    f = st * st;
  } else if (m == 1) {
    amp = std::sqrt(5.0 / (16.0 * PI));
    f = st * (1.0 + ct);
  } else if (m == -1) {
    amp = std::sqrt(5.0 / (16.0 * PI));
    f = st * (1.0 - ct);
  } else if (m == 2) {
    amp = std::sqrt(5.0 / (64.0 * PI));
    f = (1.0 + ct) * (1.0 + ct);
  } else {  // m == -2
    amp = std::sqrt(5.0 / (64.0 * PI));
    f = (1.0 - ct) * (1.0 - ct);
  }
  // conj(Y) = amp * f * exp(-i m phi).
  return std::polar(amp * f, -static_cast<double>(m) * phi);
}

double small_factorial(int n) {
  double f = 1.0;
  for (int i = 2; i <= n; ++i) f *= static_cast<double>(i);
  return f;
}

// Wigner small-d matrix element d^l_{mp,m}(beta), from the standard sum
// (Edmonds, "Angular Momentum in Quantum Mechanics", eq. (4.1.15);
// also Wikipedia, "Wigner D-matrix"):
//
//   d^l_{mp,m}(beta) = sum_s (-1)^{mp-m+s} sqrt((l+mp)! (l-mp)! (l+m)! (l-m)!)
//     / ((l+m-s)! s! (mp-m+s)! (l-mp-s)!)
//     * cos(beta/2)^{2l+m-mp-2s} sin(beta/2)^{mp-m+2s}
//
// summed over the s for which every factorial is defined. ch and sh are
// cos(beta/2) and sin(beta/2); the caller passes sqrt((1+ct)/2) and
// sqrt((1-ct)/2), so no acos is needed. l <= 4 here, so every factorial
// is at most 8! and the sum has at most 5 terms.
double wigner_d(int l, int mp, int m, double ch, double sh) {
  const double norm =
      std::sqrt(small_factorial(l + mp) * small_factorial(l - mp) * small_factorial(l + m) * small_factorial(l - m));
  double sum = 0;
  for (int s = 0; s <= l; ++s) {
    const int a = l + m - s, b = s, c = mp - m + s, d = l - mp - s;
    if (a < 0 || b < 0 || c < 0 || d < 0) continue;
    const int pcos = 2 * l + m - mp - 2 * s, psin = mp - m + 2 * s;
    double term = norm / (small_factorial(a) * small_factorial(b) * small_factorial(c) * small_factorial(d));
    term *= std::pow(ch, pcos) * std::pow(sh, psin);
    if (std::abs(mp - m + s) % 2 != 0) term = -term;  // (-1)^{mp-m+s}
    sum += term;
  }
  return sum;
}

// General spin-weight -2 harmonic, conj(_{-2}Y_lm), from the Wigner
// small-d matrix:
//
//   _{-2}Y_lm(theta, phi) = sqrt((2l+1)/4pi) d^l_{m,2}(theta) e^{i m phi}
//
// The phase convention is the one fixed by the l = 2 closed forms
// above: no (-1)^m prefactor. Checked term by term against those
// closed forms for l = 2 (see the report): for every m in -2..2 the
// sum above reproduces the closed-form amplitude and phi dependence
// exactly (e.g. m = 2 gives d^2_{2,2} = cos^4(theta/2), hence
// sqrt(5/64pi) (1+cos theta)^2; m = 1 gives
// d^2_{1,2} = 2 cos^3(theta/2) sin(theta/2), hence
// sqrt(5/16pi) sin(theta) (1+cos theta)). The extractor therefore
// keeps the closed forms for l = 2 and uses this only for l >= 3.
std::complex<double> conj_sylm_general(int l, int m, double ct, double st, double phi) {
  const double ch = std::sqrt(std::fmax(0.0, (1.0 + ct) / 2.0));
  const double sh = std::sqrt(std::fmax(0.0, (1.0 - ct) / 2.0));
  (void)st;  // the Wigner-d form needs only cos(theta/2), sin(theta/2)
  const double amp = std::sqrt((2.0 * l + 1.0) / (4.0 * PI));
  const double d = wigner_d(l, m, 2, ch, sh);
  return std::polar(amp * d, -static_cast<double>(m) * phi);
}

}  // namespace

std::complex<double> conj_spin_weighted_harmonic(int l, int m, double ct, double st, double phi) {
  if (l == 2) return conj_sylm2(m, ct, st, phi);
  return conj_sylm_general(l, m, ct, st, phi);
}

Psi4Config read_psi4(const Params& p) {
  Psi4Config cfg;
  const int en = p.integer("psi4_enable", 0);
  if (en != 0 && en != 1)
    par::abort("psi4_enable must be 0 or 1, got " + std::to_string(en));
  cfg.enabled = en != 0;
  const auto centre = p.list("psi4_centre", {0.0, 0.0, 0.0});
  if (centre.size() != 3)
    par::abort("psi4_centre needs 3 values, got " + std::to_string(centre.size()));
  for (int d = 0; d < 3; ++d) {
    if (!std::isfinite(centre[d]))
      par::abort("psi4_centre must be finite, got " + std::to_string(centre[d]));
    cfg.centre[d] = centre[d];
  }
  cfg.radii = p.list("psi4_radii", {5.0});
  if (cfg.radii.empty()) par::abort("psi4_radii needs at least one radius");
  for (double r : cfg.radii)
    if (!std::isfinite(r) || !(r > 0))
      par::abort("psi4_radii must be > 0 and finite, got " + std::to_string(r));
  cfg.lmax = p.integer("psi4_lmax", 2);
  if (cfg.lmax < 2 || cfg.lmax > 4)
    par::abort("psi4_lmax must be 2, 3 or 4 (modes l = 2..lmax), got " + std::to_string(cfg.lmax));
  return cfg;
}

std::vector<std::pair<int, int>> psi4_modes(int lmax) {
  if (lmax < 2 || lmax > 4) par::abort("psi4_modes: lmax must be 2, 3 or 4");
  std::vector<std::pair<int, int>> modes;
  for (int l = 2; l <= lmax; ++l)
    for (int m = -l; m <= l; ++m) modes.push_back({l, m});
  return modes;
}

std::vector<std::string> psi4_column_names(const Psi4Config& cfg) {
  std::vector<std::string> names;
  char buf[64];
  for (double r : cfg.radii)
    for (const auto& lm : psi4_modes(cfg.lmax)) {
      std::snprintf(buf, sizeof buf, "psi4_r%.2f_l%dm%d_re", r, lm.first, lm.second);
      names.push_back(buf);
      std::snprintf(buf, sizeof buf, "psi4_r%.2f_l%dm%d_im", r, lm.first, lm.second);
      names.push_back(buf);
    }
  return names;
}

void null_tetrad(const double g[3][3], const double x[3], const double centre[3], double er[3], double et[3],
                 double ep[3], double m_re[3], double m_im[3]) {
  double rv[3];
  double r2 = 0;
  for (int d = 0; d < 3; ++d) {
    rv[d] = x[d] - centre[d];
    r2 += rv[d] * rv[d];
  }
  const double r = std::sqrt(r2);
  double rh[3];
  for (int d = 0; d < 3; ++d) rh[d] = rv[d] / r;
  // Coordinate theta / phi basis at this direction.
  const double ct = rh[2] < -1.0 ? -1.0 : (rh[2] > 1.0 ? 1.0 : rh[2]);
  const double st = std::sqrt(std::fmax(0.0, 1.0 - ct * ct));
  const double phi = std::atan2(rh[1], rh[0]);
  const double cp = std::cos(phi), sp = std::sin(phi);
  const double eth_c[3] = {ct * cp, ct * sp, -st};
  const double eph_c[3] = {-sp, cp, 0.0};
  // Orthonormalise with respect to gamma_ij (Gram-Schmidt), so that
  // gamma(m, conj(m)) = 1 and gamma(m, m) = 0 exactly, even where the
  // metric differs from flat. At the poles st = 0 and the coordinate
  // basis above is (e_theta, e_phi) = ((+-1, 0, 0), (0, 1, 0)), which
  // is still an orthonormal pair, so no special case is needed.
  const double nr = std::sqrt(inner(g, rh, rh));
  for (int d = 0; d < 3; ++d) er[d] = rh[d] / nr;
  const double a = inner(g, eth_c, er);
  double etu[3];
  for (int d = 0; d < 3; ++d) etu[d] = eth_c[d] - a * er[d];
  const double nt = std::sqrt(inner(g, etu, etu));
  for (int d = 0; d < 3; ++d) et[d] = etu[d] / nt;
  const double b = inner(g, eph_c, er), c = inner(g, eph_c, et);
  double epu[3];
  for (int d = 0; d < 3; ++d) epu[d] = eph_c[d] - b * er[d] - c * et[d];
  const double np = std::sqrt(inner(g, epu, epu));
  for (int d = 0; d < 3; ++d) ep[d] = epu[d] / np;
  const double s = 1.0 / std::sqrt(2.0);
  for (int d = 0; d < 3; ++d) {
    m_re[d] = s * et[d];
    m_im[d] = s * ep[d];
  }
}

std::complex<double> psi4_at_point(const double u[24], const double d1[3 * 24], const double d2[6 * 11],
                                   const double x[3], const double centre[3]) {
  const std::complex<double> nan_c(std::numeric_limits<double>::quiet_NaN(),
                                   std::numeric_limits<double>::quiet_NaN());
  const double chi = u[i_chi];
  if (!(chi > 0) || !std::isfinite(chi)) return nan_c;
  double gt[3][3], gu[3][3];
  for (int q = 0; q < 6; ++q) gt[PA[q]][PB[q]] = gt[PB[q]][PA[q]] = u[i_gt11 + q];
  const double detgt = det3(gt);
  if (!(detgt > 0) || !std::isfinite(detgt)) return nan_c;
  inv3(gt, detgt, gu);
  const double trK = u[i_trK];
  if (!std::isfinite(trK)) return nan_c;

  // --- physical metric, its derivatives, and K_ij -------------------
  // gamma_ij = gt_ij / chi; gamma^ij = chi * gt^ij (det gt = 1).
  double g[3][3], gu_phys[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      g[i][j] = gt[i][j] / chi;
      gu_phys[i][j] = chi * gu[i][j];
    }
  double dchi[3], dgt[6][3];
  for (int a = 0; a < 3; ++a) {
    dchi[a] = d1[3 * i_chi + a];
    for (int q = 0; q < 6; ++q) dgt[q][a] = d1[3 * (i_gt11 + q) + a];
  }
  // dg[a][i][j] = d_a gamma_ij; ddg[a][b][i][j] = d_a d_b gamma_ij.
  double dg[3][3][3], ddg[3][3][3][3];
  for (int q = 0; q < 6; ++q) {
    const int i = PA[q], j = PB[q];
    for (int a = 0; a < 3; ++a) {
      const double v = dgt[q][a] / chi - gt[i][j] * dchi[a] / (chi * chi);
      dg[a][i][j] = v;
      dg[a][j][i] = v;
    }
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        const double dd = d2[6 * (1 + q) + d2m(a, b)];
        const double v = dd / chi - (dgt[q][a] * dchi[b] + dgt[q][b] * dchi[a]) / (chi * chi) -
                         gt[i][j] * d2[6 * 0 + d2m(a, b)] / (chi * chi) +
                         2.0 * gt[i][j] * dchi[a] * dchi[b] / (chi * chi * chi);
        ddg[a][b][i][j] = v;
        ddg[a][b][j][i] = v;
        ddg[b][a][i][j] = v;
        ddg[b][a][j][i] = v;
      }
  }
  double K[3][3], dK[3][3][3];
  for (int q = 0; q < 6; ++q) {
    const int i = PA[q], j = PB[q];
    const double At = u[i_At11 + q];
    const double kv = At / chi + g[i][j] * trK / 3.0;
    K[i][j] = kv;
    K[j][i] = kv;
    for (int a = 0; a < 3; ++a) {
      const double dAt = d1[3 * (i_At11 + q) + a];
      const double dtrK = d1[3 * i_trK + a];
      const double v = dAt / chi - At * dchi[a] / (chi * chi) + dg[a][i][j] * trK / 3.0 + g[i][j] * dtrK / 3.0;
      dK[a][i][j] = v;
      dK[a][j][i] = v;
    }
  }

  // --- Christoffel symbols and their derivatives --------------------
  double Gam[3][3][3], dGam[3][3][3][3];
  for (int k = 0; k < 3; ++k)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double s = 0;
        for (int l = 0; l < 3; ++l) s += gu_phys[k][l] * (dg[i][j][l] + dg[j][i][l] - dg[l][i][j]);
        Gam[k][i][j] = 0.5 * s;
      }
  for (int m = 0; m < 3; ++m)
    for (int k = 0; k < 3; ++k)
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double s = 0;
          for (int l = 0; l < 3; ++l) {
            // d_m gamma^kl = -gamma^ka gamma^lb d_m gamma_ab.
            double dgu = 0;
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) dgu -= gu_phys[k][a] * gu_phys[l][b] * dg[m][a][b];
            s += dgu * (dg[i][j][l] + dg[j][i][l] - dg[l][i][j]) +
                 gu_phys[k][l] * (ddg[m][i][j][l] + ddg[m][j][i][l] - ddg[m][l][i][j]);
          }
          dGam[m][k][i][j] = 0.5 * s;
        }

  // --- 3-Ricci --------------------------------------------------------
  double R[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) {
        s += dGam[k][k][i][j] - dGam[j][k][i][k];
        for (int l = 0; l < 3; ++l) s += Gam[k][k][l] * Gam[l][i][j] - Gam[k][j][l] * Gam[l][i][k];
      }
      R[i][j] = s;
    }

  // --- electric part --------------------------------------------------
  double E[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double kk = 0;
      for (int m = 0; m < 3; ++m) {
        double kim = 0;
        for (int n = 0; n < 3; ++n) kim += gu_phys[m][n] * K[i][n];
        kk += kim * K[m][j];
      }
      E[i][j] = R[i][j] + trK * K[i][j] - kk;
    }

  // --- magnetic part --------------------------------------------------
  // D_k K_lj, then B_ij = sym(eps_i^kl D_k K_lj) with
  // eps_ijk = sqrt(det gamma) [ijk], det gamma = det(gt) / chi^3.
  const double detg = detgt / (chi * chi * chi);
  const double sqdet = std::sqrt(detg);
  double DK[3][3][3];
  for (int k = 0; k < 3; ++k)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double s = dK[k][i][j];
        for (int m = 0; m < 3; ++m) s -= Gam[m][k][i] * K[m][j] + Gam[m][k][j] * K[i][m];
        DK[k][i][j] = s;
      }
  auto perm = [](int a, int b, int c) {
    // Permutation sign of (a, b, c), 0 if any two are equal:
    // +1 for an even number of inversions, -1 for an odd number.
    if (a == b || b == c || a == c) return 0;
    const int inv = (a > b ? 1 : 0) + (a > c ? 1 : 0) + (b > c ? 1 : 0);
    return inv % 2 == 0 ? 1 : -1;
  };
  double Bt[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k)
        for (int l = 0; l < 3; ++l) {
          double eps = 0;
          for (int m = 0; m < 3; ++m)
            for (int n = 0; n < 3; ++n)
              eps += gu_phys[k][m] * gu_phys[l][n] * sqdet * perm(i, m, n);
          s += eps * DK[k][l][j];
        }
      Bt[i][j] = s;
    }
  double B[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) B[i][j] = 0.5 * (Bt[i][j] + Bt[j][i]);

  // --- tetrad and Psi4 ------------------------------------------------
  double rv2 = 0;
  for (int d = 0; d < 3; ++d) rv2 += (x[d] - centre[d]) * (x[d] - centre[d]);
  if (!(rv2 > 0) || !std::isfinite(rv2)) return nan_c;
  double er[3], et[3], ep[3], mre[3], mim[3];
  null_tetrad(g, x, centre, er, et, ep, mre, mim);
  // a_i = conj(m)_i = m_re - i m_im.
  std::complex<double> a[3];
  for (int d = 0; d < 3; ++d) a[d] = std::complex<double>(mre[d], -mim[d]);
  std::complex<double> qE(0, 0), qB(0, 0);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      qE += E[i][j] * a[i] * a[j];
      qB += B[i][j] * a[i] * a[j];
    }
  const std::complex<double> psi4 = qE - std::complex<double>(0, 1) * qB;
  if (!std::isfinite(psi4.real()) || !std::isfinite(psi4.imag())) return nan_c;
  return psi4;
}

Psi4Extractor::Psi4Extractor(const Psi4Config& cfg) : cfg_(cfg) {
  // Quadrature scales with lmax (see psi4.h): 16 x 32 at lmax = 2
  // (unchanged), 24 x 48 at lmax = 4.
  gauss_legendre(4 * cfg_.lmax + 8, gl_x_, gl_w_);
  nphi_ = 8 * cfg_.lmax + 16;
}

std::vector<double> Psi4Extractor::extract(const Block& b, const Fields& u) const {
  const auto modes = psi4_modes(cfg_.lmax);
  const size_t ncols = cfg_.radii.size() * modes.size() * 2;
  std::vector<double> part(ncols, 0.0);
  if (!cfg_.enabled) return part;

  // Every sphere must fit inside the global grid with room for the
  // interpolation stencil (4 grid spacings from the nearest face).
  double dxmax = 0;
  for (int d = 0; d < 3; ++d) dxmax = std::fmax(dxmax, b.dx[d]);
  for (double R : cfg_.radii) {
    double mind = 1e300;
    for (int d = 0; d < 3; ++d) {
      const double hi = b.lo[d] + b.gn[d] * b.dx[d];
      mind = std::fmin(mind, std::fmin(cfg_.centre[d] - b.lo[d], hi - cfg_.centre[d]));
    }
    if (!(R + 4.0 * dxmax < mind))
      par::abort("psi4 radius " + std::to_string(R) +
                 " does not fit inside the grid (centre to nearest face is " + std::to_string(mind) +
                 ", need radius + 4*dx < that); use a smaller psi4_radii or a bigger box");
  }

  // Psi4 on the grid points: owned points plus one ghost layer on each
  // side, which is all the 4-point interpolation stencil can reach
  // from a sample point in an owned cell. (The 4th-order derivatives
  // reach 2 points, so stored indices [2, s-2) are safe.)
  Fields psi(2, b.npts);
  const Stencil s(b, 0.0);
#pragma omp parallel for collapse(2) schedule(static)
  for (int k = 2; k < b.s[2] - 2; ++k)
    for (int j = 2; j < b.s[1] - 2; ++j)
      for (int i = 2; i < b.s[0] - 2; ++i) {
        const fd::idx_t p = b.idx(i, j, k);
        double uu[NV], d1[3 * NV], d2[6 * N_D2];
        values_and_d1(u, p, s, uu, d1);
        second_derivs(u, p, s, d2);
        const double x[3] = {b.x(0, i), b.x(1, j), b.x(2, k)};
        const std::complex<double> v = psi4_at_point(uu, d1, d2, x, cfg_.centre);
        psi.var(0)[p] = v.real();
        psi.var(1)[p] = v.imag();
      }

  // Sphere samples: Gauss-Legendre in cos theta, uniform in phi.
  const double dphi = 2.0 * PI / nphi_;
  for (size_t ri = 0; ri < cfg_.radii.size(); ++ri) {
    const double R = cfg_.radii[ri];
    for (size_t ti = 0; ti < gl_x_.size(); ++ti) {
      const double ct = gl_x_[ti], st = std::sqrt(std::fmax(0.0, 1.0 - ct * ct));
      const double w = gl_w_[ti] * dphi;
      for (int pi = 0; pi < nphi_; ++pi) {
        const double phi = 2.0 * PI * pi / nphi_;
        const double dir[3] = {st * std::cos(phi), st * std::sin(phi), ct};
        double x[3];
        for (int d = 0; d < 3; ++d) x[d] = cfg_.centre[d] + R * dir[d];
        if (!owns_point(b, x)) continue;
        const double re = interpolate(b, psi.var(0), x);
        const double im = interpolate(b, psi.var(1), x);
        const std::complex<double> v(re, im);
        for (size_t mi = 0; mi < modes.size(); ++mi) {
          const std::complex<double> c =
              v * conj_spin_weighted_harmonic(modes[mi].first, modes[mi].second, ct, st, phi) * w;
          const size_t idx = (ri * modes.size() + mi) * 2;
          part[idx] += c.real();
          part[idx + 1] += c.imag();
        }
      }
    }
  }
  return part;
}

}  // namespace bssn
