#include "physics/bssn/initial_data/puncture.h"

#include <cmath>
#include <cstdio>

#include "core/par.h"
#include "physics/bssn/generated/bssn_kernels.h"

namespace bssn {

Punctures read_punctures(const Params& p) {
  Punctures bh;
  bh.mass = p.list("bh_mass", {1.0});
  for (double m : bh.mass)
    if (!std::isfinite(m) || !(m > 0))
      par::abort("bh_mass must be > 0, got " + std::to_string(m));
  auto xyz = p.list("bh_pos", {0, 0, 0});
  if (xyz.size() != 3 * bh.mass.size()) par::abort("bh_pos needs 3 numbers for each mass in bh_mass");
  for (size_t a = 0; a < bh.mass.size(); ++a) bh.pos.push_back({xyz[3 * a], xyz[3 * a + 1], xyz[3 * a + 2]});
  const size_t np = bh.mass.size();
  // Linear momentum (3 numbers per puncture, default at rest).
  auto mom = p.list("bh_momentum", std::vector<double>(3 * np, 0.0));
  if (mom.size() != 3 * np) par::abort("bh_momentum needs 3 numbers for each mass in bh_mass");
  for (size_t a = 0; a < np; ++a) {
    for (int d = 0; d < 3; ++d)
      if (!std::isfinite(mom[3 * a + d]))
        par::abort("bh_momentum must be finite, got " + std::to_string(mom[3 * a + d]));
    bh.momentum.push_back({mom[3 * a], mom[3 * a + 1], mom[3 * a + 2]});
  }
  // Spin angular momentum (3 numbers per puncture, default non-spinning).
  // A puncture with |a| = |S| / M^2 >= 1 has no horizon (extremal Kerr
  // is the |a| = 1 limit), so it is rejected rather than evolved.
  auto spn = p.list("bh_spin", std::vector<double>(3 * np, 0.0));
  if (spn.size() != 3 * np) par::abort("bh_spin needs 3 numbers for each mass in bh_mass");
  for (size_t a = 0; a < np; ++a) {
    for (int d = 0; d < 3; ++d)
      if (!std::isfinite(spn[3 * a + d]))
        par::abort("bh_spin must be finite, got " + std::to_string(spn[3 * a + d]));
    bh.spin.push_back({spn[3 * a], spn[3 * a + 1], spn[3 * a + 2]});
    const double s2 = spn[3 * a] * spn[3 * a] + spn[3 * a + 1] * spn[3 * a + 1] + spn[3 * a + 2] * spn[3 * a + 2];
    const double adim = std::sqrt(s2) / (bh.mass[a] * bh.mass[a]);
    if (!(adim < 1.0))
      par::abort("bh_spin magnitude |S| / M^2 = " + std::to_string(adim) + " for puncture " + std::to_string(a) +
                 " must be < 1 (no horizon at |a| >= 1)");
  }
  return bh;
}

bool bowen_york_active(const Punctures& bh) {
  for (size_t a = 0; a < bh.mass.size(); ++a)
    for (int d = 0; d < 3; ++d)
      if (bh.momentum[a][d] != 0.0 || bh.spin[a][d] != 0.0) return true;
  return false;
}

double psi_bl(const Punctures& bh, double x, double y, double z) {
  double psi = 1.0;
  for (size_t a = 0; a < bh.mass.size(); ++a) {
    const double dx = x - bh.pos[a][0], dy = y - bh.pos[a][1], dz = z - bh.pos[a][2];
    psi += bh.mass[a] / (2.0 * std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  return psi;
}

void bowen_york_atilde(const Punctures& bh, double x, double y, double z, double A[6]) {
  for (int q = 0; q < 6; ++q) A[q] = 0.0;
  // Symmetric pair (i, j), i <= j, in stored order (11, 12, 13, 22, 23, 33).
  const int pi[6] = {0, 0, 0, 1, 1, 2}, pj[6] = {0, 1, 2, 1, 2, 2};
  for (size_t a = 0; a < bh.mass.size(); ++a) {
    const double dx = x - bh.pos[a][0], dy = y - bh.pos[a][1], dz = z - bh.pos[a][2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = std::sqrt(r2);
    const double n[3] = {dx / r, dy / r, dz / r};
    const double* P = bh.momentum[a].data();
    const double* S = bh.spin[a].data();
    const double pn = P[0] * n[0] + P[1] * n[1] + P[2] * n[2];
    // Levi-Civita eps[i][j][k]: eps_012 = +1.
    const int eps[3][3][3] = {{{0, 0, 0}, {0, 0, 1}, {0, -1, 0}},
                              {{0, 0, -1}, {0, 0, 0}, {1, 0, 0}},
                              {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}};
    for (int q = 0; q < 6; ++q) {
      const int i = pi[q], j = pj[q];
      // Momentum term: (3 / 2r^2) [P_i n_j + P_j n_i - (delta_ij - n_i n_j)(P.n)].
      const double del = (i == j) ? 1.0 : 0.0;
      double v = 1.5 / r2 * (P[i] * n[j] + P[j] * n[i] - (del - n[i] * n[j]) * pn);
      // Spin term: (3 / r^3) [eps_ikl S^k n^l n_j + eps_jkl S^k n^l n_i].
      double si = 0, sj = 0;
      for (int k = 0; k < 3; ++k)
        for (int l = 0; l < 3; ++l) {
          si += eps[i][k][l] * S[k] * n[l];
          sj += eps[j][k][l] * S[k] * n[l];
        }
      v += 3.0 / (r * r2) * (si * n[j] + sj * n[i]);
      A[q] += v;
    }
  }
}

double bowen_york_atilde_sq(const Punctures& bh, double x, double y, double z) {
  double A[6];
  bowen_york_atilde(bh, x, y, z, A);
  return A[0] * A[0] + A[3] * A[3] + A[5] * A[5] + 2.0 * (A[1] * A[1] + A[2] * A[2] + A[4] * A[4]);
}

void puncture_point(const Punctures& bh, double x, double y, double z, double* u) {
  const double psi = psi_bl(bh, x, y, z);
  const double A[6] = {0, 0, 0, 0, 0, 0};
  puncture_point_by(bh, psi, A, u);
}

void puncture_point_by(const Punctures& bh, double psi, const double A[6], double* u) {
  (void)bh;  // the mass/position only enter through psi and Atilde
  for (int v = 0; v < NV; ++v) u[v] = 0.0;
  const double psi2 = psi * psi;
  const double psi6 = psi2 * psi2 * psi2;
  u[i_chi] = 1.0 / (psi2 * psi2);
  u[i_gt11] = u[i_gt22] = u[i_gt33] = 1.0;
  // At_ij = psi^-6 Atilde_ij (see the header: chi = psi^-4 times
  // K_ij = psi^-2 Atilde_ij). At vanishes at the puncture itself,
  // as psi^-6 ~ r^6 beats Atilde ~ r^-3 (spin) or r^-2 (momentum).
  for (int q = 0; q < 6; ++q) u[i_At11 + q] = A[q] / psi6;
  u[i_alpha] = 1.0 / psi2;
}

int solve_bowen_york_u(const Block& b, const Punctures& bh, const BowenYorkSolve& cfg, std::vector<double>& u,
                       double& max_residual) {
  if (par::size() != 1)
    par::abort("bowen-york initial data is serial-only in this version: the u-solve has no halo exchange, "
               "so it cannot run with " +
               std::to_string(par::size()) + " ranks; run with 1 rank");
  if (!(cfg.tol > 0) || !std::isfinite(cfg.tol)) par::abort("by_tol must be > 0, got " + std::to_string(cfg.tol));
  if (cfg.max_iter <= 0) par::abort("by_max_iter must be > 0, got " + std::to_string(cfg.max_iter));
  double omega = cfg.omega;
  if (omega == 0.0) {
    const int nmax = std::max(b.n[0], std::max(b.n[1], b.n[2]));
    omega = 2.0 / (1.0 + std::sin(3.141592653589793 / (nmax + 1)));
  }
  if (!(omega > 0) || !(omega < 2.0) || !std::isfinite(omega))
    par::abort("by_omega must be in (0, 2), got " + std::to_string(omega));
  // psi_BL and Atilde^2 at every owned point (the source term is analytic;
  // only u is solved for). Ghost entries are never read: neighbours
  // outside the global box take u = 0 (the Dirichlet condition).
  u.assign(b.npts, 0.0);
  std::vector<double> psibl(b.npts, 1.0), a2(b.npts, 0.0);
  for (int k = NG; k < NG + b.n[2]; ++k)
    for (int j = NG; j < NG + b.n[1]; ++j)
      for (int i = NG; i < NG + b.n[0]; ++i) {
        const size_t p = b.idx(i, j, k);
        const double x = b.x(0, i), y = b.x(1, j), z = b.x(2, k);
        psibl[p] = psi_bl(bh, x, y, z);
        a2[p] = bowen_york_atilde_sq(bh, x, y, z);
      }
  const double ix = 1.0 / (b.dx[0] * b.dx[0]), iy = 1.0 / (b.dx[1] * b.dx[1]), iz = 1.0 / (b.dx[2] * b.dx[2]);
  const double denom = 2.0 * (ix + iy + iz);
  // One red-black SOR sweep. Colour from the global indices, so the
  // ordering is the same whatever the block layout: updates inside a
  // colour are independent, so the sweep is deterministic.
  auto sweep = [&](int colour) {
    double maxcorr = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(max : maxcorr)
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j)
        for (int i = NG; i < NG + b.n[0]; ++i) {
          if ((b.gidx(0, i) + b.gidx(1, j) + b.gidx(2, k)) % 2 != colour) continue;
          const size_t p = b.idx(i, j, k);
          const double ulo = (i > NG) ? u[p - 1] : 0.0;
          const double uhi = (i + 1 < NG + b.n[0]) ? u[p + 1] : 0.0;
          const double vlo = (j > NG) ? u[p - b.s[0]] : 0.0;
          const double vhi = (j + 1 < NG + b.n[1]) ? u[p + b.s[0]] : 0.0;
          const double wlo = (k > NG) ? u[p - b.s[0] * b.s[1]] : 0.0;
          const double whi = (k + 1 < NG + b.n[2]) ? u[p + b.s[0] * b.s[1]] : 0.0;
          // Lagged psi: the source uses u before this point's update.
          const double psi = psibl[p] + u[p];
          const double psi7 = std::pow(psi, -7.0);
          const double unew = (ix * (ulo + uhi) + iy * (vlo + vhi) + iz * (wlo + whi) + 0.125 * psi7 * a2[p]) / denom;
          const double du = omega * (unew - u[p]);
          u[p] += du;
          const double ad = du < 0 ? -du : du;
          if (ad > maxcorr) maxcorr = ad;
        }
    return maxcorr;
  };
  int iter = 0;
  double maxcorr = 0.0;
  for (iter = 1; iter <= cfg.max_iter; ++iter) {
    const double c0 = sweep(0), c1 = sweep(1);
    maxcorr = std::fmax(c0, c1);
    if (maxcorr < cfg.tol) break;
  }
  if (maxcorr >= cfg.tol)
    par::abort("bowen-york u-solve did not converge: max |du| = " + std::to_string(maxcorr) + " after " +
               std::to_string(cfg.max_iter) + " sweeps (tol " + std::to_string(cfg.tol) +
               "); try a larger by_max_iter or a smaller grid");
  // Largest residual of the discrete equation, for the log and the tests.
  max_residual = 0.0;
  for (int k = NG; k < NG + b.n[2]; ++k)
    for (int j = NG; j < NG + b.n[1]; ++j)
      for (int i = NG; i < NG + b.n[0]; ++i) {
        const size_t p = b.idx(i, j, k);
        const double ulo = (i > NG) ? u[p - 1] : 0.0;
        const double uhi = (i + 1 < NG + b.n[0]) ? u[p + 1] : 0.0;
        const double vlo = (j > NG) ? u[p - b.s[0]] : 0.0;
        const double vhi = (j + 1 < NG + b.n[1]) ? u[p + b.s[0]] : 0.0;
        const double wlo = (k > NG) ? u[p - b.s[0] * b.s[1]] : 0.0;
        const double whi = (k + 1 < NG + b.n[2]) ? u[p + b.s[0] * b.s[1]] : 0.0;
        const double lap = ix * (ulo + uhi - 2.0 * u[p]) + iy * (vlo + vhi - 2.0 * u[p]) +
                           iz * (wlo + whi - 2.0 * u[p]);
        const double psi = psibl[p] + u[p];
        const double res = std::fabs(lap + 0.125 * std::pow(psi, -7.0) * a2[p]);
        if (res > max_residual) max_residual = res;
      }
  std::fprintf(stderr, "bowen-york: u-solve converged in %d sweeps (omega %.4f), max |du| = %.3e, max residual = %.3e\n",
               iter, omega, maxcorr, max_residual);
  return iter;
}

}  // namespace bssn
