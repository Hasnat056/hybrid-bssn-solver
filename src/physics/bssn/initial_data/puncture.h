// Brill-Lindquist puncture data, extended to Bowen-York punctures with
// linear momentum and spin (design.md, section 6.1 and the Bowen-York
// section added with this feature).
//
//   psi = psi_BL + u,  psi_BL = 1 + sum_a M_a / (2 |x - c_a|),
//   g_ij = psi^4 delta_ij,  K_ij = psi^-2 Atilde_ij,  trK = 0,
//   alpha = psi^-2 ("pre-collapsed" lapse), beta = B = 0.
//
// Atilde_ij is the Bowen-York conformal extrinsic curvature (Bowen &
// York 1980), summed over punctures:
//   momentum: (3 / 2r^2) [P_i n_j + P_j n_i - (delta_ij - n_i n_j) (P.n)]
//   spin:     (3 / r^3)   [eps_ikl S^k n^l n_j + eps_jkl S^k n^l n_i]
// with n = (x - c_a) / r. Both terms are tracefree (the momentum trace
// is 2(P.n) - (3 - 1)(P.n) = 0; the spin trace is eps contracted with
// the symmetric n_i n_l = 0) and transverse with respect to the flat
// conformal metric, so the momentum constraint is satisfied by
// construction and the Hamiltonian constraint reduces to the elliptic
// equation solved for u (see solve_bowen_york_u).
//
// BSSN variables, from adm.cpp (At_ij = chi (K_ij - g_ij trK / 3),
// chi = det(g)^-1/3) with chi = psi^-4 and trK = 0:
//   chi = psi^-4,  gt = delta,  At_ij = psi^-6 Atilde_ij,  Gt = 0.
// The psi^-6 is the product of chi = psi^-4 and K_ij = psi^-2 Atilde_ij.
// Note the two conventions in the literature: Brandt & Bruegmann (and
// TwoPunctures) write K_ij = psi^-2 Abar_ij with Abar the Bowen-York
// tensor above, which is the convention used here; Baumgarte & Shapiro
// instead define Atilde_ij = psi^-4 A_ij, so their Atilde differs from
// the Bowen-York tensor by psi^-6. Getting this power wrong silently
// produces wrong data, so it is checked in the unit tests against
// adm_to_bssn on the same (g, K).
#pragma once
#include <array>
#include <vector>

#include "core/params.h"
#include "mesh/grid.h"

namespace bssn {

struct Punctures {
  std::vector<double> mass;                   // bh_mass, one per puncture
  std::vector<std::array<double, 3>> pos;     // bh_pos, 3 numbers per puncture
  std::vector<std::array<double, 3>> momentum;  // bh_momentum, 0 by default
  std::vector<std::array<double, 3>> spin;      // bh_spin, 0 by default
};

Punctures read_punctures(const Params& p);

// True if any puncture has nonzero momentum or spin, i.e. the data is
// Bowen-York rather than Brill-Lindquist (K_ij = 0).
bool bowen_york_active(const Punctures& bh);

// Brill-Lindquist conformal factor at (x, y, z).
double psi_bl(const Punctures& bh, double x, double y, double z);

// Bowen-York Atilde_ij at (x, y, z), summed over punctures, in stored
// order (11, 12, 13, 22, 23, 33). Singular at a puncture centre (r = 0);
// the caller must never evaluate it there (the FR6.3 grid-point check
// in Bssn::initial_data guarantees this for grid points).
void bowen_york_atilde(const Punctures& bh, double x, double y, double z, double A[6]);

// Atilde_ij Atilde^ij with the flat conformal metric (indices raised
// with delta): A11^2 + A22^2 + A33^2 + 2 (A12^2 + A13^2 + A23^2).
double bowen_york_atilde_sq(const Punctures& bh, double x, double y, double z);

// All 24 BSSN variables at (x, y, z) for Brill-Lindquist data (P = S = 0).
void puncture_point(const Punctures& bh, double x, double y, double z, double* u);

// All 24 BSSN variables at (x, y, z) for Bowen-York data with the given
// (solved) conformal factor psi and Atilde_ij at the point.
void puncture_point_by(const Punctures& bh, double psi, const double A[6], double* u);

// The puncture-method elliptic solve for u in psi = psi_BL + u
// (Brandt & Bruegmann 1997). With a flat conformal metric the
// Hamiltonian constraint is
//   Delta u + (1/8) psi^-7 Atilde_ij Atilde^ij = 0,
// where the source term is regular at the punctures: psi_BL ~ M / 2r
// there, so psi^-7 Atilde^2 ~ r^7 * r^-4 = r^3 (momentum) or
// r^7 * r^-6 = r (spin), both vanishing at r = 0. That regularity is
// what makes the puncture ansatz work; the singular psi_BL is never
// differentiated. u = 0 is imposed at the outer boundary (Dirichlet).
//
// Red-black SOR with the 2nd-order 7-point Laplacian, run on the owned
// points of this block only; neighbours outside the global box take
// u = 0 (the Dirichlet condition). Serial-only: the solve has no halo
// exchange, so with more than one rank it aborts with a named error
// (see the Bssn constructor). The iteration stops when the largest
// |u_new - u_old| in a sweep is below tol; if max_iter sweeps pass
// without that, it aborts rather than shipping unconverged data.
// On return, u holds the solution on the owned points (ghost entries
// untouched) and max_residual is the largest |Delta u + (1/8) psi^-7
// Atilde^2| of the discrete equation. The number of sweeps is returned.
// The solve summary is printed to stderr for the run log.
struct BowenYorkSolve {
  double tol = 1e-10;
  int max_iter = 20000;
  double omega = 0.0;  // 0: optimal estimate 2 / (1 + sin(pi / (N + 1)))
};
int solve_bowen_york_u(const Block& b, const Punctures& bh, const BowenYorkSolve& cfg, std::vector<double>& u,
                       double& max_residual);

}  // namespace bssn
