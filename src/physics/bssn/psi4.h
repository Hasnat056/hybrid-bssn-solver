// Psi4 gravitational-wave extraction (iteration 3, design.md section 11;
// extended to l = 2..psi4_lmax in the Psi4 extension, 2026-12-05).
//
// What it computes
// ----------------
// At each extraction sphere (radius R about psi4_centre, inside the grid)
// Psi4 is evaluated on the sphere and projected onto spin-weight -2
// spherical harmonics _{-2}Y_lm, l = 2..psi4_lmax (2..4):
//
//   Psi4_lm(t) = int Psi4(t, theta, phi) * conj(_{-2}Y_lm(theta, phi)) dOmega
//
// Psi4 at a point is the Weyl scalar
//
//   Psi4 = (E_ij - i B_ij) * conj(m)^i * conj(m)^j
//
// where E_ij and B_ij are the electric and magnetic parts of the Weyl
// tensor of the spatial slice, and m = (e_theta + i e_phi) / sqrt(2) is
// built from a triad (e_r, e_theta, e_phi) orthonormal with respect to
// the physical metric gamma_ij. The ADM variables are reconstructed from
// the BSSN variables (see psi4.cpp for the reconstruction and for the
// E/B formulas):
//
//   gamma_ij = gt_ij / chi
//   K_ij     = At_ij / chi + gamma_ij * trK / 3
//
// Convention (fixed here, so the user verifying this can check the sign):
// with the tetrad above, an outgoing plane wave travelling in the +x
// direction with strain h_+ - i h_x satisfies Psi4 = d^2/dt^2 (h_+ - i h_x).
// That is the convention in which double time integration of Psi4 gives
// the strain directly (up to integration constants); see the derivation
// in psi4.cpp and in the Psi4 report. The gauge wave and flat space are
// null tests of this convention: both have Psi4 = 0 analytically, so a
// wrong sign would not show up there, but the linearised plane wave in
// tests/unit_tests.cpp checks the sign and the factor.
//
// How it is evaluated
// --------------------
// Psi4 is first computed on every owned grid point (psi4_at_point, from
// the same 4th-order derivatives point_derivs provides for the RHS and
// the constraints, so no new stencil is introduced), stored in a
// temporary 2-component field (Re, Im), and then interpolated (the same
// 4th-order Lagrange interpolation as the tracker) to Gauss-Legendre x
// uniform-phi sample points on each sphere. Each rank contributes the
// samples it owns; the driver sums the partial integrals over ranks
// (par::sum) and rank 0 writes psi4.csv.
//
// Spin-weight -2 harmonics
// -------------------------
// The harmonics are evaluated from the Wigner small-d matrix (see
// psi4.cpp): _{-2}Y_lm = sqrt((2l+1)/4pi) d^l_{m,2}(theta) e^{i m phi},
// with the phase convention fixed by the l = 2 closed forms below, which
// the general formula reproduces term by term. For l = 2 the extractor
// still calls those closed forms directly, so l = 2 results are
// bit-identical to the pre-extension code; l >= 3 uses the general
// Wigner-d sum. The sphere quadrature scales with lmax (see the
// extractor): N_theta = 4*lmax + 8 Gauss-Legendre nodes and
// N_phi = 8*lmax + 16 uniform phi points, which is 16 x 32 at lmax = 2
// (unchanged) and 24 x 48 at lmax = 4. The exactness thresholds are
// N_theta >= lmax + 1 (a Gauss-Legendre rule with N nodes integrates
// polynomials in cos theta up to degree 2N - 1 exactly, and the
// harmonic products have degree at most 2*lmax) and
// N_phi >= 2*lmax + 1 (the trapezoidal rule on a periodic function
// integrates Fourier modes up to |m| = 2*lmax exactly when
// N_phi > 2*lmax); the chosen numbers exceed both with margin.
//
// Limitations, stated plainly
// ----------------------------
// - Modes above lmax = 4 are not implemented (psi4_lmax must be 2..4).
// - The extraction spheres must fit inside the grid (r < distance from
//   the centre to the nearest outer face, minus a few grid spacings for
//   the interpolation stencil). For params/head_on.par the box is
//   [-8, 8]^3, so r = 4, 5, 6 are near-zone radii, not the wave zone;
//   do not quote amplitudes at these radii as asymptotic waveforms.
// - The tetrad is built from coordinate spheres about psi4_centre, not
//   from a horizon-adapted frame; for the head-on collision the centre
//   is the origin (the midpoint of the two punctures).
#pragma once
#include <complex>
#include <string>
#include <utility>
#include <vector>

#include "core/params.h"
#include "mesh/grid.h"

namespace bssn {

// Parameters psi4_enable, psi4_centre, psi4_radii, psi4_lmax.
// psi4_enable = 0 (default) disables extraction entirely: no psi4.csv
// is written and existing runs are bit-identical. psi4_enable = 1
// enables it for every diagnostic step. Bad values abort with a named
// error, following the P0 parameter-validation convention.
struct Psi4Config {
  bool enabled = false;
  double centre[3] = {0.0, 0.0, 0.0};
  std::vector<double> radii = {5.0};
  int lmax = 2;  // modes l = 2..lmax, lmax must be 2..4
};

Psi4Config read_psi4(const Params& p);

// The (l, m) modes extracted, in order: l ascending, m ascending within
// each l, i.e. (2,-2)..(2,2), (3,-3)..(3,3), (4,-4)..(4,4) at lmax = 4.
// lmax must be 2..4. At lmax = 2 this is exactly the old list.
std::vector<std::pair<int, int>> psi4_modes(int lmax);

// conj(_{-2}Y_lm(theta, phi)), for 2 <= l <= 4, |m| <= l, from the
// Wigner small-d sum (see psi4.cpp). For l = 2 this calls the closed
// forms used since the first Psi4 implementation, so l = 2 values are
// bit-identical to before. Exposed for the unit tests.
std::complex<double> conj_spin_weighted_harmonic(int l, int m, double ct, double st, double phi);

// Column names of psi4.csv (after step, time), two per (radius, mode):
// psi4_r5.00_l2m0_re, psi4_r5.00_l2m0_im, ...
std::vector<std::string> psi4_column_names(const Psi4Config& cfg);

// Psi4 at one grid point, from the BSSN variables and their derivatives
// at that point: u[NV], d1[3*NV], d2[6*N_D2], exactly as values_and_d1 /
// second_derivs fill them (see point_derivs.h). x is the point's
// coordinates, centre the extraction centre. Returns NaN (quietly, no
// abort) if the point is unusable: chi <= 0, det(gt) <= 0, r = 0, or a
// non-finite input. The caller only interpolates this field at sphere
// points, which are far from any puncture, so a NaN inside the masked
// sphere does not reach the output.
std::complex<double> psi4_at_point(const double u[24], const double d1[3 * 24], const double d2[6 * 11],
                                   const double x[3], const double centre[3]);

// Null tetrad at a point, orthonormal with respect to the physical metric
// g (gamma_ij). er, et, ep are the (outward radial, theta, phi) unit
// vectors; m_re, m_im are the real and imaginary parts of
// m = (e_theta + i e_phi) / sqrt(2). Exposed for the unit tests.
void null_tetrad(const double g[3][3], const double x[3], const double centre[3], double er[3], double et[3],
                 double ep[3], double m_re[3], double m_im[3]);

// Extraction on the spheres of cfg, on this rank's block. Ghosts of u
// must be filled (the driver calls this from diagnostics(), after a
// ghost fill). Returns this rank's partial sums of Re/Im Psi4_lm, in
// psi4_column_names() order (2 values per radius/mode); the caller sums
// them over ranks with par::sum. Aborts (named error) if a sphere does
// not fit inside the global grid.
class Psi4Extractor {
 public:
  explicit Psi4Extractor(const Psi4Config& cfg);
  bool enabled() const { return cfg_.enabled; }
  const Psi4Config& config() const { return cfg_; }
  std::vector<std::string> column_names() const { return psi4_column_names(cfg_); }
  std::vector<double> extract(const Block& b, const Fields& u) const;

 private:
  Psi4Config cfg_;
  // Gauss-Legendre nodes (cos theta) and weights, N_theta points, and
  // N_phi uniform phi points. Both scale with lmax (see the header
  // comment); at lmax = 2 they are 16 and 32, as before.
  std::vector<double> gl_x_, gl_w_;
  int nphi_ = 32;
};

}  // namespace bssn
