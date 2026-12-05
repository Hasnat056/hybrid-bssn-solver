// Psi4 gravitational-wave extraction (iteration 3, design.md section 11).
//
// What it computes
// ----------------
// At each extraction sphere (radius R about psi4_centre, inside the grid)
// Psi4 is evaluated on the sphere and projected onto spin-weight -2
// spherical harmonics _{-2}Y_lm, l = 2 only:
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
// Limitations, stated plainly
// ----------------------------
// - Only l = 2 modes are implemented (m = -2..2). psi4_lmax > 2 aborts.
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
  int lmax = 2;  // only l = 2 is implemented
};

Psi4Config read_psi4(const Params& p);

// The (l, m) modes extracted, in order: (2,-2), (2,-1), (2,0), (2,1),
// (2,2). lmax must be 2.
std::vector<std::pair<int, int>> psi4_modes(int lmax);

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
  // Gauss-Legendre nodes (cos theta) and weights, NTHETA points.
  std::vector<double> gl_x_, gl_w_;
  int nphi_ = 32;
};

}  // namespace bssn
