// Apparent-horizon finder, in code (iteration 3; the Python estimate in
// scripts/horizon.py is the spec this ports, and the README collision
// results are its reference numbers).
//
// What it computes
// ----------------
// For a trial surface given as a level of a scalar f, with outward unit
// normal s^i = gamma^ij d_j f / |d f|_gamma, the expansion of outgoing
// light rays is
//
//   Theta = D_i s^i - K + K_ij s^i s^j,
//
// and the apparent horizon is the outermost surface with Theta = 0
// (trapped inside, Theta < 0; untrapped outside, Theta > 0). Two
// families of trial surfaces are searched, exactly as in horizon.py:
//
//   sphere: f = r, the coordinate distance from a tracked puncture
//           (one search per tracked centre; the single-hole check is
//           that the areal radius R = sqrt(area / 4 pi) is 2M);
//   chi:    f = chi, the BSSN conformal factor (one global search; the
//           level surfaces follow the holes, so one level wraps both
//           holes after they merge and gives the common horizon).
//
// Theta is computed on the grid from the same 4th-order derivatives
// point_derivs provides for the RHS and the constraints (values_and_d1 /
// second_derivs), so no new stencil is introduced. This is a deliberate
// difference from horizon.py, which uses 2nd-order numpy gradients:
// the in-code Theta is the more accurate one, and the 2nd-order Theta
// is computed alongside it only as a discretisation-error proxy (see
// the error bars below). Theta needs only first derivatives of gamma
// and K, plus second derivatives of the level function f: for f = r
// those are analytic, for f = chi they are the second derivatives of
// chi (chi is in D2_VARS, so no new derivative is needed).
//
// How the search works
// ---------------------
// Theta is averaged over thin shells (sphere: shells of width dx/2 in
// r, as in horizon.py; chi: shells of width horizon_chi_width in chi),
// and the outermost shell pair with Theta going from negative to
// positive gives the crossing by linear interpolation. The area of a
// surface is estimated from the shell volume: the physical volume of
// the shell between levels c and c + w is area * w / |d f|_gamma, so
// area = (sum over shell points of sqrt(det gamma) * |d f|_gamma * dV)
// / w, evaluated at the two bracketing shells and interpolated to the
// crossing. R = sqrt(area / 4 pi) and M_irr = R / 2.
//
// Error bars (the point of doing this in code — horizon.py has none)
// -------------------------------------------------------------------
// Three separate components are reported per surface, never collapsed
// into one number without showing the parts:
//   err_r_interp: sigma_Theta / |dTheta/dr| at the crossing, where
//     sigma_Theta is the scatter (standard deviation) of Theta inside
//     the two bracketing shells — how well the crossing is located
//     given the noise in the shell averages.
//   err_r_bin: half the shell/bin width — the crossing is only known
//     to within the shell it was interpolated from.
//   err_r_disc: |r_h(4th-order Theta) - r_h(2nd-order Theta)|, the
//     whole search repeated with 2nd-order derivatives — a proxy for
//     the discretisation error. (If the 2nd-order search finds no
//     crossing, this is set to one bin width, conservatively.)
// err_r is their quadrature sum; err_R = R * err_r / r_h (first-order
// propagation, chi held fixed — see the report) and err_M = err_R / 2.
// For the chi search the same three components are first computed in
// chi and then converted with |dr/dchi| from the bracketing shells.
//
// MPI / plumbing
// --------------
// Like Psi4, the physics never calls MPI: HorizonFinder::partial_bins
// returns this rank's partial bin sums (a fixed-size layout: sphere
// bins per centre, then chi bins, each bin 7 doubles, computed twice —
// once with 4th-order and once with 2nd-order derivatives), the driver
// sums them over ranks (HorizonFile::record, par::sum), and
// horizon_surfaces_from_bins reconstructs the surfaces from the summed
// bins. Every rank therefore computes the same surfaces; only rank 0
// writes horizon.csv. A NaN in Theta does not stop the run: bad points
// (chi <= 0, det(gt) <= 0, non-finite input) are skipped when binning,
// and a surface with no crossing is simply absent from the CSV.
//
// Limitations, stated plainly
// ----------------------------
// - The chi search uses the MEAN of Theta per shell, where horizon.py
//   uses the median (robust to the few noisy points near the
//   punctures). The in-code version does not mask any points — masking
//   the puncture neighbourhood would delete exactly the shells where
//   the crossing lives (for one hole the chi crossing is at r ~ 0.5M,
//   chi ~ 0.06) — and instead reports the per-bin scatter, which feeds
//   err_r_interp, so the user can see whether the mean is trustworthy.
//   The sphere search is likewise unmasked, as in horizon.py.
// - The chi surface is reported as one surface (total area of all its
//   pieces); it is not split into one piece per hole. Per-piece masses
//   are still a job for scripts/horizon.py (surface_masses).
// - Points within 2 stored indices of an outer face are skipped (their
//   derivatives use extrapolated ghosts); the search therefore cannot
//   see a horizon touching the boundary.
#pragma once
#include <string>
#include <vector>

#include "core/params.h"
#include "mesh/grid.h"
#include "physics/bssn/point_derivs.h"
#include "physics/physics.h"

namespace bssn {

// Parameters horizon_enable, horizon_rmax, horizon_chi_max,
// horizon_chi_width, horizon_method.
// horizon_enable = 0 (default) disables the finder entirely: no
// horizon.csv is written and existing runs are bit-identical.
// horizon_enable = 1 enables it at every diagnostic step. Bad values
// abort with a named error, following the P0 parameter-validation
// convention.
struct HorizonConfig {
  bool enabled = false;
  double rmax = 3.0;       // sphere search: largest radius tried
  double chi_max = 0.7;    // chi search: largest chi level tried
  double chi_width = 0.005;  // chi search: shell width in chi
  std::string method = "both";  // "sphere", "chi", or "both"
};

HorizonConfig read_horizon(const Params& p);

// One found apparent-horizon surface.
struct HorizonSurface {
  std::string id;      // "s0", "s1", ... (sphere, per tracked centre) or "chi"
  std::string method;  // "sphere" or "chi"
  double centre[3] = {0.0, 0.0, 0.0};  // sphere: the tracked centre; chi: the origin
  double r_h = 0;      // coordinate radius of the crossing (chi: mean |x| of the shell)
  double R = 0;        // areal radius sqrt(area / 4 pi)
  double area = 0;
  double m_irr = 0;    // irreducible mass R / 2
  double dtheta_dcoord = 0;  // dTheta/dr (sphere) or dTheta/dchi (chi) at the crossing
  double err_r_interp = 0, err_r_bin = 0, err_r_disc = 0;  // the three error components
  double err_r = 0;    // quadrature sum, in coordinate radius
  double err_R = 0, err_M = 0;
  bool found = false;
};

// Fixed bin layout for the partial sums. Each bin holds 7 doubles:
// sum Theta, sum Theta^2, sum chi, sum r, sum sqrt(det g) * |d f|,
// count, (unused, kept for alignment / future use).
// The layout is: sphere searches (one per centre, nb_r bins each),
// then the chi search (nb_c bins). partial_bins() returns twice this
// size: the 4th-order bins followed by the 2nd-order bins.
struct HorizonBinLayout {
  int nb_r = 0;  // sphere bins per centre
  int nb_c = 0;  // chi bins
  size_t per_order = 0;  // doubles per derivative order
};

HorizonBinLayout horizon_bin_layout(const HorizonConfig& cfg, const double dx[3], int ncentres);

// Theta at one grid point, from the BSSN variables and their derivatives
// at that point: u[NV], d1[3*NV], d2[6*N_D2], exactly as values_and_d1 /
// second_derivs fill them (see point_derivs.h). x is the point's
// coordinates, centre the sphere centre (sphere mode) or ignored (chi
// mode). mode 0: f = r about centre; mode 1: f = chi. Returns NaN
// (quietly, no abort) if the point is unusable: chi <= 0, det(gt) <= 0,
// r = 0 (sphere mode), or a non-finite input.
double theta_at_point(const double u[24], const double d1[3 * 24], const double d2[6 * 11], const double x[3],
                      const double centre[3], int mode);

// 2nd-order versions of values_and_d1 / second_derivs, with exactly the
// same output layout, for the discretisation-error proxy: the whole
// horizon search is repeated with these derivatives and the difference
// in r_h is reported as err_r_disc. Only 1 point each side is reached.
void values_and_d1_2nd(const Fields& f, fd::idx_t p, const Stencil& s, double* u, double* d1);
void second_derivs_2nd(const Fields& f, fd::idx_t p, const Stencil& s, double* d2);

// This rank's partial bin sums for the horizon search, in the layout
// above (4th-order bins, then 2nd-order bins). Ghosts of u must be
// filled (the driver calls this from diagnostics(), after a ghost
// fill). centres are the current tracked positions (empty if there are
// none); the sphere search is skipped when there are no centres.
std::vector<double> horizon_partial_bins(const Block& b, const Fields& u, const HorizonConfig& cfg,
                                         const std::vector<Point>& centres);

// Surfaces from summed (over ranks) partial bins. centres are the same
// tracked positions horizon_partial_bins was called with.
std::vector<HorizonSurface> horizon_surfaces_from_bins(const std::vector<double>& summed, const HorizonConfig& cfg,
                                                       const double dx[3], const std::vector<Point>& centres);

}  // namespace bssn
