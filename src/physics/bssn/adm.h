// From the physical (ADM) quantities at one point to the 24 BSSN variables.
#pragma once

namespace bssn {

// g: physical metric, K: extrinsic curvature, alpha: lapse, beta: shift.
// Fills u[0..NV). Gt^i is set to 0: it needs derivatives of the metric and
// is computed later from the whole grid (Bssn::finish_initial_data).
// B^i is set to 0.
void adm_to_bssn(const double g[3][3], const double K[3][3], double alpha, const double beta[3], double* u);

}  // namespace bssn
