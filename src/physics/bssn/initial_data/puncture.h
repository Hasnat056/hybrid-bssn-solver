// Brill-Lindquist puncture data: one or more black holes at rest
// (design.md, section 6.1).
//   psi = 1 + sum_a M_a / (2 |x - c_a|),  g_ij = psi^4 delta_ij,  K_ij = 0
// in BSSN variables: chi = psi^-4, gt = delta, At = 0, K = 0, Gt = 0.
// Starting gauge: alpha = psi^-2 ("pre-collapsed" lapse), beta = B = 0.
#pragma once
#include <array>
#include <vector>

#include "core/params.h"

namespace bssn {

struct Punctures {
  std::vector<double> mass;                  // bh_mass, one per puncture
  std::vector<std::array<double, 3>> pos;    // bh_pos, 3 numbers per puncture
};

Punctures read_punctures(const Params& p);

// All 24 BSSN variables at (x, y, z).
void puncture_point(const Punctures& bh, double x, double y, double z, double* u);

}  // namespace bssn
