// Flat space with a small Gaussian bump in the lapse, centred at the origin:
//   alpha = 1 + A exp(-r^2 / w^2)
// The bump starts gauge waves that travel out through the outer boundary,
// which is how the Sommerfeld condition is tested (AC7).
#pragma once
#include "core/params.h"

namespace bssn {

struct Pulse {
  double amp = 1e-3;   // pulse_amp
  double width = 1.0;  // pulse_width
};

Pulse read_pulse(const Params& p);

// All 24 BSSN variables at (x, y, z).
void pulse_point(const Pulse& pl, double x, double y, double z, double* u);

}  // namespace bssn
