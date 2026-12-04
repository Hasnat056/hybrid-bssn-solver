#include "physics/bssn/initial_data/pulse.h"

#include <cmath>

#include "physics/bssn/generated/bssn_kernels.h"
#include "physics/bssn/initial_data/flat_noise.h"

namespace bssn {

Pulse read_pulse(const Params& p) {
  Pulse pl;
  pl.amp = p.num("pulse_amp", 1e-3);
  pl.width = p.num("pulse_width", 1.0);
  return pl;
}

void pulse_point(const Pulse& pl, double x, double y, double z, double* u) {
  flat_point(u);
  const double r2 = x * x + y * y + z * z;
  u[i_alpha] = 1.0 + pl.amp * std::exp(-r2 / (pl.width * pl.width));
}

}  // namespace bssn
