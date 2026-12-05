#include "physics/bssn/initial_data/puncture.h"

#include <cmath>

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
  return bh;
}

void puncture_point(const Punctures& bh, double x, double y, double z, double* u) {
  double psi = 1.0;
  for (size_t a = 0; a < bh.mass.size(); ++a) {
    const double dx = x - bh.pos[a][0], dy = y - bh.pos[a][1], dz = z - bh.pos[a][2];
    psi += bh.mass[a] / (2.0 * std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  for (int v = 0; v < NV; ++v) u[v] = 0.0;
  const double psi2 = psi * psi;
  u[i_chi] = 1.0 / (psi2 * psi2);
  u[i_gt11] = u[i_gt22] = u[i_gt33] = 1.0;
  u[i_alpha] = 1.0 / psi2;
}

}  // namespace bssn
