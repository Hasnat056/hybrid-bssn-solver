#include "physics/bssn/initial_data/gauge_wave.h"

#include <cmath>

#include "core/par.h"
#include "physics/bssn/adm.h"
#include "physics/bssn/generated/bssn_kernels.h"

namespace bssn {

GaugeWave read_gauge_wave(const Params& p) {
  GaugeWave gw;
  gw.amp = p.num("gw_amp", 0.01);
  gw.d = p.num("gw_d", 1.0);
  // At |gw_amp| >= 1, H = 1 - amp*sin crosses zero and sqrt(H) in
  // gauge_wave_point (and adm_to_bssn) goes NaN; gw_d <= 0 divides by zero.
  if (!std::isfinite(gw.amp) || std::fabs(gw.amp) >= 1)
    par::abort("gw_amp must satisfy |gw_amp| < 1, got " + std::to_string(gw.amp));
  if (!std::isfinite(gw.d) || !(gw.d > 0))
    par::abort("gw_d must be > 0, got " + std::to_string(gw.d));
  auto dir = p.list("gw_dir", {1, 0, 0});
  double len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
  if (!std::isfinite(len) || !(len > 0)) par::abort("gw_dir must be a non-zero vector");
  for (int a = 0; a < 3; ++a) gw.n[a] = dir[a] / len;
  return gw;
}

void gauge_wave_point(const GaugeWave& gw, double x, double y, double z, double t, double* u) {
  double s = gw.n[0] * x + gw.n[1] * y + gw.n[2] * z;
  double ph = 2 * M_PI * (s - t) / gw.d;
  double H = 1 - gw.amp * std::sin(ph);
  double Kss = -M_PI * gw.amp / gw.d * std::cos(ph) / std::sqrt(H);
  double g[3][3], K[3][3];
  for (int a = 0; a < 3; ++a)
    for (int c = 0; c < 3; ++c) {
      g[a][c] = (a == c ? 1.0 : 0.0) + (H - 1) * gw.n[a] * gw.n[c];
      K[a][c] = Kss * gw.n[a] * gw.n[c];
    }
  double beta[3] = {0, 0, 0};
  adm_to_bssn(g, K, std::sqrt(H), beta, u);
  // Gt^i = -d_j gt^ij = (2/3) H^(-5/3) dH/ds n^i
  double dH = -gw.amp * std::cos(ph) * 2 * M_PI / gw.d;
  for (int a = 0; a < 3; ++a) u[i_Gt1 + a] = 2.0 / 3.0 * std::pow(H, -5.0 / 3.0) * dH * gw.n[a];
}

}  // namespace bssn
