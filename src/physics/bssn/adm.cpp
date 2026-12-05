#include "physics/bssn/adm.h"

#include <cmath>
#include <limits>

#include "physics/bssn/generated/bssn_kernels.h"

namespace bssn {

void adm_to_bssn(const double g[3][3], const double K[3][3], double alpha, const double beta[3], double* u) {
  double det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
               g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
  if (!(det > 0) || !std::isfinite(det)) {
    // Same guard as enforce_algebraic (H1): a non-positive determinant
    // would make the inverse metric and chi infinite or sign-flipped.
    // Poison the whole point to NaN instead, so the run stops on NaN/Inf
    // at the first diagnostics rather than evolving a broken metric.
    for (int v = 0; v < NV; ++v) u[v] = std::numeric_limits<double>::quiet_NaN();
    return;
  }
  double gu[3][3];
  gu[0][0] = (g[1][1] * g[2][2] - g[1][2] * g[2][1]) / det;
  gu[0][1] = gu[1][0] = (g[0][2] * g[2][1] - g[0][1] * g[2][2]) / det;
  gu[0][2] = gu[2][0] = (g[0][1] * g[1][2] - g[0][2] * g[1][1]) / det;
  gu[1][1] = (g[0][0] * g[2][2] - g[0][2] * g[2][0]) / det;
  gu[1][2] = gu[2][1] = (g[0][2] * g[1][0] - g[0][0] * g[1][2]) / det;
  gu[2][2] = (g[0][0] * g[1][1] - g[0][1] * g[1][0]) / det;
  double chi = 1.0 / std::cbrt(det);
  double trK = 0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) trK += gu[a][b] * K[a][b];
  const int pa[6] = {0, 0, 0, 1, 1, 2}, pb[6] = {0, 1, 2, 1, 2, 2};
  u[i_chi] = chi;
  u[i_trK] = trK;
  for (int q = 0; q < 6; ++q) {
    int a = pa[q], b = pb[q];
    u[i_gt11 + q] = chi * g[a][b];
    u[i_At11 + q] = chi * (K[a][b] - g[a][b] * trK / 3.0);
  }
  u[i_Gt1] = u[i_Gt2] = u[i_Gt3] = 0;
  u[i_alpha] = alpha;
  for (int a = 0; a < 3; ++a) {
    u[i_beta1 + a] = beta[a];
    u[i_B1 + a] = 0;
  }
}

}  // namespace bssn
