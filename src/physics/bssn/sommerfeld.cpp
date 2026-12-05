#include "physics/bssn/sommerfeld.h"

#include <cmath>

#include "physics/bssn/generated/bssn_kernels.h"
#include "physics/fd.h"

namespace bssn {

// Flat space value of variable v.
static double far_value(int v) {
  return (v == i_chi || v == i_alpha || v == i_gt11 || v == i_gt22 || v == i_gt33) ? 1.0 : 0.0;
}

// Sommerfeld right hand side at stored point (i, j, k), all variables.
static void sommerfeld_point(const Block& b, const Fields& f, Fields& r, int i, int j, int k) {
  const fd::idx_t st[3] = {1, b.s[0], static_cast<fd::idx_t>(b.s[0]) * b.s[1]};
  const double x[3] = {b.x(0, i), b.x(1, j), b.x(2, k)};
  const double rad = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
  const fd::idx_t p = b.idx(i, j, k);
  if (!(rad > 1e-12)) {
    // H2, last-resort guard: the Sommerfeld condition divides by r, so a
    // boundary point exactly at the origin would give NaN RHS on the
    // first step. The Simulation constructor already rejects a box with
    // an outer face through the origin, so this should not happen; if it
    // does (e.g. a tracked puncture moved the origin, or a future caller
    // builds a box differently), freeze this single point (RHS 0)
    // instead of poisoning the whole run with NaN.
    for (int v = 0; v < NV; ++v) r.var(v)[p] = 0.0;
    return;
  }
  for (int v = 0; v < NV; ++v) {
    const double* fv = f.var(v);
    double xdf = 0;  // x^i d_i f
    for (int d = 0; d < 3; ++d) xdf += x[d] * fd::d1(fv, p, st[d], 1 / b.dx[d]);
    r.var(v)[p] = -(xdf + (fv[p] - far_value(v))) / rad;
  }
}

void sommerfeld_rhs(const Block& b, const Fields& f, Fields& r) {
  for (int d = 0; d < 3; ++d)
    for (int side = 0; side < 2; ++side) {
      if (!b.outer[d][side]) continue;
      // The face: index d fixed at the first or last owned layer, all owned
      // points in the other two directions. Edge points belong to two faces
      // and simply get the same value twice.
      int lo[3], hi[3];
      for (int e = 0; e < 3; ++e) {
        lo[e] = NG;
        hi[e] = NG + b.n[e];
      }
      lo[d] = side == 0 ? NG : NG + b.n[d] - 1;
      hi[d] = lo[d] + 1;
#pragma omp parallel for collapse(2) schedule(static)
      for (int k = lo[2]; k < hi[2]; ++k)
        for (int j = lo[1]; j < hi[1]; ++j)
          for (int i = lo[0]; i < hi[0]; ++i) sommerfeld_point(b, f, r, i, j, k);
    }
}

}  // namespace bssn
