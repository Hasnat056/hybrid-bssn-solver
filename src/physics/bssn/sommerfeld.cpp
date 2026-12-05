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
  // P3 item 12: the inverse spacings were recomputed as 1/dx for every
  // variable and direction (72 divisions per point); hoist them here.
  const double ih[3] = {1.0 / b.dx[0], 1.0 / b.dx[1], 1.0 / b.dx[2]};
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
    for (int d = 0; d < 3; ++d) xdf += x[d] * fd::d1(fv, p, st[d], ih[d]);
    r.var(v)[p] = -(xdf + (fv[p] - far_value(v))) / rad;
  }
}

void sommerfeld_rhs(const Block& b, const Fields& f, Fields& r) {
  // P3 item 12: single pass over the outer layer, in one parallel region.
  // The old code looped over the six faces and evaluated every edge point
  // twice and every corner point three times, with a separate parallel
  // region per face. That was harmless for correctness — the Sommerfeld
  // value at a point depends only on its coordinates and the field, not
  // on which face it belongs to, so the repeated writes were identical —
  // but it wasted work. Now each outer-layer point is evaluated once.
  // (A first version of this scanned every owned point and tested it,
  // which cost more than the repeated face evaluations saved; this version
  // tests once per (j, k) row instead: a row whose j and k are both
  // interior can only hold outer points at its two x faces.)
#pragma omp parallel for collapse(2) schedule(static)
  for (int k = NG; k < NG + b.n[2]; ++k)
    for (int j = NG; j < NG + b.n[1]; ++j) {
      const bool row_outer = (b.outer[1][0] && j == NG) || (b.outer[1][1] && j == NG + b.n[1] - 1) ||
                             (b.outer[2][0] && k == NG) || (b.outer[2][1] && k == NG + b.n[2] - 1);
      if (row_outer) {
        // j or k is on an outer face, so every point in the row is.
        for (int i = NG; i < NG + b.n[0]; ++i) sommerfeld_point(b, f, r, i, j, k);
      } else {
        if (b.outer[0][0]) sommerfeld_point(b, f, r, NG, j, k);
        if (b.outer[0][1]) sommerfeld_point(b, f, r, NG + b.n[0] - 1, j, k);
      }
    }
}

}  // namespace bssn
