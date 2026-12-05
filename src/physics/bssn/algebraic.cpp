#include "physics/bssn/algebraic.h"

#include <cmath>
#include <cstdio>
#include <limits>

#include "physics/bssn/generated/bssn_kernels.h"

namespace bssn {

void enforce_algebraic(const Block& b, Fields& f, double chi_floor) {
  double* g[6];
  double* A[6];
  for (int q = 0; q < 6; ++q) {
    g[q] = f.var(i_gt11 + q);
    A[q] = f.var(i_At11 + q);
  }
  double* chi = f.var(i_chi);
  // First bad point found, for the error message (recorded once, under a
  // critical section, so a bad evolution does not flood the log).
  bool bad_det = false;
  double bad_det_value = 0, bad_xyz[3] = {0, 0, 0};
#pragma omp parallel for collapse(2) schedule(static)
  for (int k = NG; k < NG + b.n[2]; ++k)
    for (int j = NG; j < NG + b.n[1]; ++j)
      for (int i = NG; i < NG + b.n[0]; ++i) {
        size_t p = b.idx(i, j, k);
        double xx = g[0][p], xy = g[1][p], xz = g[2][p], yy = g[3][p], yz = g[4][p], zz = g[5][p];
        // det(gt) = 1: scale gt by det^(-1/3)
        double det = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
        if (!(det > 0) || !std::isfinite(det)) {
          // H1: a non-positive determinant is a non-positive-definite
          // metric. The old code rescaled by cbrt(det) anyway: det < 0
          // flipped the sign of the whole metric, silently, instead of
          // producing a NaN the stop-on-NaN check would catch. Poison
          // this point to NaN instead, so diagnostics stop the run (exit
          // 2) at the next diagnostic step, and remember where it was.
#pragma omp critical
          if (!bad_det) {
            bad_det = true;
            bad_det_value = det;
            bad_xyz[0] = b.x(0, i);
            bad_xyz[1] = b.x(1, j);
            bad_xyz[2] = b.x(2, k);
          }
          const double nan = std::numeric_limits<double>::quiet_NaN();
          g[0][p] = g[1][p] = g[2][p] = g[3][p] = g[4][p] = g[5][p] = nan;
          A[0][p] = A[1][p] = A[2][p] = A[3][p] = A[4][p] = A[5][p] = nan;
          chi[p] = nan;
          continue;
        }
        double s = 1.0 / std::cbrt(det);
        xx *= s; xy *= s; xz *= s; yy *= s; yz *= s; zz *= s;
        g[0][p] = xx; g[1][p] = xy; g[2][p] = xz; g[3][p] = yy; g[4][p] = yz; g[5][p] = zz;
        // trace-free At: the inverse of a unit-determinant metric is its adjugate
        double uxx = yy * zz - yz * yz, uxy = xz * yz - xy * zz, uxz = xy * yz - xz * yy;
        double uyy = xx * zz - xz * xz, uyz = xy * xz - xx * yz, uzz = xx * yy - xy * xy;
        double tr = uxx * A[0][p] + uyy * A[3][p] + uzz * A[5][p] + 2 * (uxy * A[1][p] + uxz * A[2][p] + uyz * A[4][p]);
        A[0][p] -= xx * tr / 3; A[1][p] -= xy * tr / 3; A[2][p] -= xz * tr / 3;
        A[3][p] -= yy * tr / 3; A[4][p] -= yz * tr / 3; A[5][p] -= zz * tr / 3;
        // chi floor
        if (chi[p] < chi_floor) chi[p] = chi_floor;
      }
  if (bad_det)
    std::fprintf(stderr, "error: det(gt) = %.6g (not > 0) at (%g, %g, %g); point poisoned to NaN so the run stops on NaN/Inf\n",
                 bad_det_value, bad_xyz[0], bad_xyz[1], bad_xyz[2]);
}

}  // namespace bssn
