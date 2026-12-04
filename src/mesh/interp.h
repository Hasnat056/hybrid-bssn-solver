// Value of a field at any point (not only at grid points), used to follow
// the punctures. Only the block that owns the point should interpolate;
// owns_point says which one that is, and every point of the grid is owned
// by exactly one block.
#pragma once
#include <cmath>

#include "mesh/grid.h"

// Global index of the grid point at or just below x in direction d.
inline long long cell_below(const Block& b, int d, double x) {
  return static_cast<long long>(std::floor((x - b.lo[d]) / b.dx[d]));
}

inline bool owns_point(const Block& b, const double x[3]) {
  for (int d = 0; d < 3; ++d) {
    long long c = cell_below(b, d, x[d]);
    if (c < b.off[d] || c >= b.off[d] + b.n[d]) return false;
  }
  return true;
}

// 4-point Lagrange interpolation in each direction (4 x 4 x 4 points,
// 4th order). Reads points c-1 .. c+2 around the cell c that holds x, so it
// stays inside the ghost layers. Ghosts of f must be filled.
inline double interpolate(const Block& b, const double* f, const double x[3]) {
  double w[3][4];
  int base[3];
  for (int d = 0; d < 3; ++d) {
    long long c = cell_below(b, d, x[d]);
    double s = (x[d] - b.lo[d]) / b.dx[d] - static_cast<double>(c);  // in [0, 1)
    w[d][0] = -s * (s - 1) * (s - 2) / 6;
    w[d][1] = (s + 1) * (s - 1) * (s - 2) / 2;
    w[d][2] = -(s + 1) * s * (s - 2) / 2;
    w[d][3] = (s + 1) * s * (s - 1) / 6;
    base[d] = static_cast<int>(c - b.off[d]) + NG - 1;  // stored index of point c-1
  }
  double sum = 0;
  for (int c = 0; c < 4; ++c)
    for (int bj = 0; bj < 4; ++bj)
      for (int a = 0; a < 4; ++a)
        sum += w[2][c] * w[1][bj] * w[0][a] * f[b.idx(base[0] + a, base[1] + bj, base[2] + c)];
  return sum;
}
