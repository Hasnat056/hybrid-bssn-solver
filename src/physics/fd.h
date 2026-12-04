// Fourth-order finite difference stencils (Section 7 of the explainer).
// f is a field, p the index of the centre point, s the stride of the
// direction (1 for x, s[0] for y, s[0]*s[1] for z), and ih = 1/dx.
#pragma once
#include <cstddef>

namespace fd {

using idx_t = std::ptrdiff_t;

// Centred first derivative, reaches 2 points each side.
inline double d1(const double* f, idx_t p, idx_t s, double ih) {
  return (f[p - 2 * s] - 8.0 * f[p - s] + 8.0 * f[p + s] - f[p + 2 * s]) * (ih / 12.0);
}

// Centred second derivative in one direction.
inline double d2(const double* f, idx_t p, idx_t s, double ih2) {
  return (-f[p - 2 * s] + 16.0 * f[p - s] - 30.0 * f[p] + 16.0 * f[p + s] - f[p + 2 * s]) * (ih2 / 12.0);
}

// Mixed second derivative d/da d/db: the centred first derivative applied twice (5x5 points).
inline double d11(const double* f, idx_t p, idx_t sa, idx_t sb, double iha, double ihb) {
  auto g = [&](idx_t q) { return f[q - 2 * sa] - 8.0 * f[q - sa] + 8.0 * f[q + sa] - f[q + 2 * sa]; };
  return (g(p - 2 * sb) - 8.0 * g(p - sb) + 8.0 * g(p + sb) - g(p + 2 * sb)) * (iha * ihb / 144.0);
}

// Upwind first derivative for advection terms beta^d d_d f: leans towards
// the side the grid is moving to. Reaches 3 points on that side, 1 behind.
inline double up(const double* f, idx_t p, idx_t s, double ih, double beta) {
  if (beta >= 0.0)
    return (-3.0 * f[p - s] - 10.0 * f[p] + 18.0 * f[p + s] - 6.0 * f[p + 2 * s] + f[p + 3 * s]) * (ih / 12.0);
  return (3.0 * f[p + s] + 10.0 * f[p] - 18.0 * f[p - s] + 6.0 * f[p - 2 * s] - f[p - 3 * s]) * (ih / 12.0);
}

// Kreiss-Oliger dissipation: the 7-point sixth difference. The caller
// multiplies by sigma / (64 dx). Reaches 3 points each side.
inline double ko(const double* f, idx_t p, idx_t s) {
  return f[p - 3 * s] - 6.0 * f[p - 2 * s] + 15.0 * f[p - s] - 20.0 * f[p] + 15.0 * f[p + s] - 6.0 * f[p + 2 * s] + f[p + 3 * s];
}

}  // namespace fd
