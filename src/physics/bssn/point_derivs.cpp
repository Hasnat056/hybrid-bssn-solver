#include "physics/bssn/point_derivs.h"

namespace bssn {

void values_and_d1(const Fields& f, fd::idx_t p, const Stencil& s, double* u, double* d1) {
  for (int v = 0; v < NV; ++v) {
    const double* fv = f.var(v);
    u[v] = fv[p];
    d1[3 * v + 0] = fd::d1(fv, p, s.st[0], s.ih[0]);
    d1[3 * v + 1] = fd::d1(fv, p, s.st[1], s.ih[1]);
    d1[3 * v + 2] = fd::d1(fv, p, s.st[2], s.ih[2]);
  }
}

void second_derivs(const Fields& f, fd::idx_t p, const Stencil& s, double* d2) {
  for (int q = 0; q < N_D2; ++q) {
    const double* fv = f.var(D2_VARS[q]);
    double* o = d2 + 6 * q;
    o[0] = fd::d2(fv, p, s.st[0], s.ih[0] * s.ih[0]);
    o[1] = fd::d11(fv, p, s.st[0], s.st[1], s.ih[0], s.ih[1]);
    o[2] = fd::d11(fv, p, s.st[0], s.st[2], s.ih[0], s.ih[2]);
    o[3] = fd::d2(fv, p, s.st[1], s.ih[1] * s.ih[1]);
    o[4] = fd::d11(fv, p, s.st[1], s.st[2], s.ih[1], s.ih[2]);
    o[5] = fd::d2(fv, p, s.st[2], s.ih[2] * s.ih[2]);
  }
}

void advection(const Fields& f, fd::idx_t p, const Stencil& s, const double beta[3], double* adv) {
  const bool moving = beta[0] != 0.0 || beta[1] != 0.0 || beta[2] != 0.0;
  for (int v = 0; v < NV; ++v) {
    double a = 0;
    if (moving) {
      const double* fv = f.var(v);
      for (int d = 0; d < 3; ++d) a += beta[d] * fd::up(fv, p, s.st[d], s.ih[d], beta[d]);
    }
    adv[v] = a;
  }
}

double dissipation(const Fields& f, int v, fd::idx_t p, const Stencil& s) {
  const double* fv = f.var(v);
  return s.ko_fac[0] * fd::ko(fv, p, s.st[0]) + s.ko_fac[1] * fd::ko(fv, p, s.st[1]) +
         s.ko_fac[2] * fd::ko(fv, p, s.st[2]);
}

}  // namespace bssn
