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

namespace {

// Index of variable v in D2_VARS, or -1 if it needs no second derivatives.
int d2_index(int v) {
  for (int q = 0; q < N_D2; ++q)
    if (D2_VARS[q] == v) return q;
  return -1;
}

// Unscaled first-derivative combination g = f[-2] - 8 f[-1] + 8 f[+1] - f[+2]
// along a line of 7 values (index 3 is the centre). This is the inner
// combination of fd::d11, without the (ih/12) factor.
inline double g_of(const double* line) {
  return line[1] - 8.0 * line[2] + 8.0 * line[4] - line[5];
}

}  // namespace

void rhs_derivs(const Fields& f, fd::idx_t p, const Stencil& s, bool need_ko, double* u, double* d1,
                double* d2, double* adv, double* ko) {
  const fd::idx_t sx = s.st[0], sy = s.st[1], sz = s.st[2];
  const double ihx = s.ih[0], ihy = s.ih[1], ihz = s.ih[2];
  // Pass 1: values only. Advection needs beta = u[beta1..3], so the
  // per-variable derivative pass below cannot start until u is filled.
  for (int v = 0; v < NV; ++v) u[v] = f.var(v)[p];
  const double beta[3] = {u[i_beta1], u[i_beta2], u[i_beta3]};
  const bool moving = beta[0] != 0.0 || beta[1] != 0.0 || beta[2] != 0.0;
  // Pass 2: one variable at a time. Its three centre lines (index 3 is
  // the centre point) live only inside this iteration — 21 doubles, no
  // stored lines array and no patch array. (An earlier version kept all
  // variables' lines in a 4 KB stack array and built 5x5 patch arrays;
  // it was bit-identical but ~1.4-1.6x SLOWER than the original, because
  // the store/load round-trips and the branchy patch fill cost more than
  // the duplicate field loads they saved. See the P3 report.)
  for (int v = 0; v < NV; ++v) {
    const double* fv = f.var(v);
    double xl[7], yl[7], zl[7];
    for (int o = -3; o <= 3; ++o) {
      xl[o + 3] = fv[p + o * sx];
      yl[o + 3] = fv[p + o * sy];
      zl[o + 3] = fv[p + o * sz];
    }
    // First derivatives: exactly fd::d1, from the lines.
    d1[3 * v + 0] = g_of(xl) * (ihx / 12.0);
    d1[3 * v + 1] = g_of(yl) * (ihy / 12.0);
    d1[3 * v + 2] = g_of(zl) * (ihz / 12.0);
    // Kreiss-Oliger dissipation: exactly fd::ko per direction, combined
    // exactly as dissipation() does.
    if (need_ko) {
      const double kox = xl[0] - 6.0 * xl[1] + 15.0 * xl[2] - 20.0 * xl[3] + 15.0 * xl[4] - 6.0 * xl[5] + xl[6];
      const double koy = yl[0] - 6.0 * yl[1] + 15.0 * yl[2] - 20.0 * yl[3] + 15.0 * yl[4] - 6.0 * yl[5] + yl[6];
      const double koz = zl[0] - 6.0 * zl[1] + 15.0 * zl[2] - 20.0 * zl[3] + 15.0 * zl[4] - 6.0 * zl[5] + zl[6];
      double k = s.ko_fac[0] * kox;
      k += s.ko_fac[1] * koy;
      k += s.ko_fac[2] * koz;
      ko[v] = k;
    } else {
      ko[v] = 0.0;
    }
    const int q = d2_index(v);
    if (q >= 0) {
      double* o = d2 + 6 * q;
      // Pure second derivatives: exactly fd::d2, from the lines.
      o[0] = (-xl[1] + 16.0 * xl[2] - 30.0 * xl[3] + 16.0 * xl[4] - xl[5]) * ((ihx * ihx) / 12.0);
      o[3] = (-yl[1] + 16.0 * yl[2] - 30.0 * yl[3] + 16.0 * yl[4] - yl[5]) * ((ihy * ihy) / 12.0);
      o[5] = (-zl[1] + 16.0 * zl[2] - 30.0 * zl[3] + 16.0 * zl[4] - zl[5]) * ((ihz * ihz) / 12.0);
      // Mixed second derivatives: exactly fd::d11. For each mixed pair,
      // the five g() values along the first direction at offsets -2..2
      // in the second direction; the centre one (offset 0) is g_of() of
      // the already-loaded centre line, the other four are computed
      // directly from the field with the same expression. The five are
      // then combined with the same stencil and the same (iha*ihb/144).
      double gx[5], gz[5], gy[5];
      gx[2] = g_of(xl);
      gz[2] = g_of(xl);
      gy[2] = g_of(yl);
      for (int b = -2; b <= 2; ++b) {
        if (b == 0) continue;
        const fd::idx_t qy = p + b * sy, qz = p + b * sz;
        gx[b + 2] = fv[qy - 2 * sx] - 8.0 * fv[qy - sx] + 8.0 * fv[qy + sx] - fv[qy + 2 * sx];
        gz[b + 2] = fv[qz - 2 * sx] - 8.0 * fv[qz - sx] + 8.0 * fv[qz + sx] - fv[qz + 2 * sx];
        gy[b + 2] = fv[qz - 2 * sy] - 8.0 * fv[qz - sy] + 8.0 * fv[qz + sy] - fv[qz + 2 * sy];
      }
      o[1] = (gx[0] - 8.0 * gx[1] + 8.0 * gx[3] - gx[4]) * ((ihx * ihy) / 144.0);
      o[2] = (gz[0] - 8.0 * gz[1] + 8.0 * gz[3] - gz[4]) * ((ihx * ihz) / 144.0);
      o[4] = (gy[0] - 8.0 * gy[1] + 8.0 * gy[3] - gy[4]) * ((ihy * ihz) / 144.0);
    }
    // Advection: exactly fd::up / advection(), from the lines, with the
    // same accumulation order (a = 0, then += per direction).
    double a = 0.0;
    if (moving) {
      const double* ln[3] = {xl, yl, zl};
      for (int d = 0; d < 3; ++d) {
        const double* l = ln[d];
        const double ih = s.ih[d];
        double up;
        if (beta[d] >= 0.0)
          up = (-3.0 * l[2] - 10.0 * l[3] + 18.0 * l[4] - 6.0 * l[5] + l[6]) * (ih / 12.0);
        else
          up = (3.0 * l[4] + 10.0 * l[3] - 18.0 * l[2] + 6.0 * l[1] - l[0]) * (ih / 12.0);
        a += beta[d] * up;
      }
    }
    adv[v] = a;
  }
}

}  // namespace bssn
