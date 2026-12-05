// Everything the BSSN kernels need from the neighbours of one grid point:
// values, first and second derivatives, upwind advection terms and
// Kreiss-Oliger dissipation. This is the only place where BSSN reads the
// finite difference stencils (physics/fd.h), so the right hand side, the
// constraints and the initial data all use exactly the same numbers.
#pragma once
#include "mesh/grid.h"
#include "physics/bssn/generated/bssn_kernels.h"
#include "physics/fd.h"

namespace bssn {

// Strides and inverse spacings of one block.
struct Stencil {
  fd::idx_t st[3];   // index step in x, y, z
  double ih[3];      // 1 / dx
  double ko_fac[3];  // sigma / (64 dx), Kreiss-Oliger factor
  Stencil(const Block& b, double sigma) {
    st[0] = 1;
    st[1] = b.s[0];
    st[2] = static_cast<fd::idx_t>(b.s[0]) * b.s[1];
    for (int d = 0; d < 3; ++d) {
      ih[d] = 1 / b.dx[d];
      ko_fac[d] = sigma / 64 * ih[d];
    }
  }
};

// u[v] = value, d1[3 v + a] = d_a of variable v, for all NV variables.
void values_and_d1(const Fields& f, fd::idx_t p, const Stencil& s, double* u, double* d1);

// d2[6 q + m] = second derivative m (xx, xy, xz, yy, yz, zz) of variable
// D2_VARS[q], for the N_D2 variables that need them.
void second_derivs(const Fields& f, fd::idx_t p, const Stencil& s, double* d2);

// adv[v] = beta^a d_a (variable v), with upwind stencils. All zero when
// beta = 0.
void advection(const Fields& f, fd::idx_t p, const Stencil& s, const double beta[3], double* adv);

// Kreiss-Oliger dissipation term of variable v at p.
double dissipation(const Fields& f, int v, fd::idx_t p, const Stencil& s);

// Fused, row-at-a-time derivative evaluation for rhs() (P3, item 11).
// Fills u, d1, d2, adv and ko (the dissipation sum, ko_fac-weighted, or 0
// when need_ko is false) in a single pass over the field, one variable at
// a time: each variable's three centre lines are loaded once into small
// local buffers and every derivative of that variable is evaluated from
// those buffers. The arithmetic of each derivative is exactly the
// arithmetic of fd::d1/d2/d11/up/ko, in the same order with the same
// coefficients, so the results are bit-identical to calling
// values_and_d1 + second_derivs + advection + dissipation separately —
// the only change is where the input values come from, and the buffers
// hold exact copies of the field values. In particular the mixed second
// derivative is built from the unscaled first-derivative combination
// g = f[-2] - 8 f[-1] + 8 f[+1] - f[+2] at the neighbouring points,
// exactly as fd::d11 does, and then combined with the same (iha*ihb/144)
// factor; it is NOT computed by applying a scaled d1 twice, which would
// round differently. The old per-derivative functions are kept unchanged
// for the diagnostics / initial-data callers.
void rhs_derivs(const Fields& f, fd::idx_t p, const Stencil& s, bool need_ko, double* u, double* d1,
                double* d2, double* adv, double* ko);

}  // namespace bssn
