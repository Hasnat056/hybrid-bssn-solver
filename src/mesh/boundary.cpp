#include "mesh/boundary.h"

// Fills ghost layer g in direction d. `step` points inward: +1 on the low
// side, -1 on the high side. The work-sharing loop runs inside the single
// parallel region opened by fill_outer_ghosts (P3 item 12); called
// outside a parallel region it simply runs serially, so the serial build
// is unchanged.
static void extrapolate_layer(const Block& b, double* u, int nvars, int d, int g, int step) {
  const long long stride[3] = {1, b.s[0], static_cast<long long>(b.s[0]) * b.s[1]};
  const long long s = stride[d] * step;
  int lo[3] = {0, 0, 0}, hi[3] = {b.s[0], b.s[1], b.s[2]};
  lo[d] = g;
  hi[d] = g + 1;
#pragma omp for collapse(2) schedule(static)
  for (int v = 0; v < nvars; ++v)
    for (int k = lo[2]; k < hi[2]; ++k) {
      double* f = u + v * b.npts;
      for (int j = lo[1]; j < hi[1]; ++j)
        for (int i = lo[0]; i < hi[0]; ++i) {
          const size_t p = b.idx(i, j, k);
          f[p] = 3.0 * f[p + s] - 3.0 * f[p + 2 * s] + f[p + 3 * s];
        }
    }
}

void fill_outer_ghosts(const Block& b, double* u, int nvars) {
  // P3 item 12: the old code launched a separate parallel region per
  // layer (18 launches per fill). One region for the whole fill, with an
  // implicit barrier after each layer — the barrier is what keeps the
  // layer order (adjacent to the owned block first, then outward), so
  // every point still sees exactly the same source values and the result
  // is bit-identical. (A fused-column version, one thread owning whole
  // columns along d, was tried and discarded: its per-point index
  // arithmetic cost more than the launches saved in the serial build.)
#pragma omp parallel
  {
    for (int d = 0; d < 3; ++d) {
      if (b.outer[d][0])
        for (int g = NG - 1; g >= 0; --g) extrapolate_layer(b, u, nvars, d, g, +1);
      if (b.outer[d][1])
        for (int g = NG + b.n[d]; g < b.n[d] + 2 * NG; ++g) extrapolate_layer(b, u, nvars, d, g, -1);
    }
  }
}
