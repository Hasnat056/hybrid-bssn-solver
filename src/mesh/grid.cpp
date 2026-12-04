#include "mesh/grid.h"

Region owned_region(const Block& b) {
  Region r;
  for (int d = 0; d < 3; ++d) {
    r.lo[d] = NG;
    r.hi[d] = NG + b.n[d];
  }
  return r;
}
