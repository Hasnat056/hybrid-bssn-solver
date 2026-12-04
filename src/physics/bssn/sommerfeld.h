// Sommerfeld (radiative) outer boundary (design.md, section 6.3).
// Far away every variable is taken to be an outgoing spherical wave on top
// of its flat space value f0, f = f0 + u(r - t) / r, which gives
//   d_t f = -(x^i / r) d_i f - (f - f0) / r
// This replaces the right hand side on the outermost owned layer of every
// outer face. The derivatives use the centred stencil, which reaches into
// the extrapolated outer ghosts.
#pragma once
#include "mesh/grid.h"

namespace bssn {

void sommerfeld_rhs(const Block& b, const Fields& f, Fields& r);

}  // namespace bssn
