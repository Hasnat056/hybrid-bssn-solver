// Ghost layers on the outer faces of the whole grid (non-periodic
// directions). The halo exchange cannot fill these because there is no
// neighbour, so they are extrapolated from the points just inside.
//
// This module knows nothing about physics. The outer boundary condition
// itself (Sommerfeld) is applied by the physics to the right hand side.
#pragma once
#include "mesh/grid.h"

// Fills the outer ghosts of nvars variables stored one after another in u.
// Call it after the halo exchange. Directions are done x, then y, then z,
// each over the full stored size of the other two directions, so edge and
// corner ghosts end up right (design.md, section 6.2).
// Rule: quadratic extrapolation, one layer at a time going outward,
//   f[g] = 3 f[g+1] - 3 f[g+2] + f[g+3]   (low side; mirrored on the high side)
void fill_outer_ghosts(const Block& b, double* u, int nvars);
