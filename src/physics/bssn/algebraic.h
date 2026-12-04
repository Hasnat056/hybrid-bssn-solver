// Algebraic conditions of BSSN, put back after every RK4 stage because
// rounding and truncation slowly break them:
//   det(gt) = 1,  trace of At (with gt) = 0,  chi >= chi_floor.
#pragma once
#include "mesh/grid.h"

namespace bssn {

void enforce_algebraic(const Block& b, Fields& f, double chi_floor);

}  // namespace bssn
