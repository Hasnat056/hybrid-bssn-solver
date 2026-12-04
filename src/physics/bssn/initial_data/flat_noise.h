// Flat space, and the small random noise of the Apples with Apples robust
// stability test.
#pragma once
#include <cstdint>

namespace bssn {

// All 24 BSSN variables of flat space with alpha = 1 and zero shift.
void flat_point(double* u);

// Noise in [-1, 1) that depends only on (seed, global point, variable), not
// on the rank layout, so every layout starts from the same data (NFR6).
double noise(uint64_t seed, long long gi, long long gj, long long gk, int v);

}  // namespace bssn
