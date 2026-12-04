#include "physics/bssn/initial_data/flat_noise.h"

#include "physics/bssn/adm.h"

namespace bssn {

void flat_point(double* u) {
  double g[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, K[3][3] = {{0}}, beta[3] = {0, 0, 0};
  adm_to_bssn(g, K, 1.0, beta, u);
}

// A hash (splitmix64 style) of the position, turned into a double.
double noise(uint64_t seed, long long gi, long long gj, long long gk, int v) {
  uint64_t z = seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(gi) * 0xBF58476D1CE4E5B9ull +
               static_cast<uint64_t>(gj) * 0x94D049BB133111EBull + static_cast<uint64_t>(gk) * 0x2545F4914F6CDD1Dull +
               static_cast<uint64_t>(v) * 0x632BE59BD9B4E019ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z = z ^ (z >> 31);
  return 2.0 * (static_cast<double>(z >> 11) * 0x1.0p-53) - 1.0;  // uniform in [-1, 1)
}

}  // namespace bssn
