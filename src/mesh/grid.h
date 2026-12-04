// The local block of the global grid that one MPI rank owns, plus its ghost layers.
//
// Indices i, j, k below always include the ghosts: the owned points are
// [NG, NG + n) in each direction, the low ghosts [0, NG) and the high
// ghosts [NG + n, n + 2 NG). Storage is one contiguous array per variable
// ("structure of arrays"), with i the fastest index.
#pragma once
#include <cstddef>
#include <vector>

constexpr int NG = 3;  // ghost width: the widest stencil (upwind, Kreiss-Oliger) reaches 3 points

struct Block {
  int gn[3];      // global number of points per direction
  int n[3];       // owned points per direction on this rank
  int off[3];     // global index of the first owned point
  int s[3];       // stored points per direction (n + 2 NG)
  double lo[3];   // coordinate of global point 0
  double dx[3];   // grid spacing
  size_t npts;    // stored points per variable
  // outer[d][0/1]: the low/high face of this block in direction d is an
  // outer face of the whole grid (no neighbour, not periodic).
  bool outer[3][2] = {{false, false}, {false, false}, {false, false}};

  size_t idx(int i, int j, int k) const {
    return (static_cast<size_t>(k) * s[1] + j) * s[0] + i;
  }
  // Coordinate of stored index i in direction d.
  double x(int d, int i) const { return lo[d] + (off[d] + i - NG) * dx[d]; }
  // Global (no ghost) index of stored index i in direction d.
  long long gidx(int d, int i) const { return off[d] + i - NG; }
  long long owned_points() const { return static_cast<long long>(n[0]) * n[1] * n[2]; }
};

// Half-open box of stored indices [lo, hi) in each direction.
struct Region {
  int lo[3], hi[3];
};
Region owned_region(const Block& b);

// All variables of one state, one after another.
struct Fields {
  int nv = 0;
  size_t npts = 0;
  std::vector<double> data;
  Fields() = default;
  Fields(int nvars, size_t points) : nv(nvars), npts(points), data(static_cast<size_t>(nvars) * points, 0.0) {}
  double* var(int v) { return data.data() + static_cast<size_t>(v) * npts; }
  const double* var(int v) const { return data.data() + static_cast<size_t>(v) * npts; }
  double* ptr() { return data.data(); }
  const double* ptr() const { return data.data(); }
};
