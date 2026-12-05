#include "mesh/decomp.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "core/par.h"

// Splits N points over p slabs with shares proportional to slab_w, by
// largest remainder: each slab gets floor(ideal) points, then the
// leftover points (fewer than p, since each fractional part is < 1) go
// one each to the slabs with the largest fractional remainders (ties go
// to the lower slab index, so the split is deterministic). A slab that
// ends up with fewer than NG points aborts — a very slow rank cannot be
// given a block too thin for the 3-point ghost layer, and silently
// clamping it to NG would take points from another rank without saying so.
static void weighted_split(int N, const std::vector<double>& slab_w, int d, std::vector<int>& sn,
                           std::vector<int>& so) {
  const int p = static_cast<int>(slab_w.size());
  double total = 0.0;
  for (double w : slab_w) total += w;
  std::vector<int> n(p, 0);
  std::vector<double> frac(p, 0.0);
  int used = 0;
  for (int c = 0; c < p; ++c) {
    const double ideal = static_cast<double>(N) * slab_w[c] / total;
    n[c] = static_cast<int>(std::floor(ideal));
    frac[c] = ideal - n[c];
    used += n[c];
  }
  std::vector<int> order(p);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&frac](int a, int b) {
    if (frac[a] != frac[b]) return frac[a] > frac[b];
    return a < b;
  });
  for (int k = 0; k < N - used; ++k) n[order[k]] += 1;
  for (int c = 0; c < p; ++c)
    if (n[c] < NG)
      par::abort("rank_weights give slab " + std::to_string(c) + " in direction " + std::to_string(d) + " only " +
                 std::to_string(n[c]) + " points, fewer than the " + std::to_string(NG) +
                 " needed for the ghost layer; use more even weights or fewer ranks in that direction");
  sn = n;
  so.resize(p);
  so[0] = 0;
  for (int c = 1; c < p; ++c) so[c] = so[c - 1] + n[c - 1];
}

// Chooses px * py * pz = P that keeps at least NG owned points per rank in
// every direction and makes the total ghost surface as small as possible.
// (MPI_Dims_create does not know the grid shape, so it can pick a split
// that leaves too few points in a thin direction.)
static void choose_dims(int P, const int n[3], int dims[3]) {
  double best = std::numeric_limits<double>::max();
  bool found = false;
  for (int px = 1; px <= P; ++px) {
    if (P % px) continue;
    for (int py = 1; py <= P / px; ++py) {
      if ((P / px) % py) continue;
      int pz = P / px / py;
      int p[3] = {px, py, pz};
      bool ok = true;
      double bx[3];
      for (int d = 0; d < 3; ++d) {
        if (n[d] / p[d] < NG) ok = false;
        bx[d] = static_cast<double>(n[d]) / p[d];
      }
      if (!ok) continue;
      // Face area sent per rank, counting only directions that are split.
      double cost = 0;
      if (px > 1) cost += 2 * bx[1] * bx[2];
      if (py > 1) cost += 2 * bx[0] * bx[2];
      if (pz > 1) cost += 2 * bx[0] * bx[1];
      if (cost < best - 1e-9) {
        best = cost;
        dims[0] = px; dims[1] = py; dims[2] = pz;
        found = true;
      }
    }
  }
  if (!found) par::abort("grid is too small for " + std::to_string(P) + " ranks (need at least 3 points per rank per direction)");
}

Decomp make_decomp(const int global_n[3], const bool periodic[3], const int forced_dims[3],
                   const std::vector<double>& rank_weights) {
  Decomp dc;
  int P = par::size();
  dc.rank = par::rank();
  for (int d = 0; d < 3; ++d) dc.periodic[d] = periodic[d];

  if (forced_dims[0] > 0 && forced_dims[1] > 0 && forced_dims[2] > 0) {
    if (forced_dims[0] * forced_dims[1] * forced_dims[2] != P)
      par::abort("dims does not multiply to the number of ranks");
    for (int d = 0; d < 3; ++d) dc.dims[d] = forced_dims[d];
  } else {
    choose_dims(P, global_n, dc.dims);
  }
  for (int d = 0; d < 3; ++d)
    if (global_n[d] / dc.dims[d] < NG) par::abort("fewer than 3 owned points per rank in some direction");

#ifndef NO_MPI
  int periods[3] = {periodic[0], periodic[1], periodic[2]};
  // reorder = 0 keeps rank numbers equal to MPI_COMM_WORLD ranks.
  MPI_Cart_create(MPI_COMM_WORLD, 3, dc.dims, periods, 0, &dc.comm);
  MPI_Comm_rank(dc.comm, &dc.rank);
  MPI_Cart_coords(dc.comm, dc.rank, 3, dc.coords);
  for (int d = 0; d < 3; ++d) {
    int lo, hi;
    MPI_Cart_shift(dc.comm, d, 1, &lo, &hi);
    dc.nbr[d][0] = (lo == MPI_PROC_NULL) ? -1 : lo;
    dc.nbr[d][1] = (hi == MPI_PROC_NULL) ? -1 : hi;
  }
#else
  for (int d = 0; d < 3; ++d) {
    dc.nbr[d][0] = periodic[d] ? 0 : -1;
    dc.nbr[d][1] = periodic[d] ? 0 : -1;
  }
#endif
  // Weighted split (P3 item 14). The grid is Cartesian, so a direction is
  // split into slabs, not per-rank blocks: a slab's share of the points
  // in direction d is proportional to the summed speed of all ranks in
  // that slab (all ranks whose coordinate in direction d is the slab's).
  // A rank's block is the intersection of its three slabs, so its total
  // points are the product of its slab shares — exactly its weight share
  // when the split is one-dimensional (the common two-laptop case), and
  // an approximation to it for a 2D/3D split. The rank for a coordinate
  // triple comes from MPI_Cart_rank, so no assumption is made about how
  // coordinates map to ranks; in serial there is only rank 0.
  if (!rank_weights.empty()) {
    if (static_cast<int>(rank_weights.size()) != P)
      par::abort("rank_weights needs one value per rank (got " + std::to_string(rank_weights.size()) + ", have " +
                 std::to_string(P) + " ranks)");
    for (int d = 0; d < 3; ++d) {
      std::vector<double> slab_w(dc.dims[d], 0.0);
      for (int c0 = 0; c0 < dc.dims[0]; ++c0)
        for (int c1 = 0; c1 < dc.dims[1]; ++c1)
          for (int c2 = 0; c2 < dc.dims[2]; ++c2) {
            const int cc[3] = {c0, c1, c2};
            int r = 0;
#ifndef NO_MPI
            MPI_Cart_rank(dc.comm, cc, &r);
#endif
            slab_w[cc[d]] += rank_weights[r];
          }
      weighted_split(global_n[d], slab_w, d, dc.slab_n[d], dc.slab_off[d]);
    }
  }
  return dc;
}

Block make_block(const Decomp& dc, const int global_n[3], const double lo[3], const double hi[3]) {
  Block b;
  for (int d = 0; d < 3; ++d) {
    int N = global_n[d], p = dc.dims[d], c = dc.coords[d];
    b.gn[d] = N;
    if (!dc.slab_n[d].empty() && static_cast<int>(dc.slab_n[d].size()) == p) {
      // Weighted split (P3 item 14): slab sizes/offsets from make_decomp.
      b.n[d] = dc.slab_n[d][c];
      b.off[d] = dc.slab_off[d][c];
    } else {
      // Equal split, unchanged: leftover points go to the first ranks.
      int base = N / p, extra = N % p;
      b.n[d] = base + (c < extra ? 1 : 0);
      b.off[d] = c * base + (c < extra ? c : extra);
    }
    b.s[d] = b.n[d] + 2 * NG;
    b.lo[d] = lo[d];
    // Periodic: N points cover [lo, hi) and point N is point 0 again.
    // Otherwise the N points include both ends.
    b.dx[d] = dc.periodic[d] ? (hi[d] - lo[d]) / N : (hi[d] - lo[d]) / (N - 1);
    b.outer[d][0] = (dc.nbr[d][0] < 0);
    b.outer[d][1] = (dc.nbr[d][1] < 0);
  }
  b.npts = static_cast<size_t>(b.s[0]) * b.s[1] * b.s[2];
  return b;
}
