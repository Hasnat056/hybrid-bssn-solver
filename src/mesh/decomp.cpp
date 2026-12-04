#include "mesh/decomp.h"

#include <limits>
#include <string>

#include "core/par.h"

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

Decomp make_decomp(const int global_n[3], const bool periodic[3], const int forced_dims[3]) {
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
  return dc;
}

Block make_block(const Decomp& dc, const int global_n[3], const double lo[3], const double hi[3]) {
  Block b;
  for (int d = 0; d < 3; ++d) {
    int N = global_n[d], p = dc.dims[d], c = dc.coords[d];
    int base = N / p, extra = N % p;
    b.gn[d] = N;
    b.n[d] = base + (c < extra ? 1 : 0);
    b.off[d] = c * base + (c < extra ? c : extra);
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
