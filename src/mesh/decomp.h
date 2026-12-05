// Splitting the global grid into one block per MPI rank (domain decomposition).
#pragma once
#include <vector>

#include "mesh/grid.h"

#ifndef NO_MPI
#include <mpi.h>
#endif

struct Decomp {
  int dims[3] = {1, 1, 1};    // ranks per direction
  int coords[3] = {0, 0, 0};  // this rank's position in the rank layout
  int nbr[3][2];              // neighbour rank on the low/high side, -1 if none
  bool periodic[3] = {true, true, true};
#ifndef NO_MPI
  MPI_Comm comm = MPI_COMM_NULL;  // 3D Cartesian communicator
#endif
  int rank = 0;
  // Weighted split (P3 item 14): owned points and first global index of
  // each slab along each direction, filled by make_decomp when rank
  // weights are given. Empty means "use the equal split" (the old base +
  // (c < extra) rule); make_block uses these when present and falls back
  // to the equal split otherwise, so a hand-built Decomp (as in the unit
  // tests) still works unchanged.
  std::vector<int> slab_n[3];
  std::vector<int> slab_off[3];
};

// Picks the rank layout (or uses forced_dims if all > 0), builds the
// Cartesian communicator and finds the neighbours. rank_weights, when
// non-empty, holds one positive speed factor per rank (in rank order)
// and makes the split weighted instead of equal; see decomp.cpp.
Decomp make_decomp(const int global_n[3], const bool periodic[3], const int forced_dims[3],
                   const std::vector<double>& rank_weights = {});

// Builds this rank's block. Leftover points go to the first ranks.
Block make_block(const Decomp& d, const int global_n[3], const double lo[3], const double hi[3]);
