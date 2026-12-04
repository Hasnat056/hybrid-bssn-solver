// Ghost layer (halo) exchange.
//
// Directions are done one after another: x, then y, then z. Each round
// sends whole slabs, including the ghost layers filled in earlier rounds,
// so edge and corner ghosts arrive without extra messages (6 messages per
// rank in total). When the neighbour is this same rank (a periodic
// direction that is not split), the slab is copied directly in memory.
#pragma once
#include <vector>

#include "core/timer.h"
#include "mesh/decomp.h"
#include "mesh/grid.h"

class Halo {
 public:
  Halo(const Block& b, const Decomp& dc, int nvars);
  // Fills the ghost layers of all nvars variables stored one after another in u.
  void exchange(double* u);
  Timer total;  // time spent in exchange() so far (all of the below)
  Timer wait;   // ... of which waiting in MPI_Waitall (transfer + waiting for slower ranks)
  Timer copy;   // ... of which packing, unpacking and local periodic copies
  long long bytes_sent = 0;

 private:
  void pack(const double* u, int d, int start, double* buf) const;
  void unpack(double* u, int d, int start, const double* buf) const;
  void copy_slab(double* u, int d, int from, int to) const;
  size_t slab_points(int d) const;

  Block b_;
  Decomp dc_;
  int nv_;
  std::vector<double> send_lo_, send_hi_, recv_lo_, recv_hi_;
};
