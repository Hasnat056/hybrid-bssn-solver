#include "halo.h"

#include <algorithm>

#include "par.h"

Halo::Halo(const Block& b, const Decomp& dc, int nvars) : b_(b), dc_(dc), nv_(nvars) {
  size_t m = 0;
  for (int d = 0; d < 3; ++d) m = std::max(m, slab_points(d));
  m *= nv_;
  send_lo_.resize(m);
  send_hi_.resize(m);
  recv_lo_.resize(m);
  recv_hi_.resize(m);
}

size_t Halo::slab_points(int d) const {
  size_t p = NG;
  for (int e = 0; e < 3; ++e)
    if (e != d) p *= b_.s[e];
  return p;
}

// Calls f(field index, slab index) for every point of the slab that starts at
// stored index `start` in direction d and is NG thick, full size in the others.
template <class F>
static void for_slab(const Block& b, int d, int start, F f) {
  int lo[3] = {0, 0, 0}, hi[3] = {b.s[0], b.s[1], b.s[2]};
  lo[d] = start;
  hi[d] = start + NG;
  size_t q = 0;
  for (int k = lo[2]; k < hi[2]; ++k)
    for (int j = lo[1]; j < hi[1]; ++j)
      for (int i = lo[0]; i < hi[0]; ++i) f(b.idx(i, j, k), q++);
}

void Halo::pack(const double* u, int d, int start, double* buf) const {
  size_t m = slab_points(d);
  for (int v = 0; v < nv_; ++v) {
    const double* f = u + v * b_.npts;
    double* o = buf + v * m;
    for_slab(b_, d, start, [&](size_t p, size_t q) { o[q] = f[p]; });
  }
}

void Halo::unpack(double* u, int d, int start, const double* buf) const {
  size_t m = slab_points(d);
  for (int v = 0; v < nv_; ++v) {
    double* f = u + v * b_.npts;
    const double* in = buf + v * m;
    for_slab(b_, d, start, [&](size_t p, size_t q) { f[p] = in[q]; });
  }
}

void Halo::copy_slab(double* u, int d, int from, int to) const {
  int shift = to - from;
  size_t stride = (d == 0) ? 1 : (d == 1) ? b_.s[0] : static_cast<size_t>(b_.s[0]) * b_.s[1];
  for (int v = 0; v < nv_; ++v) {
    double* f = u + v * b_.npts;
    for_slab(b_, d, from, [&](size_t p, size_t) { f[p + shift * static_cast<long long>(stride)] = f[p]; });
  }
}

void Halo::exchange(double* u) {
  double t0 = par::wtime();
  for (int d = 0; d < 3; ++d) {
    int n = b_.n[d];
    int lo_nbr = dc_.nbr[d][0], hi_nbr = dc_.nbr[d][1];
    // Owned slabs that are sent: first NG owned layers and last NG owned layers.
    int own_lo = NG, own_hi = n;
    // Ghost slabs that are filled.
    int ghost_lo = 0, ghost_hi = NG + n;

    if (lo_nbr == dc_.rank && hi_nbr == dc_.rank) {
      // Periodic and not split: wrap around inside this rank.
      copy_slab(u, d, own_hi, ghost_lo);
      copy_slab(u, d, own_lo, ghost_hi);
      continue;
    }
#ifndef NO_MPI
    size_t m = slab_points(d) * nv_;
    MPI_Request req[4];
    int nreq = 0;
    // Tag 2d: data moving towards the low side; 2d+1: towards the high side.
    if (hi_nbr >= 0) MPI_Irecv(recv_hi_.data(), (int)m, MPI_DOUBLE, hi_nbr, 2 * d, dc_.comm, &req[nreq++]);
    if (lo_nbr >= 0) MPI_Irecv(recv_lo_.data(), (int)m, MPI_DOUBLE, lo_nbr, 2 * d + 1, dc_.comm, &req[nreq++]);
    if (lo_nbr >= 0) {
      pack(u, d, own_lo, send_lo_.data());
      MPI_Isend(send_lo_.data(), (int)m, MPI_DOUBLE, lo_nbr, 2 * d, dc_.comm, &req[nreq++]);
      bytes_sent += m * sizeof(double);
    }
    if (hi_nbr >= 0) {
      pack(u, d, own_hi, send_hi_.data());
      MPI_Isend(send_hi_.data(), (int)m, MPI_DOUBLE, hi_nbr, 2 * d + 1, dc_.comm, &req[nreq++]);
      bytes_sent += m * sizeof(double);
    }
    MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
    if (lo_nbr >= 0) unpack(u, d, ghost_lo, recv_lo_.data());
    if (hi_nbr >= 0) unpack(u, d, ghost_hi, recv_hi_.data());
#else
    (void)ghost_lo; (void)ghost_hi; (void)own_lo; (void)own_hi;
#endif
  }
  comm_time += par::wtime() - t0;
}
