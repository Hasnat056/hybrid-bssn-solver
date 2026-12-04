#include "mesh/halo.h"

#include <algorithm>

#include "core/par.h"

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

// Slab that starts at stored index `start` in direction d and is NG thick,
// full size in the other two directions.
struct Slab {
  int lo[3], hi[3];
  Slab(const Block& b, int d, int start) {
    for (int e = 0; e < 3; ++e) { lo[e] = 0; hi[e] = b.s[e]; }
    lo[d] = start;
    hi[d] = start + NG;
  }
  int len(int e) const { return hi[e] - lo[e]; }
};

// The pack, unpack and copy loops are spread over OpenMP threads by
// (variable, k-plane); every element is written by exactly one thread.
void Halo::pack(const double* u, int d, int start, double* buf) const {
  const Slab sl(b_, d, start);
  const int nk = sl.len(2), nj = sl.len(1), ni = sl.len(0);
#pragma omp parallel for collapse(2) schedule(static)
  for (int v = 0; v < nv_; ++v)
    for (int kk = 0; kk < nk; ++kk) {
      const double* f = u + v * b_.npts;
      double* o = buf + ((static_cast<size_t>(v) * nk + kk) * nj) * ni;
      for (int jj = 0; jj < nj; ++jj) {
        const double* row = f + b_.idx(sl.lo[0], sl.lo[1] + jj, sl.lo[2] + kk);
        for (int ii = 0; ii < ni; ++ii) o[jj * ni + ii] = row[ii];
      }
    }
}

void Halo::unpack(double* u, int d, int start, const double* buf) const {
  const Slab sl(b_, d, start);
  const int nk = sl.len(2), nj = sl.len(1), ni = sl.len(0);
#pragma omp parallel for collapse(2) schedule(static)
  for (int v = 0; v < nv_; ++v)
    for (int kk = 0; kk < nk; ++kk) {
      double* f = u + v * b_.npts;
      const double* in = buf + ((static_cast<size_t>(v) * nk + kk) * nj) * ni;
      for (int jj = 0; jj < nj; ++jj) {
        double* row = f + b_.idx(sl.lo[0], sl.lo[1] + jj, sl.lo[2] + kk);
        for (int ii = 0; ii < ni; ++ii) row[ii] = in[jj * ni + ii];
      }
    }
}

void Halo::copy_slab(double* u, int d, int from, int to) const {
  const Slab sl(b_, d, from);
  const long long stride = (d == 0) ? 1 : (d == 1) ? b_.s[0] : static_cast<long long>(b_.s[0]) * b_.s[1];
  const long long shift = static_cast<long long>(to - from) * stride;
  const int nk = sl.len(2), nj = sl.len(1), ni = sl.len(0);
#pragma omp parallel for collapse(2) schedule(static)
  for (int v = 0; v < nv_; ++v)
    for (int kk = 0; kk < nk; ++kk) {
      double* f = u + v * b_.npts;
      for (int jj = 0; jj < nj; ++jj) {
        double* row = f + b_.idx(sl.lo[0], sl.lo[1] + jj, sl.lo[2] + kk);
        for (int ii = 0; ii < ni; ++ii) row[ii + shift] = row[ii];
      }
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
      double tc = par::wtime();
      copy_slab(u, d, own_hi, ghost_lo);
      copy_slab(u, d, own_lo, ghost_hi);
      copy_time += par::wtime() - tc;
      continue;
    }
#ifndef NO_MPI
    size_t m = slab_points(d) * nv_;
    MPI_Request req[4];
    int nreq = 0;
    // Tag 2d: data moving towards the low side; 2d+1: towards the high side.
    if (hi_nbr >= 0) MPI_Irecv(recv_hi_.data(), (int)m, MPI_DOUBLE, hi_nbr, 2 * d, dc_.comm, &req[nreq++]);
    if (lo_nbr >= 0) MPI_Irecv(recv_lo_.data(), (int)m, MPI_DOUBLE, lo_nbr, 2 * d + 1, dc_.comm, &req[nreq++]);
    double tc = par::wtime();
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
    copy_time += par::wtime() - tc;
    double tw = par::wtime();
    MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
    wait_time += par::wtime() - tw;
    tc = par::wtime();
    if (lo_nbr >= 0) unpack(u, d, ghost_lo, recv_lo_.data());
    if (hi_nbr >= 0) unpack(u, d, ghost_hi, recv_hi_.data());
    copy_time += par::wtime() - tc;
#else
    (void)ghost_lo; (void)ghost_hi; (void)own_lo; (void)own_hi;
#endif
  }
  comm_time += par::wtime() - t0;
}
