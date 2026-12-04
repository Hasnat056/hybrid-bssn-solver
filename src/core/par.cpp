#include "core/par.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace par {

#ifndef NO_MPI

void init(int* argc, char*** argv) {
  int provided = 0;
  // Only the main thread makes MPI calls, outside OpenMP regions.
  MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided);
}
void finalize() { MPI_Finalize(); }
int rank() { int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }
int size() { int s; MPI_Comm_size(MPI_COMM_WORLD, &s); return s; }
double wtime() { return MPI_Wtime(); }
double sum(double v) { double r; MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); return r; }
double max(double v) { double r; MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD); return r; }
long long sum(long long v) { long long r; MPI_Allreduce(&v, &r, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD); return r; }
void sum(std::vector<double>& v) {
  MPI_Allreduce(MPI_IN_PLACE, v.data(), static_cast<int>(v.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
void bcast(std::string& s) {
  int n = static_cast<int>(s.size());
  MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
  s.resize(n);
  MPI_Bcast(s.data(), n, MPI_CHAR, 0, MPI_COMM_WORLD);
}
std::vector<double> gather(const std::vector<double>& v) {
  int n = static_cast<int>(v.size());
  std::vector<double> out(rank() == 0 ? static_cast<size_t>(n) * size() : 0);
  MPI_Gather(v.data(), n, MPI_DOUBLE, out.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  return out;
}
void barrier() { MPI_Barrier(MPI_COMM_WORLD); }
void abort(const std::string& msg) {
  std::fprintf(stderr, "[rank %d] error: %s\n", rank(), msg.c_str());
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::exit(1);
}

#else  // serial build

void init(int*, char***) {}
void finalize() {}
int rank() { return 0; }
int size() { return 1; }
double wtime() {
  using clk = std::chrono::steady_clock;
  static const auto t0 = clk::now();
  return std::chrono::duration<double>(clk::now() - t0).count();
}
double sum(double v) { return v; }
double max(double v) { return v; }
long long sum(long long v) { return v; }
void sum(std::vector<double>&) {}
void bcast(std::string&) {}
std::vector<double> gather(const std::vector<double>& v) { return v; }
void barrier() {}
void abort(const std::string& msg) {
  std::fprintf(stderr, "error: %s\n", msg.c_str());
  std::exit(1);
}

#endif

int num_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

}  // namespace par
