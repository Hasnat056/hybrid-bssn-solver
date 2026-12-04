// Thin wrapper around the few MPI calls the solver needs.
// When built with -DNO_MPI (the serial baseline) every call becomes a
// single-process version, so the rest of the code does not need #ifdefs.
#pragma once
#include <string>
#include <vector>

#ifndef NO_MPI
#include <mpi.h>
#endif

namespace par {

void init(int* argc, char*** argv);
void finalize();
int rank();
int size();
int num_threads();          // OpenMP threads per process (1 in the serial build)
double wtime();             // wall clock time in seconds

double sum(double v);       // global sum over all ranks
double max(double v);       // global maximum over all ranks
long long sum(long long v);
void sum(std::vector<double>& v);   // element-wise global sum, in place
void bcast(std::string& s); // from rank 0 to everyone
std::vector<double> gather(const std::vector<double>& v); // concatenated on rank 0
void barrier();
[[noreturn]] void abort(const std::string& msg);

}  // namespace par
