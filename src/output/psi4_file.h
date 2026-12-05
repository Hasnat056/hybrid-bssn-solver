// psi4.csv: one row per diagnostic step (rank 0 only), with the global
// (summed over ranks) Psi4 mode values. Unlike NormsFile, a NaN here
// does not stop the run: Psi4 is a diagnostic, not the evolution, and a
// bad sphere value must not kill a run whose constraints are healthy.
// The values are therefore written as they are, NaN included.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

class Psi4File {
 public:
  Psi4File(const std::string& out_dir, const std::vector<std::string>& names);
  ~Psi4File();
  // values: this rank's partial sums, in names order; summed over ranks
  // in place, so after the call every rank holds the global values.
  void record(int step, double t, std::vector<double>& values);

 private:
  FILE* f_ = nullptr;
  std::vector<std::string> names_;
  bool header_done_ = false;
};
