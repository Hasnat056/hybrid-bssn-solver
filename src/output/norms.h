// Combines the per-rank norm contributions into global norms and writes
// norms.csv (rank 0 only).
#pragma once
#include <cstdio>
#include <string>
#include <vector>

#include "physics/physics.h"

class Diagnostics {
 public:
  Diagnostics(const std::string& out_dir, long long global_points);
  ~Diagnostics();
  // Returns false if any value is NaN or infinite (the same on every rank).
  bool record(int step, double t, const std::vector<NormEntry>& local);
  std::string last_line() const { return last_; }

 private:
  FILE* f_ = nullptr;
  long long npts_;
  bool header_done_ = false;
  std::string last_;
};
