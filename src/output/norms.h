// norms.csv: combines every rank's norm parts into global norms and writes
// one row per diagnostic step (rank 0 only). Also tells every rank, in the
// same way, whether any value has become NaN or infinite.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

#include "physics/physics.h"

class NormsFile {
 public:
  // extra_names: extra columns written after the norms (tracked points).
  NormsFile(const std::string& out_dir, const std::vector<std::string>& extra_names);
  ~NormsFile();
  // local: this rank's norm parts. extra: values that are already the same
  // on every rank. Returns false if any norm is NaN or infinite; every rank
  // gets the same answer, so all of them can stop at the same step.
  bool record(int step, double t, const std::vector<NormEntry>& local, const std::vector<double>& extra);
  // Short summary of the last row, for the log.
  const std::string& last_line() const { return last_; }

 private:
  FILE* f_ = nullptr;
  std::vector<std::string> extra_names_;
  bool header_done_ = false;
  std::string last_;
};
