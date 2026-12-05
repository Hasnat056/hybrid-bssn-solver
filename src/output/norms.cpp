#include "output/norms.h"

#include <cmath>

#include "core/par.h"

NormsFile::NormsFile(const std::string& out_dir, const std::vector<std::string>& extra_names)
    : extra_names_(extra_names) {
  if (par::rank() == 0) {
    f_ = std::fopen((out_dir + "/norms.csv").c_str(), "w");
    if (!f_) par::abort("cannot write " + out_dir + "/norms.csv");
  }
}

NormsFile::~NormsFile() {
  if (f_) std::fclose(f_);
}

bool NormsFile::record(int step, double t, const std::vector<NormEntry>& local, const std::vector<double>& extra) {
  bool finite = true;
  std::vector<double> l2(local.size()), mx(local.size());
  for (size_t q = 0; q < local.size(); ++q) {
    // A NaN in any sum or max turns the global value into NaN on every rank,
    // so all ranks see the same answer and stop together.
    double s = par::sum(local[q].sumsq);
    double m = par::max(std::isnan(local[q].maxabs) ? INFINITY : local[q].maxabs);
    long long n = par::sum(local[q].count);
    l2[q] = n > 0 ? std::sqrt(s / static_cast<double>(n)) : 0.0;
    mx[q] = m;
    if (!std::isfinite(l2[q]) || !std::isfinite(mx[q])) finite = false;
  }
  // H3: the probe/extra columns (tracked-point positions, p0_alpha,
  // p0_chi, ...) used to be written without any finiteness check, so a
  // NaN lapse at a puncture with finite constraints elsewhere ran to
  // completion. The extras are already the same on every rank (they come
  // from a global sum in the tracker), so a plain local check is enough
  // and every rank still gets the same answer.
  for (size_t q = 0; q < extra.size(); ++q)
    if (!std::isfinite(extra[q])) finite = false;
  if (par::rank() == 0) {
    if (!header_done_) {
      std::fprintf(f_, "step,time");
      for (auto& e : local) std::fprintf(f_, ",%s_L2,%s_max", e.name.c_str(), e.name.c_str());
      for (auto& name : extra_names_) std::fprintf(f_, ",%s", name.c_str());
      std::fprintf(f_, "\n");
      header_done_ = true;
    }
    char buf[64];
    std::fprintf(f_, "%d,%.10e", step, t);
    std::snprintf(buf, sizeof buf, "step %d t=%.4f", step, t);
    last_ = buf;
    for (size_t q = 0; q < local.size(); ++q) {
      std::fprintf(f_, ",%.10e,%.10e", l2[q], mx[q]);
      std::snprintf(buf, sizeof buf, " %s=%.3e", local[q].name.c_str(), l2[q]);
      last_ += buf;
    }
    for (size_t q = 0; q < extra.size(); ++q) {
      std::fprintf(f_, ",%.10e", extra[q]);
      std::snprintf(buf, sizeof buf, " %s=%.4g", extra_names_[q].c_str(), extra[q]);
      last_ += buf;
    }
    std::fprintf(f_, "\n");
    std::fflush(f_);
  }
  return finite;
}
