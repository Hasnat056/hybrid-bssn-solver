#include "output/norms.h"

#include <cmath>

#include "core/par.h"

Diagnostics::Diagnostics(const std::string& out_dir, long long global_points) : npts_(global_points) {
  if (par::rank() == 0) {
    f_ = std::fopen((out_dir + "/norms.csv").c_str(), "w");
    if (!f_) par::abort("cannot write " + out_dir + "/norms.csv");
  }
}

Diagnostics::~Diagnostics() {
  if (f_) std::fclose(f_);
}

bool Diagnostics::record(int step, double t, const std::vector<NormEntry>& local) {
  bool finite = true;
  std::vector<double> l2(local.size()), mx(local.size());
  for (size_t q = 0; q < local.size(); ++q) {
    // A NaN in any sum or max turns the global value into NaN on every rank,
    // so all ranks see the same answer and stop together.
    double s = par::sum(local[q].sumsq);
    double m = par::max(std::isnan(local[q].maxabs) ? INFINITY : local[q].maxabs);
    l2[q] = std::sqrt(s / static_cast<double>(npts_));
    mx[q] = m;
    if (!std::isfinite(l2[q]) || !std::isfinite(mx[q])) finite = false;
  }
  if (par::rank() == 0) {
    if (!header_done_) {
      std::fprintf(f_, "step,time");
      for (auto& e : local) std::fprintf(f_, ",%s_L2,%s_max", e.name.c_str(), e.name.c_str());
      std::fprintf(f_, "\n");
      header_done_ = true;
    }
    std::fprintf(f_, "%d,%.10e", step, t);
    char buf[64];
    last_ = "step " + std::to_string(step);
    std::snprintf(buf, sizeof buf, " t=%.4f", t);
    last_ += buf;
    for (size_t q = 0; q < local.size(); ++q) {
      std::fprintf(f_, ",%.10e,%.10e", l2[q], mx[q]);
      std::snprintf(buf, sizeof buf, " %s=%.3e", local[q].name.c_str(), l2[q]);
      last_ += buf;
    }
    std::fprintf(f_, "\n");
    std::fflush(f_);
  }
  return finite;
}
