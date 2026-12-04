#include "driver/tracker.h"

#include <algorithm>

#include "core/par.h"
#include "mesh/interp.h"

Tracker::Tracker(const Physics& phys) : names_(phys.probe_names()), pos_(phys.tracked_start()) {
  if (!pos_.empty() && names_.size() < 3) par::abort("probe_names() must start with the 3 velocity components");
  measured_at_ = pos_;
  values_.assign(pos_.size() * names_.size(), 0.0);
}

void Tracker::update(const Physics& phys, const Block& b, const Fields& u, double dt) {
  const size_t nv = names_.size();
  std::fill(values_.begin(), values_.end(), 0.0);
  for (size_t q = 0; q < pos_.size(); ++q)
    if (owns_point(b, pos_[q].data())) phys.probe(b, u, pos_[q], &values_[q * nv]);
  par::sum(values_);  // only the owner added non-zero values
  measured_at_ = pos_;
  for (size_t q = 0; q < pos_.size(); ++q)
    for (int d = 0; d < 3; ++d) pos_[q][d] += dt * values_[q * nv + d];
}

std::vector<std::string> Tracker::column_names() const {
  std::vector<std::string> c;
  for (size_t q = 0; q < pos_.size(); ++q) {
    const std::string p = "p" + std::to_string(q) + "_";
    c.push_back(p + "x");
    c.push_back(p + "y");
    c.push_back(p + "z");
    for (size_t k = 3; k < names_.size(); ++k) c.push_back(p + names_[k]);
  }
  return c;
}

std::vector<double> Tracker::column_values() const {
  std::vector<double> c;
  const size_t nv = names_.size();
  for (size_t q = 0; q < pos_.size(); ++q) {
    for (int d = 0; d < 3; ++d) c.push_back(measured_at_[q][d]);
    for (size_t k = 3; k < nv; ++k) c.push_back(values_[q * nv + k]);
  }
  return c;
}
