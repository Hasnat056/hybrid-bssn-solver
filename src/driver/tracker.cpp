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
  // H4 (second half): if no block owns a point — the puncture has left
  // the box, or sits exactly on the global upper face — the old code
  // silently left the probe values at 0 and the point frozen in the CSV
  // (p0_alpha = 0). Abort instead, naming the point.
  {
    std::vector<double> owned(pos_.size(), 0.0);
    for (size_t q = 0; q < pos_.size(); ++q)
      if (owns_point(b, pos_[q].data())) owned[q] = 1.0;
    par::sum(owned);  // 1 on every rank iff some rank owns the point
    for (size_t q = 0; q < pos_.size(); ++q)
      if (owned[q] == 0.0)
        par::abort("tracked point " + std::to_string(q) + " at (" + std::to_string(pos_[q][0]) + ", " +
                   std::to_string(pos_[q][1]) + ", " + std::to_string(pos_[q][2]) +
                   ") has no owning block (it left the box, or sits on the global upper face)");
  }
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
    // H4 (first half): the old code reported measured_at_, the position
    // *before* the move, under the new time, so every norms.csv row
    // paired time t_s with the position at t_{s-1} (about a 0.01 M lag
    // for the head-on collision). Report the post-move position pos_
    // instead. The probe values (alpha, chi, ...) are still the ones
    // measured at measured_at_, the pre-move position — see tracker.h.
    for (int d = 0; d < 3; ++d) c.push_back(pos_[q][d]);
    for (size_t k = 3; k < nv; ++k) c.push_back(values_[q * nv + k]);
  }
  return c;
}
