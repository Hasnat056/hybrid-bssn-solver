// horizon.csv: one row per found apparent-horizon surface, per
// diagnostic step (rank 0 only). Unlike NormsFile, a NaN here does not
// stop the run: the horizon is a diagnostic, not the evolution. A
// surface with no Theta = 0 crossing is simply absent (no row), and a
// step with no surface at all writes no rows — the run log says
// "horizon: none" for that step instead.
// The values are this rank's partial bin sums, in the layout of
// physics/bssn/horizon.h; they are summed over ranks here (par::sum),
// exactly like Psi4File does for Psi4, and the surfaces are then
// reconstructed from the summed bins.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

#include "physics/bssn/horizon.h"
#include "physics/physics.h"

class HorizonFile {
 public:
  HorizonFile(const std::string& out_dir, const HorizonParams& params, const double dx[3]);
  ~HorizonFile();
  // values: this rank's partial bins, in horizon_partial_bins() order;
  // summed over ranks in place, so after the call every rank holds the
  // global bins. centres: the current tracked positions (same ones
  // horizon_values was called with). Returns the number of surfaces
  // found at this step.
  int record(int step, double t, std::vector<double>& values, const std::vector<Point>& centres);
  const std::vector<bssn::HorizonSurface>& last_surfaces() const { return last_; }

 private:
  FILE* f_ = nullptr;
  bssn::HorizonConfig cfg_;
  double dx_[3];
  bool header_done_ = false;
  std::vector<bssn::HorizonSurface> last_;
};
