// What the driver needs from a set of equations. The driver handles the
// grid, MPI, ghosts and time stepping; a Physics only works on one block.
// This keeps the physics code free of MPI, so the same driver runs the
// simple wave equation (for testing) and BSSN.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "mesh/grid.h"
#include "core/params.h"

// One quantity in the norms output: sum of squares and max |value| over
// this rank's owned points (the driver combines ranks).
struct NormEntry {
  std::string name;
  double sumsq = 0;
  double maxabs = 0;
};

class Physics {
 public:
  virtual ~Physics() = default;
  virtual std::string name() const = 0;
  virtual std::vector<std::string> var_names() const = 0;
  int nvars() const { return static_cast<int>(var_names().size()); }

  // Fill the owned points with the starting values.
  virtual void initial_data(const Block& b, Fields& u) = 0;
  // Called once after the first ghost fill, for initial values that need
  // derivatives. Returns true if u changed (the driver then refills ghosts).
  virtual bool finish_initial_data(const Block&, Fields&) { return false; }
  // Right hand side du/dt on the points of region reg. Ghosts of u are filled.
  virtual void rhs(const Block& b, const Fields& u, Fields& r, const Region& reg) = 0;
  // Pointwise fixes after every RK4 stage (e.g. BSSN algebraic constraints).
  virtual void after_update(const Block&, Fields&) {}
  // Local norm contributions at time t. Ghosts of u are filled.
  virtual std::vector<NormEntry> diagnostics(const Block& b, const Fields& u, double t) = 0;
};

std::unique_ptr<Physics> make_wave(const Params& p);
std::unique_ptr<Physics> make_bssn(const Params& p);

// Helper for diagnostics loops: adds value v to entry e.
inline void accumulate(NormEntry& e, double v) {
  e.sumsq += v * v;
  double a = v < 0 ? -v : v;
  if (a > e.maxabs || a != a) e.maxabs = a;  // a != a keeps NaN visible
}
