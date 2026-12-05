// What the driver needs from a set of equations. The driver handles the
// grid, MPI, ghosts and time stepping; a Physics only works on one block
// (owned points plus filled ghosts) and never calls MPI. So the same driver
// runs the simple wave equation (for testing) and BSSN.
#pragma once
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "core/params.h"
#include "mesh/grid.h"

using Point = std::array<double, 3>;

// One quantity in norms.csv: this rank's sum of squares, max |value| and
// number of points counted (the driver combines the ranks).
struct NormEntry {
  std::string name;
  double sumsq = 0;
  double maxabs = 0;
  long long count = 0;
};

// Adds value v to entry e.
inline void accumulate(NormEntry& e, double v) {
  e.sumsq += v * v;
  double a = v < 0 ? -v : v;
  if (a > e.maxabs || a != a) e.maxabs = a;  // a != a keeps NaN visible
  ++e.count;
}

// Adds entry part into total (used to combine per-thread or per-plane parts).
inline void combine(NormEntry& total, const NormEntry& part) {
  total.sumsq += part.sumsq;
  if (part.maxabs > total.maxabs || part.maxabs != part.maxabs) total.maxabs = part.maxabs;
  total.count += part.count;
}

// Parameters of the apparent-horizon finder (physics/bssn/horizon.h
// owns the validated copy, HorizonConfig; this is the plain version
// the driver sees, so physics.h stays free of BSSN types).
struct HorizonParams {
  bool enabled = false;
  double rmax = 3.0;         // sphere search: largest radius tried
  double chi_max = 0.7;      // chi search: largest chi level tried
  double chi_width = 0.005;  // chi search: shell width in chi
  std::string method = "both";  // "sphere", "chi", or "both"
};

class Physics {
 public:
  virtual ~Physics() = default;
  virtual std::string name() const = 0;
  virtual std::vector<std::string> var_names() const = 0;
  int nvars() const { return static_cast<int>(var_names().size()); }

  // ---- setup
  // Fill the owned points with the starting values.
  virtual void initial_data(const Block& b, Fields& u) = 0;
  // Called once after the first ghost fill, for starting values that need
  // derivatives. Returns true if u changed (the driver then refills ghosts).
  virtual bool finish_initial_data(const Block&, Fields&) { return false; }

  // ---- time evolution (ghosts of u are filled)
  // Right hand side du/dt on the points of region reg.
  virtual void rhs(const Block& b, const Fields& u, Fields& r, const Region& reg) = 0;
  // Replaces the right hand side on the outer faces of the grid (b.outer).
  // Called after rhs, only when the block has an outer face.
  virtual void outer_rhs(const Block&, const Fields&, Fields&) {}
  // Pointwise fixes after every RK4 stage (e.g. BSSN algebraic constraints).
  virtual void after_update(const Block&, Fields&) {}

  // ---- diagnostics (ghosts of u are filled)
  // This rank's part of the norms at time t. `tracked` are the current
  // positions of the tracked points (empty if there are none).
  virtual std::vector<NormEntry> norms(const Block& b, const Fields& u, double t,
                                       const std::vector<Point>& tracked) = 0;

  // ---- Apparent-horizon finder (BSSN only). Off by default.
  // horizon_params() reports whether it is enabled and its search
  // parameters; horizon_values() returns this rank's partial bin sums
  // (see physics/bssn/horizon.h), in the order horizon_partial_bins()
  // produces them. Ghosts of u are filled. The driver sums them over
  // ranks and rank 0 writes horizon.csv.
  virtual HorizonParams horizon_params() const { return {}; }
  virtual std::vector<double> horizon_values(const Block&, const Fields&, const std::vector<Point>&) const {
    return {};
  }

  // ---- Psi4 extraction (BSSN only). None by default.
  // Names of the Psi4 columns (psi4.csv), in order; empty if disabled.
  virtual std::vector<std::string> psi4_names() const { return {}; }
  // This rank's partial sums of the Psi4 modes at time t, in psi4_names()
  // order (2 values per radius/mode: Re, Im). Ghosts of u are filled.
  // The driver sums them over ranks and rank 0 writes psi4.csv.
  virtual std::vector<double> psi4_values(const Block&, const Fields&, double) const { return {}; }

  // ---- tracked points (punctures). None by default.
  virtual std::vector<Point> tracked_start() const { return {}; }
  // Names of the values probe() returns. The first 3 are the velocity
  // dx/dt, dy/dt, dz/dt of the tracked point.
  virtual std::vector<std::string> probe_names() const { return {}; }
  // Values at point x, which this block owns. Ghosts of u are filled.
  virtual void probe(const Block&, const Fields&, const Point&, double*) const {}
};

std::unique_ptr<Physics> make_wave(const Params& p);
std::unique_ptr<Physics> make_bssn(const Params& p);
