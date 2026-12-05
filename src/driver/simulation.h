// One simulation run, in five stages:
//   1. setup        read parameters, build the rank layout and this rank's block
//   2. initial data each rank fills its own block (physics.initial_data)
//   3. time loop    RK4; ghosts are filled before every stage
//   4. diagnostics  norms and tracked points every diag_every steps
//   5. output       field files, norms.csv, timings.csv, log.txt
// The simulation owns the grid, the fields and the helpers, and moves data
// between them. It never looks inside the physics variables.
#pragma once
#include <memory>
#include <string>

#include "core/params.h"
#include "core/timer.h"
#include "driver/tracker.h"
#include "mesh/decomp.h"
#include "mesh/halo.h"
#include "output/horizon_file.h"
#include "output/norms.h"
#include "output/psi4_file.h"
#include "output/run_log.h"
#include "physics/physics.h"
#include "time/rk4.h"

class Simulation {
 public:
  explicit Simulation(const Params& prm);  // stage 1
  // Stages 2 to 5. Returns 0, or 2 if the run stopped on NaN/Inf.
  int run();

 private:
  void fill_ghosts(Fields& u);                 // halo exchange, then outer ghosts
  void eval(Fields& state, Fields& k);         // k = du/dt (for RK4)
  bool diagnostics(int step, double t);        // false on NaN/Inf
  void output(int step, double t);             // field files

  Params prm_;
  std::string out_dir_;
  std::unique_ptr<Physics> phys_;
  Decomp dc_;
  Block b_;
  Region own_;
  Fields u_;
  std::unique_ptr<Halo> halo_;
  std::unique_ptr<RK4> rk4_;
  std::unique_ptr<RunLog> log_;
  std::unique_ptr<Tracker> tracker_;
  std::unique_ptr<NormsFile> norms_;
  std::unique_ptr<Psi4File> psi4_;        // null when the physics has no Psi4
  std::unique_ptr<HorizonFile> horizon_;  // null when the horizon finder is off

  double dt_ = 0;
  int nsteps_ = 0, diag_every_ = 10, out_every_ = 0;
  bool write_fields_ = true;
  std::vector<int> out_which_;  // variables to save (empty: all)
  bool out_single_ = false;     // save as floats
  bool has_outer_ = false;  // this block touches an outer face of the grid

  double t_start_ = 0;
  Timer t_rhs_, t_bc_, t_diag_, t_io_;
};
