#include "driver/simulation.h"

#include <cmath>
#include <cstdio>

#include "core/par.h"
#include "mesh/boundary.h"
#include "output/fields_io.h"

// ---- 1. setup ----
Simulation::Simulation(const Params& prm) : prm_(prm) {
  t_start_ = par::wtime();
  out_dir_ = prm_.str("out_dir", "runs/out");
  if (par::rank() == 0) make_dir(out_dir_);
  par::barrier();

  auto nlist = prm_.list("n", {32, 32, 32});
  auto lo = prm_.list("lower", {0, 0, 0});
  auto hi = prm_.list("upper", {1, 1, 1});
  auto per = prm_.list("periodic", {1, 1, 1});
  auto fdims = prm_.list("dims", {0, 0, 0});
  if (nlist.size() != 3 || lo.size() != 3 || hi.size() != 3 || per.size() != 3 || fdims.size() != 3)
    par::abort("n, lower, upper, periodic and dims need 3 values each (quote them on the command line: n=\"32 32 32\")");
  int gn[3], forced[3];
  double lo3[3], hi3[3];
  bool periodic[3];
  for (int d = 0; d < 3; ++d) {
    gn[d] = static_cast<int>(nlist[d]);
    forced[d] = static_cast<int>(fdims[d]);
    lo3[d] = lo[d];
    hi3[d] = hi[d];
    periodic[d] = per[d] != 0;
  }

  const std::string pname = prm_.str("physics", "wave");
  if (pname == "wave") phys_ = make_wave(prm_);
  else if (pname == "bssn") phys_ = make_bssn(prm_);
  else par::abort("unknown physics: " + pname);

  dc_ = make_decomp(gn, periodic, forced);
  b_ = make_block(dc_, gn, lo3, hi3);
  own_ = owned_region(b_);
  for (int d = 0; d < 3; ++d) has_outer_ = has_outer_ || b_.outer[d][0] || b_.outer[d][1];
  const int nv = phys_->nvars();
  u_ = Fields(nv, b_.npts);
  halo_ = std::make_unique<Halo>(b_, dc_, nv);
  rk4_ = std::make_unique<RK4>(nv, b_.npts);
  log_ = std::make_unique<RunLog>(out_dir_);
  tracker_ = std::make_unique<Tracker>(*phys_);
  norms_ = std::make_unique<NormsFile>(out_dir_, tracker_->column_names());

  // Time step from the CFL rule. Run length: `steps` if given (handy for
  // timing runs), otherwise t_end, with dt adjusted to end exactly there.
  const double dxmin = std::fmin(b_.dx[0], std::fmin(b_.dx[1], b_.dx[2]));
  dt_ = prm_.num("cfl", 0.25) * dxmin;
  nsteps_ = prm_.integer("steps", 0);
  if (!prm_.has("steps") && prm_.has("t_end")) {
    const double t_end = prm_.num("t_end", 1.0);
    nsteps_ = static_cast<int>(std::ceil(t_end / dt_ - 1e-9));
    dt_ = t_end / nsteps_;
  }
  diag_every_ = prm_.integer("diag_every", 10);
  out_every_ = prm_.integer("out_every", 0);  // 0: final state only
  write_fields_ = prm_.integer("write_fields", 1) != 0;
  // out_vars = alpha chi ...: save only these variables (default: all).
  // out_single = 1: save them as floats. Both are for movies of big grids.
  {
    const auto names = phys_->var_names();
    std::string list = prm_.str("out_vars", ""), name;
    for (size_t i = 0; i <= list.size(); ++i) {
      if (i < list.size() && list[i] != ' ' && list[i] != ',') { name += list[i]; continue; }
      if (name.empty()) continue;
      int found = -1;
      for (size_t v = 0; v < names.size(); ++v) if (names[v] == name) found = static_cast<int>(v);
      if (found < 0) par::abort("out_vars: unknown variable " + name);
      out_which_.push_back(found);
      name.clear();
    }
  }
  out_single_ = prm_.integer("out_single", 0) != 0;

  char buf[256];
  std::snprintf(buf, sizeof buf, "physics %s, %d ranks x %d threads", pname.c_str(), par::size(), par::num_threads());
  log_->line(buf);
  std::snprintf(buf, sizeof buf, "grid %d x %d x %d, rank layout %d x %d x %d, dx %.6g, dt %.6g, steps %d", gn[0], gn[1],
                gn[2], dc_.dims[0], dc_.dims[1], dc_.dims[2], dxmin, dt_, nsteps_);
  log_->line(buf);
  std::string dump = prm_.dump();
  if (!dump.empty() && dump.back() == '\n') dump.pop_back();
  log_->file_only("parameters:\n" + dump);
}

void Simulation::fill_ghosts(Fields& u) {
  halo_->exchange(u.ptr());
  if (has_outer_) {
    t_bc_.start();
    fill_outer_ghosts(b_, u.ptr(), u.nv);
    t_bc_.stop();
  }
}

void Simulation::eval(Fields& state, Fields& k) {
  fill_ghosts(state);
  t_rhs_.start();
  phys_->rhs(b_, state, k, own_);
  t_rhs_.stop();
  if (has_outer_) {
    t_bc_.start();
    phys_->outer_rhs(b_, state, k);
    t_bc_.stop();
  }
}

bool Simulation::diagnostics(int step, double t) {
  t_diag_.start();
  fill_ghosts(u_);  // derivative-based diagnostics need the ghosts of the current state
  if (step == 0 && !tracker_->empty()) tracker_->update(*phys_, b_, u_, 0.0);  // first measurement
  const bool ok = norms_->record(step, t, phys_->norms(b_, u_, t, tracker_->positions()), tracker_->column_values());
  t_diag_.stop();
  log_->line(norms_->last_line());
  return ok;
}

void Simulation::output(int step, double t) {
  if (!write_fields_) return;
  t_io_.start();
  write_fields(out_dir_, step, t, b_, u_, phys_->var_names(), out_which_, out_single_);
  t_io_.stop();
}

// ---- 2. to 5. ----
int Simulation::run() {
  // 2. initial data
  phys_->initial_data(b_, u_);
  fill_ghosts(u_);
  if (phys_->finish_initial_data(b_, u_)) fill_ghosts(u_);

  // 3. and 4. time loop with diagnostics
  double t = 0;
  bool ok = diagnostics(0, t);
  if (out_every_ > 0) output(0, t);
  par::barrier();

  const double loop_start = par::wtime();
  const double halo0 = halo_->total.total, wait0 = halo_->wait.total, copy0 = halo_->copy.total;
  auto eval = [this](Fields& state, Fields& k) { this->eval(state, k); };
  auto after = [this](Fields& state) { phys_->after_update(b_, state); };
  int step = 0;
  for (step = 1; step <= nsteps_ && ok; ++step) {
    rk4_->step(u_, dt_, eval, after);
    t = step * dt_;
    if (!tracker_->empty()) {
      t_diag_.start();
      fill_ghosts(u_);
      tracker_->update(*phys_, b_, u_, dt_);
      t_diag_.stop();
    }
    if (step % diag_every_ == 0 || step == nsteps_) ok = diagnostics(step, t);
    if (out_every_ > 0 && step % out_every_ == 0 && step != nsteps_) output(step, t);
  }
  --step;
  const double loop_time = par::wtime() - loop_start;
  if (!ok) log_->line("stopped: NaN or Inf found at step " + std::to_string(step));

  // 5. output
  output(step, t);
  RunTimes rt;
  rt.steps = step;
  rt.loop = loop_time;
  rt.rhs = t_rhs_.total;
  rt.halo = halo_->total.total - halo0;
  rt.halo_wait = halo_->wait.total - wait0;
  rt.halo_copy = halo_->copy.total - copy0;
  rt.bc = t_bc_.total;
  rt.update = rk4_->update.total;
  rt.diag = t_diag_.total;
  rt.io = t_io_.total;
  rt.bytes_sent = static_cast<double>(halo_->bytes_sent);
  rt.owned_points = static_cast<double>(b_.owned_points());
  log_->timings(rt, par::wtime() - t_start_);
  return ok ? 0 : 2;
}
