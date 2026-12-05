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
  // P3 item 14: per-rank speed factors for a weighted decomposition, one
  // value per rank in rank order, e.g. rank_weights="1.9 1" for a 1.9x
  // faster rank 0. Absent means the equal split. The values are relative
  // speeds, not absolute timings — measure them on the actual machines
  // (e.g. a short single-rank timing run) and do not hard-code one pair
  // of laptops' ratio into the program.
  std::vector<double> weights;
  if (prm_.has("rank_weights")) {
    weights = prm_.list("rank_weights", {});
    if (static_cast<int>(weights.size()) != par::size())
      par::abort("rank_weights needs one value per rank (got " + std::to_string(weights.size()) + ", have " +
                 std::to_string(par::size()) + " ranks)");
    for (size_t r = 0; r < weights.size(); ++r)
      if (!std::isfinite(weights[r]) || !(weights[r] > 0))
        par::abort("rank_weights must be > 0 and finite, got " + std::to_string(weights[r]) + " for rank " +
                   std::to_string(r));
  }
  if (nlist.size() != 3 || lo.size() != 3 || hi.size() != 3 || per.size() != 3 || fdims.size() != 3)
    par::abort("n, lower, upper, periodic and dims need 3 values each (quote them on the command line: n=\"32 32 32\")");
  int gn[3], forced[3];
  double lo3[3], hi3[3];
  bool periodic[3];
  for (int d = 0; d < 3; ++d) {
    // A fractional n used to be silently truncated (n = 32.5 -> 32).
    if (!std::isfinite(nlist[d]) || std::floor(nlist[d]) != nlist[d] || nlist[d] < 1)
      par::abort("n must be a whole number >= 1 in every direction, got " + std::to_string(nlist[d]));
    if (!std::isfinite(fdims[d]) || std::floor(fdims[d]) != fdims[d] || fdims[d] < 0)
      par::abort("dims must be a whole number >= 0 in every direction, got " + std::to_string(fdims[d]));
    if (per[d] != 0 && per[d] != 1)
      par::abort("periodic must be 0 or 1 in every direction, got " + std::to_string(per[d]));
    if (!std::isfinite(lo[d]) || !std::isfinite(hi[d]) || !(lo[d] < hi[d]))
      par::abort("lower must be below upper in every direction (lower = " + std::to_string(lo[d]) +
                 ", upper = " + std::to_string(hi[d]) + ")");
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

  // ---- Parameter validation (P0) ----
  // The old code trusted the parameter file completely: cfl = 0 made dt = 0
  // and nsteps overflow to INT_MIN, so a run did no work and still exited 0;
  // diag_every = 0 divided by zero on the first step (SIGFPE). Every bad
  // value below now aborts here, naming the value, before any work is done.
  {
    const double cfl = prm_.num("cfl", 0.25);
    if (!std::isfinite(cfl) || !(cfl > 0))
      par::abort("cfl must be > 0, got " + std::to_string(cfl));
    if (prm_.has("t_end")) {
      const double t_end = prm_.num("t_end", 1.0);
      if (!std::isfinite(t_end) || !(t_end > 0))
        par::abort("t_end must be > 0, got " + std::to_string(t_end));
    }
    if (prm_.has("steps") && prm_.integer("steps", 0) <= 0)
      par::abort("steps must be > 0, got " + std::to_string(prm_.integer("steps", 0)));
    if (pname == "bssn") {
      const double gw_amp = prm_.num("gw_amp", 0.01);
      if (!std::isfinite(gw_amp) || std::fabs(gw_amp) >= 1)
        par::abort("gw_amp must satisfy |gw_amp| < 1 (at |gw_amp| >= 1 the gauge-wave H crosses zero), got " +
                   std::to_string(gw_amp));
      if (!std::isfinite(prm_.num("gw_d", 1.0)) || !(prm_.num("gw_d", 1.0) > 0))
        par::abort("gw_d must be > 0, got " + std::to_string(prm_.num("gw_d", 1.0)));
      for (double m : prm_.list("bh_mass", {1.0}))
        if (!std::isfinite(m) || !(m > 0))
          par::abort("bh_mass must be > 0, got " + std::to_string(m));
      const double chi_floor = prm_.num("chi_floor", 1e-6);
      if (!std::isfinite(chi_floor) || !(chi_floor > 0))
        par::abort("chi_floor must be > 0, got " + std::to_string(chi_floor));
      const double r_mask = prm_.num("r_mask", 2.0);
      if (!std::isfinite(r_mask) || r_mask < 0)
        par::abort("r_mask must be >= 0, got " + std::to_string(r_mask));
      const double eta = prm_.num("eta", 2.0);
      if (!std::isfinite(eta) || eta < 0) par::abort("eta must be >= 0, got " + std::to_string(eta));
      const double ko_sigma = prm_.num("ko_sigma", 0.0);
      if (!std::isfinite(ko_sigma) || ko_sigma < 0)
        par::abort("ko_sigma must be >= 0, got " + std::to_string(ko_sigma));
      // Sommerfeld divides by the distance r from the origin (H2): if an
      // outer face lies in a plane through the origin, the corner point on
      // that face is at r = 0. Reject that box here instead of producing
      // NaN on the first step. (Periodic directions have no outer face.)
      for (int d = 0; d < 3; ++d)
        if (!periodic[d] && (lo3[d] == 0.0 || hi3[d] == 0.0))
          par::abort("the box must not put the origin on an outer face (direction " + std::to_string(d) +
                     ": lower = " + std::to_string(lo3[d]) + ", upper = " + std::to_string(hi3[d]) +
                     "); the Sommerfeld condition divides by r, which is 0 there");
    }
  }

  dc_ = make_decomp(gn, periodic, forced, weights);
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
  // Psi4 extraction (iteration 3): the physics decides whether it is
  // enabled; when it is, psi4.csv is written at every diagnostic step.
  if (!phys_->psi4_names().empty()) {
    psi4_ = std::make_unique<Psi4File>(out_dir_, phys_->psi4_names());
    log_->line("psi4 extraction enabled: " + std::to_string(phys_->psi4_names().size() / 2) +
               " radius/mode pairs");
  }
  // Apparent-horizon finder (iteration 3): the physics decides whether
  // it is enabled; when it is, horizon.csv is written at every
  // diagnostic step.
  if (phys_->horizon_params().enabled) {
    horizon_ = std::make_unique<HorizonFile>(out_dir_, phys_->horizon_params(), b_.dx);
    log_->line("horizon finder enabled: method " + phys_->horizon_params().method);
  }

  // Time step from the CFL rule. Run length: `steps` if given (handy for
  // timing runs), otherwise t_end, with dt adjusted to end exactly there.
  const double dxmin = std::fmin(b_.dx[0], std::fmin(b_.dx[1], b_.dx[2]));
  const double cfl = prm_.num("cfl", 0.25);  // already validated > 0 above
  if (cfl > 1) log_->line("warning: cfl = " + std::to_string(cfl) + " > 1; the BSSN characteristic speeds exceed 1, so this is likely unstable");
  dt_ = cfl * dxmin;
  nsteps_ = prm_.integer("steps", 0);
  if (!prm_.has("steps") && prm_.has("t_end")) {
    const double t_end = prm_.num("t_end", 1.0);
    nsteps_ = static_cast<int>(std::ceil(t_end / dt_ - 1e-9));
    dt_ = t_end / nsteps_;
  }
  // Belt and braces against the old silent-garbage failure (C2): a
  // non-positive or non-finite step count must never reach the loop.
  if (!std::isfinite(dt_) || !(dt_ > 0) || nsteps_ <= 0)
    par::abort("invalid time stepping: dt = " + std::to_string(dt_) + ", steps = " + std::to_string(nsteps_));
  diag_every_ = prm_.integer("diag_every", 10);
  if (diag_every_ <= 0)
    par::abort("diag_every must be > 0, got " + std::to_string(diag_every_));
  if (diag_every_ > nsteps_)
    log_->line("warning: diag_every = " + std::to_string(diag_every_) + " > steps = " + std::to_string(nsteps_) +
               "; diagnostics (and the NaN check) will run only at the final step");
  out_every_ = prm_.integer("out_every", 0);  // 0: final state only
  if (out_every_ < 0) par::abort("out_every must be >= 0, got " + std::to_string(out_every_));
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
  if (!weights.empty()) {
    std::string wline = "rank weights:";
    for (double w : weights) wline += " " + std::to_string(w);
    wline += "; this rank's block " + std::to_string(b_.n[0]) + " x " + std::to_string(b_.n[1]) + " x " +
             std::to_string(b_.n[2]) + " at offset " + std::to_string(b_.off[0]) + " " + std::to_string(b_.off[1]) +
             " " + std::to_string(b_.off[2]);
    log_->line(wline);
  }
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
  std::string line = norms_->last_line();
  if (psi4_) {
    // Ghosts of u_ are already filled above, which Psi4 needs for its
    // derivatives and its interpolation. A NaN in Psi4 does not stop
    // the run (see psi4_file.h); only the norms decide that.
    std::vector<double> pv = phys_->psi4_values(b_, u_, t);
    psi4_->record(step, t, pv);
    double worst = 0;
    for (size_t q = 0; q + 1 < pv.size(); q += 2)
      worst = std::fmax(worst, std::hypot(pv[q], pv[q + 1]));
    char buf[64];
    std::snprintf(buf, sizeof buf, " psi4_max=%.3e", worst);
    line += buf;
  }
  if (horizon_) {
    // Same ghost fill as Psi4: the finder needs the derivatives at the
    // owned points. A missing horizon does not stop the run (see
    // horizon_file.h); only the norms decide that.
    std::vector<double> hv = phys_->horizon_values(b_, u_, tracker_->positions());
    const int nh = horizon_->record(step, t, hv, tracker_->positions());
    char buf[128];
    if (nh > 0) {
      const auto& sf = horizon_->last_surfaces()[0];
      std::snprintf(buf, sizeof buf, " horizon: %d surfaces, first %s R=%.3f M=%.3f +- %.3f", nh,
                    sf.id.c_str(), sf.R, sf.m_irr, sf.err_M);
    } else {
      std::snprintf(buf, sizeof buf, " horizon: none");
    }
    line += buf;
  }
  log_->line(line);
  t_diag_.stop();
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
