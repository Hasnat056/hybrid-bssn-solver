// Hybrid MPI/OpenMP driver. The five stages of the program:
//   1. setup        read parameters, build the rank layout and this rank's block
//   2. initial data each rank fills its own block from a formula
//   3. time loop    RK4; ghost exchange before every stage
//   4. diagnostics  norms every diag_every steps (MPI_Allreduce)
//   5. output       per-rank field files, norms.csv, timings.csv, log.txt
#include <cmath>
#include <cstdio>
#include <string>

#include "mesh/decomp.h"
#include "output/norms.h"
#include "mesh/halo.h"
#include "output/fields_io.h"
#include "core/par.h"
#include "core/params.h"
#include "physics/physics.h"
#include "time/rk4.h"

int main(int argc, char** argv) {
  par::init(&argc, &argv);
  const double t_start = par::wtime();

  // ---- 1. setup ----
  Params prm = Params::load(argc, argv);
  const std::string out_dir = prm.str("out_dir", "runs/out");
  if (par::rank() == 0) make_dir(out_dir);
  par::barrier();

  auto nlist = prm.list("n", {32, 32, 32});
  auto lo = prm.list("lower", {0, 0, 0});
  auto hi = prm.list("upper", {1, 1, 1});
  auto fdims = prm.list("dims", {0, 0, 0});
  if (nlist.size() != 3 || lo.size() != 3 || hi.size() != 3 || fdims.size() != 3)
    par::abort("n, lower, upper and dims need 3 values each (quote them on the command line: n=\"32 32 32\")");
  int gn[3], forced[3];
  double lo3[3], hi3[3];
  bool periodic[3] = {true, true, true};  // tier 1 tests are all periodic
  for (int d = 0; d < 3; ++d) {
    gn[d] = static_cast<int>(nlist[d]);
    forced[d] = static_cast<int>(fdims[d]);
    lo3[d] = lo[d];
    hi3[d] = hi[d];
  }

  std::unique_ptr<Physics> phys;
  std::string pname = prm.str("physics", "wave");
  if (pname == "wave") phys = make_wave(prm);
  else if (pname == "bssn") phys = make_bssn(prm);
  else par::abort("unknown physics: " + pname);

  Decomp dc = make_decomp(gn, periodic, forced);
  Block b = make_block(dc, gn, lo3, hi3);
  const int nv = phys->nvars();
  Fields u(nv, b.npts);
  Halo halo(b, dc, nv);
  RK4 rk4(nv, b.npts);
  Region own = owned_region(b);
  const long long gpts = static_cast<long long>(gn[0]) * gn[1] * gn[2];
  Diagnostics diag(out_dir, gpts);

  // Time step from the CFL rule; adjusted so the run ends exactly at t_end.
  const double cfl = prm.num("cfl", 0.25);
  double dxmin = std::fmin(b.dx[0], std::fmin(b.dx[1], b.dx[2]));
  double dt = cfl * dxmin;
  int nsteps = prm.integer("steps", 0);
  if (prm.has("t_end")) {
    double t_end = prm.num("t_end", 1.0);
    nsteps = static_cast<int>(std::ceil(t_end / dt - 1e-9));
    dt = t_end / nsteps;
  }
  const int diag_every = prm.integer("diag_every", 10);
  const int out_every = prm.integer("out_every", 0);  // 0: final state only
  const bool write_out = prm.integer("write_fields", 1) != 0;

  FILE* logf = nullptr;
  if (par::rank() == 0) {
    logf = std::fopen((out_dir + "/log.txt").c_str(), "w");
    std::fprintf(logf, "physics %s, %d ranks x %d threads\n", pname.c_str(), par::size(), par::num_threads());
    std::fprintf(logf, "grid %d x %d x %d, rank layout %d x %d x %d, dx %.6g, dt %.6g, steps %d\n", gn[0], gn[1],
                 gn[2], dc.dims[0], dc.dims[1], dc.dims[2], dxmin, dt, nsteps);
    std::fprintf(logf, "parameters:\n%s", prm.dump().c_str());
    std::fflush(logf);
    std::printf("%s: %d ranks x %d threads, grid %dx%dx%d, layout %dx%dx%d, %d steps, dt=%.4g\n", pname.c_str(),
                par::size(), par::num_threads(), gn[0], gn[1], gn[2], dc.dims[0], dc.dims[1], dc.dims[2], nsteps, dt);
  }
  auto log = [&](const std::string& s) {
    if (par::rank() == 0) {
      std::printf("%s\n", s.c_str());
      std::fprintf(logf, "%s\n", s.c_str());
      std::fflush(logf);
    }
  };

  // ---- 2. initial data ----
  phys->initial_data(b, u);
  halo.exchange(u.ptr());
  if (phys->finish_initial_data(b, u)) halo.exchange(u.ptr());

  // ---- 3./4. time loop with diagnostics ----
  double t_rhs = 0, t_update = 0, t_diag = 0, t_io = 0;
  auto eval = [&](Fields& state, Fields& k) {
    halo.exchange(state.ptr());
    double t0 = par::wtime();
    phys->rhs(b, state, k, own);
    t_rhs += par::wtime() - t0;
  };
  auto after = [&](Fields& state) { phys->after_update(b, state); };
  auto do_diag = [&](int step, double t) {
    double t0 = par::wtime();
    halo.exchange(u.ptr());  // ghosts of the current state for derivative-based diagnostics
    bool ok = diag.record(step, t, phys->diagnostics(b, u, t));
    t_diag += par::wtime() - t0;
    log(diag.last_line());
    return ok;
  };
  auto do_output = [&](int step, double t) {
    if (!write_out) return;
    double t0 = par::wtime();
    write_fields(out_dir, step, t, b, u, phys->var_names());
    t_io += par::wtime() - t0;
  };

  double t = 0;
  bool ok = do_diag(0, t);
  if (out_every > 0) do_output(0, t);
  par::barrier();
  const double t_loop0 = par::wtime();
  const double comm_before = halo.comm_time, wait_before = halo.wait_time, copy_before = halo.copy_time;
  int step = 0;
  for (step = 1; step <= nsteps && ok; ++step) {
    rk4.step(u, dt, eval, after, t_update);
    t = step * dt;
    if (step % diag_every == 0 || step == nsteps) ok = do_diag(step, t);
    if (out_every > 0 && step % out_every == 0 && step != nsteps) do_output(step, t);
  }
  --step;
  const double t_loop = par::wtime() - t_loop0;
  if (!ok) log("stopped: NaN or Inf found at step " + std::to_string(step));

  // ---- 5. output ----
  do_output(step, t);

  // Per-rank timings, gathered on rank 0.
  std::vector<double> mine = {static_cast<double>(par::rank()), t_loop, t_rhs, halo.comm_time - comm_before,
                              halo.wait_time - wait_before, halo.copy_time - copy_before,
                              t_update, t_diag, t_io, static_cast<double>(halo.bytes_sent),
                              static_cast<double>(b.owned_points())};
  auto all = par::gather(mine);
  if (par::rank() == 0) {
    FILE* tf = std::fopen((out_dir + "/timings.csv").c_str(), "w");
    std::fprintf(tf, "rank,ranks,threads,steps,loop_s,rhs_s,halo_s,halo_wait_s,halo_copy_s,update_s,diag_s,io_s,bytes_sent,owned_points\n");
    const size_t w = mine.size();
    for (int r = 0; r < par::size(); ++r) {
      const double* m = &all[r * w];
      std::fprintf(tf, "%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.0f,%.0f\n", (int)m[0], par::size(),
                   par::num_threads(), step, m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10]);
    }
    std::fclose(tf);
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "time loop %.3f s (rhs %.3f, halo %.3f [wait %.3f, copy %.3f], update %.3f, diag %.3f on rank 0), total %.3f s",
                  t_loop, t_rhs, halo.comm_time - comm_before, halo.wait_time - wait_before,
                  halo.copy_time - copy_before, t_update, t_diag, par::wtime() - t_start);
    log(buf);
    std::fclose(logf);
  }
  par::finalize();
  return ok ? 0 : 2;
}
