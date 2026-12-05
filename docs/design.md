# Design: Hybrid MPI/OpenMP BSSN Solver

CSC 440 Parallel and Distributed Computing, semester project.
Iteration 1, phase 2 (design). Version 1.1, 4 December 2026 (1.1: black hole box changed, section 6.1).
Built on `requirements.md` v1.0; requirement numbers (FR, NFR, AC) refer to that file.

## 1. Purpose

This document says how the solver is built: which modules there are, what each one does, how they talk to each other, what goes in and out of files, and which numerical methods are used. It covers the whole project, so that tiers 2 and 3 fit into the same structure, but only the parts marked "iteration 1" are built now.

The existing tier 1 code is kept where it already does the right thing. Section 9 lists what moves, what changes and what is new.

## 2. Design rules

These rules come from NFR5 and are used to judge every module.

1. **One job per module.** The first lines of each header say what the module does, and what it does not do.
2. **Physics never calls MPI.** A physics module only sees one block of the grid with its ghost layers. It can be tested in the serial build exactly as in the parallel one.
3. **The driver never knows about BSSN.** The driver moves data, fills ghosts, steps in time and writes files. It never uses a BSSN variable name or index.
4. **Plain code first.** We use plain structs and free functions. The only class hierarchy is `Physics`, because the driver really has to run two different sets of equations (wave and BSSN). No templates, no design patterns for their own sake.
5. **Same arithmetic in every layout.** Each grid point is updated with exactly the same operations, whatever P and T are. This is what makes NFR1 (bit for bit equal results) possible. Anything that adds numbers over many points (norms) is the only place where the result may differ in the last digits.

## 3. Module overview

```
                       main.cpp
                          |
                   driver/simulation  -------------------------------+
                   /     |      \        \                           |
         core/params  mesh/*   time/rk4   output/*            physics/physics.h
         core/par     (grid,                (norms,            /              \
         core/timer    decomp,               fields_io,   physics/wave    physics/bssn/*
                       halo,                 run_log)                      (uses generated/
                       boundary,                                            bssn_kernels.h)
                       interp)
```

The arrows go down only. `physics/*` uses `mesh/grid.h`, `mesh/interp.h`, `physics/fd.h` and `core/params.h`, and nothing from `driver/` or `output/`. The one thing it takes from `core/par` is `par::abort`, to stop on a bad parameter; it never sends or receives data.

## 4. Modules and interfaces

### 4.1 core/

| File | Job | Public interface |
|---|---|---|
| `par.h/.cpp` | Thin wrapper for the few MPI calls we use. With `-DNO_MPI` every call has a one-process version, so no other file needs `#ifdef`. | `init, finalize, rank, size, num_threads, wtime, sum(double), sum(long long), max, bcast(string), gather(vector<double>), barrier, abort` (unchanged) |
| `params.h/.cpp` | Reads the parameter file on rank 0, broadcasts it, applies `key=value` command line overrides. | `Params::load(argc, argv)`, `str, num, integer, list, has, dump` (unchanged) |
| `timer.h` | Adds up the time spent in one kind of work. | `struct Timer { double total = 0; void start(); void stop(); };` |

`Timer` replaces the many `double t0 = par::wtime(); ... += par::wtime() - t0;` pairs that are spread around `main.cpp` and `rk4.cpp` today.

### 4.2 mesh/

| File | Job | Public interface |
|---|---|---|
| `grid.h/.cpp` | Data of one block: sizes, offsets, coordinates, storage. | `NG = 3`, `struct Block`, `struct Region`, `struct Fields`, `owned_region(b)` |
| `decomp.h/.cpp` | Chooses the process layout and builds each block. | `make_decomp(gn, periodic, forced_dims)`, `make_block(dc, gn, lo, hi)` |
| `halo.h/.cpp` | Fills ghost layers that belong to a neighbour process, or to this process across a periodic direction. | `class Halo { exchange(double* u); comm_time, wait_time, copy_time, bytes_sent }` |
| `boundary.h/.cpp` | Fills ghost layers on the outer (non-periodic) faces of the whole grid by extrapolation. Knows nothing about physics. | `void fill_outer_ghosts(const Block& b, double* u, int nvars);` |
| `interp.h` | Value of a field at any point inside the owned part of a block. | `bool owns_point(const Block&, const double x[3]);` `double interpolate(const Block&, const double* f, const double x[3]);` |

Changes to `Block`: it gets `bool outer[3][2]`, which is true when that face of the block is an outer face of the whole grid. `make_block` sets it from the neighbour table (`nbr == -1`). Physics uses it to know where to apply the outer boundary, without seeing the `Decomp` or MPI.

Changes to `decomp`: the periodic flags come from the parameter `periodic` (default `1 1 1`) instead of being fixed in `main.cpp`. For a non-periodic direction the N points include both ends, so dx = (upper − lower) / (N − 1). This is already how `make_block` computes dx.

**Ghost filling order.** `Simulation` always calls `halo.exchange(u)` and then `fill_outer_ghosts(b, u, nv)`. The halo goes x, then y, then z, as before. The boundary fill also goes x, then y, then z, and each pass covers the full stored size in the other two directions, ghosts included. Section 6.2 shows why this fills edges and corners correctly in every layout.

**Extrapolation rule.** Each outer ghost value is found by quadratic extrapolation from the three points just inside it, working outward one layer at a time:

    f[g] = 3 f[g+1] − 3 f[g+2] + f[g+3]        (low side, g = 2, 1, 0)

This is exact for any parabola. It uses only values that are already final, so it gives the same answer on any layout.

**Interpolation rule.** `interpolate` uses 4-point Lagrange interpolation in each direction (4 x 4 x 4 = 64 points), which is 4th-order accurate and only needs the 2 points on each side, so it stays inside the 3 ghost layers. `owns_point` uses the rule "x is owned by the block whose owned index range contains floor((x − lo) / dx)". Every point of the grid is owned by exactly one process.

### 4.3 time/

| File | Job | Public interface |
|---|---|---|
| `rk4.h/.cpp` | One classic RK4 step. Does not know what the equations are or how ghosts are filled; the caller passes these in. | `RK4(nvars, npts)`, `step(u, dt, eval, after)`, `Timer update` |

The logic is unchanged. The only change is that the `double& update_time` argument becomes a `Timer` member, read by the driver at the end.

### 4.4 physics/

`physics.h` is the contract between the driver and any set of equations:

```cpp
class Physics {
 public:
  virtual ~Physics() = default;
  virtual std::string name() const = 0;
  virtual std::vector<std::string> var_names() const = 0;
  int nvars() const;

  // Setup
  virtual void initial_data(const Block& b, Fields& u) = 0;                // owned points
  virtual bool finish_initial_data(const Block& b, Fields& u) { return false; }  // ghosts filled

  // Time evolution (ghosts of u are filled)
  virtual void rhs(const Block& b, const Fields& u, Fields& r, const Region& reg) = 0;
  virtual void outer_rhs(const Block& b, const Fields& u, Fields& r) {}   // NEW: outer faces only
  virtual void after_update(const Block& b, Fields& u) {}

  // Diagnostics (ghosts of u are filled)
  virtual std::vector<NormEntry> norms(const Block& b, const Fields& u, double t,
                                       const std::vector<Point>& tracked) = 0;

  // Tracked points (NEW). Empty for tier 1, one point for tier 2, two for tier 3.
  virtual std::vector<Point> tracked_start() const { return {}; }
  virtual std::vector<std::string> probe_names() const { return {}; }    // first 3: dx/dt, dy/dt, dz/dt
  virtual void probe(const Block& b, const Fields& u, const Point& x, double* out) const {}
};
```

`Point` is `std::array<double, 3>`. `norms` is the old `diagnostics`, renamed so it is not confused with the output module. It now also gets the tracked positions, so BSSN can leave out a sphere around each puncture.

**physics/fd.h:** finite difference stencils, unchanged (`d1, d2, d11, up, ko`).

**physics/wave/wave.cpp:** scalar wave equation, unchanged apart from the new `norms` name.

**physics/bssn/**, split by job:

| File | Job |
|---|---|
| `bssn.cpp` | The `Physics` class for BSSN. Reads the BSSN parameters, chooses the initial data, and loops over points calling the pieces below. Only wiring, no formulas. |
| `point_derivs.h/.cpp` | Everything taken from neighbours of one point: values, centred first derivatives of all 24 variables, second derivatives of the 11 variables that need them, upwind advection terms, Kreiss-Oliger sums. **One copy**, used by `rhs`, `norms` and `finish_initial_data`. Today the second-derivative block is written out twice in `bssn.cpp`. |
| `algebraic.h/.cpp` | Fixes applied after each RK4 stage: det(g̃) = 1, trace of Ã = 0, chi ≥ chi_floor. |
| `adm.h/.cpp` | `adm_to_bssn(g, K, alpha, beta, u)`: physical metric and curvature at one point to BSSN variables. |
| `sommerfeld.h/.cpp` | Outer boundary right hand side (section 6.3). |
| `initial_data/gauge_wave.h/.cpp` | Exact gauge wave at (x, y, z, t). Also used for the error norms. |
| `initial_data/flat_noise.h/.cpp` | Flat space, and the hash noise for robust stability. |
| `initial_data/puncture.h/.cpp` | NEW: Brill-Lindquist puncture data (section 6.1). Written for any number of punctures, so tier 3 only adds a second entry in the parameter file. |
| `initial_data/pulse.h/.cpp` | NEW: flat space with a Gaussian bump in the lapse, used only to test the outer boundary (AC7). |
| `generated/bssn_kernels.h` | Output of `codegen/bssn_codegen.py`: `rhs_point`, `constraints_point`, `gamma_from_metric`. Unchanged. |

Each initial data file has the same shape: a small parameter struct, a function that reads it from `Params`, and a function `void ..._point(const Params_struct&, double x, double y, double z, double t, double* u)` that fills all 24 values at one point. `bssn.cpp` picks one with a plain `if` on `bssn_test`.

### 4.5 output/

| File | Job | Public interface |
|---|---|---|
| `norms.h/.cpp` | Turns local norm parts into global norms (`par::sum`, `par::max`), writes `norms.csv` on rank 0, returns false on NaN or Inf. Was `diagnostics.*`. | `class NormsFile { NormsFile(dir, gpts); bool record(step, t, local_norms, probes); std::string last_line(); }` |
| `fields_io.h/.cpp` | Each process writes its owned points to its own file. Was `io.*`. | `write_fields(dir, step, t, b, u, names)`, `make_dir(dir)` |
| `run_log.h/.cpp` | `log.txt` (settings, layout, one line per diagnostic step, final summary) and `timings.csv`. Moved out of `main.cpp`. | `class RunLog { RunLog(dir); void header(...); void line(string); void timings(const RunTimes&); }` |

### 4.6 driver/

| File | Job |
|---|---|
| `simulation.h/.cpp` | Owns the block, fields, halo, RK4, physics and output objects, and runs the five stages: setup, initial data, time loop, diagnostics, output. |
| `tracker.h/.cpp` | Positions of the tracked points (punctures). Each step, the process that owns a point asks `physics.probe` for its values; `par::sum` gives every process the same values; the position moves by dt times the first 3 values. |

`main.cpp` shrinks to:

```cpp
int main(int argc, char** argv) {
  par::init(&argc, &argv);
  Simulation sim(Params::load(argc, argv));
  int code = sim.run();
  par::finalize();
  return code;
}
```

## 5. Data layout and files

### 5.1 Memory

The layout is unchanged: one contiguous array per variable (structure of arrays), index `(k * s1 + j) * s0 + i` with i fastest, owned points at `[NG, NG + n)` in each direction. RK4 keeps 4 copies of the state (u, u0, the running sum and k). For BSSN that is 24 x 4 x 8 = 768 bytes per stored point.

### 5.2 Variables (BSSN, storage order)

`chi, gt11, gt12, gt13, gt22, gt23, gt33, trK, At11, At12, At13, At22, At23, At33, Gt1, Gt2, Gt3, alpha, beta1, beta2, beta3, B1, B2, B3` (24 in all). Second derivatives are needed for `chi`, the 6 `gt`, `alpha` and the 3 `beta` (11 variables). (Corrected 2026-12-05: the previous version listed `trK` after `At33` (index 13); the generated header `src/physics/bssn/generated/bssn_kernels.h` puts `trK` at index 7, before `At11`.)

### 5.3 Output files (in `out_dir`)

| File | Written by | Contents |
|---|---|---|
| `log.txt` | rank 0 | settings, layout, all parameters, one line per diagnostic step, timing summary |
| `norms.csv` | rank 0 | `step, time`, then `<name>_L2, <name>_max` per norm, then one column per probe value per tracked point (`p0_x, p0_y, p0_z, p0_alpha, p0_chi`) |
| `timings.csv` | rank 0 | one row per rank: `rank, ranks, threads, steps, loop_s, rhs_s, halo_s, halo_wait_s, halo_copy_s, bc_s, update_s, diag_s, io_s, bytes_sent, owned_points` (`bc_s` is new: outer ghost filling plus outer RHS) |
| `fields_<step>_r<rank>.bin` | every rank | one line of JSON header (`step, time, rank, gn, off, n, lo, dx, vars, dtype`), then the raw values of the owned points, variable by variable, i fastest. By default all variables as doubles (`dtype` f8); `out_vars` and `out_single` can save fewer variables as floats (f4). `scripts/fields.py` reads both. |

## 6. Numerical methods

### 6.1 Single black hole initial data (FR6.1)

For punctures of masses M_a at positions c_a:

    psi = 1 + sum_a M_a / (2 |x − c_a|)
    g_ij = psi^4 delta_ij,  K_ij = 0

In BSSN variables this is chi = psi^(-4), g̃_ij = delta_ij, Ã_ij = 0, K = 0 and Γ̃^i = 0. We set these directly instead of going through `adm_to_bssn`, which gives the same values but with rounding. The starting gauge is alpha = psi^(-2) (the "pre-collapsed" lapse), beta^i = 0, B^i = 0.

**Bowen-York punctures (momentum and spin).** With `bh_momentum` or `bh_spin` set, the holes carry linear momentum P^i and spin S^i, and K_ij is no longer zero. The conformal extrinsic curvature is the Bowen-York tensor (Bowen & York 1980), summed over punctures:

    Atilde_ij = (3 / 2r^2) [P_i n_j + P_j n_i − (delta_ij − n_i n_j) (P·n)]
              + (3 / r^3)   [eps_ikl S^k n^l n_j + eps_jkl S^k n^l n_i],

with n = (x − c_a) / r. Both terms are tracefree and transverse with respect to the flat conformal metric, so the momentum constraint is satisfied by construction. The physical extrinsic curvature is K_ij = psi^(−2) Atilde_ij, and in BSSN variables (adm.cpp: At_ij = chi (K_ij − g_ij K / 3), chi = psi^(−4), K = 0) that is At_ij = psi^(−6) Atilde_ij. The psi^(−6) is chi times the psi^(−2) in K_ij; the literature's other convention (Baumgarte & Shapiro, Atilde_ij = psi^(−4) A_ij) differs by psi^(−6) from the Bowen-York tensor used here, so the power is checked against `adm_to_bssn` in the unit tests. The spin is bounded by |S| / M^2 < 1: a puncture with |a| ≥ 1 has no horizon (extremal Kerr is |a| = 1), so such a value aborts with a named error.

With K_ij ≠ 0 the Brill-Lindquist psi no longer satisfies the Hamiltonian constraint, so the conformal factor is solved for, not assumed: psi = psi_BL + u (Brandt & Brügmann puncture method), where u solves Delta u + (1/8) psi^(−7) Atilde_ij Atilde^ij = 0 with u = 0 at the outer boundary. The source term is regular at the punctures — psi_BL ~ M / 2r there, so psi^(−7) Atilde^2 ~ r^3 (momentum) or r (spin), both vanishing at r = 0 — which is what makes the puncture ansatz work; the singular psi_BL is never differentiated. The solve is red-black SOR on the 2nd-order 7-point Laplacian (`solve_bowen_york_u` in `initial_data/puncture.cpp`), run in `finish_initial_data` before Gt is computed from the metric, with tolerance `by_tol` (default 1e-10 on the largest |u_new − u_old| in a sweep) and at most `by_max_iter` sweeps (default 20000); if it does not converge it aborts rather than shipping unconverged data. Keeping psi_BL with Bowen-York A_ij instead (the tempting shortcut) violates the Hamiltonian constraint at O(P^2, S^2) and is not done. The solve has no halo exchange, so it is serial-only in this version: a Bowen-York run with more than one rank aborts with a named error. With P = S = 0 the whole path is skipped and the data is exactly the Brill-Lindquist data above, bit for bit.

**Quasi-circular orbital momentum.** For two holes of masses M1, M2 a distance d apart, the Newtonian circular-orbit momentum per hole is P = mu sqrt(M / d) with mu = M1 M2 / (M1 + M2) the reduced mass and M = M1 + M2. For the `orbital.par` values (M1 = M2 = 0.5, d = 3) that is P = 0.25 sqrt(1/3) = 0.144337567, tangential (along ±y for holes on the x axis). It is an estimate: it uses the bare masses, has no post-Newtonian corrections, and ignores the inspiral, so the orbit is not exactly circular.

**Grid.** The box is [−L, L]^3 with an even number of points N, non-periodic. The points sit at −L + i dx with dx = 2L / (N − 1). With N even, the middle falls between two points, so the closest points to the origin are at distance dx √3 / 2 and none is on the puncture (FR6.3). For 64^3 and L = 8M, dx = 16M / 63 ≈ 0.254M, and the nearest point is about 0.22M from the puncture.

**Change during implementation (v1.1).** The first version of this design used L = 16M (dx ≈ 0.51M). Test runs showed that this grid is too coarse for the black hole: the lapse near the puncture climbed to about 0.75 instead of settling into the trumpet shape. With L = 8M (dx ≈ 0.25M) the expected trumpet appears, with the lapse growing roughly linearly away from the puncture, K > 0 near it and the shift pointing outward. The outer boundary is closer, which is acceptable for iteration 1 because AC8 tests stability and the settling of the lapse, not the waves at large radius.

### 6.2 Outer ghosts in a split grid

The halo exchange fills a ghost slab only where a neighbour process exists. Ghosts on the outer faces are filled afterwards by `fill_outer_ghosts`, in x, then y, then z order, each pass over the full stored extent of the other two directions.

Here is why edges and corners come out right. Take a corner ghost point that is outside the grid in both x and y. The x pass fills it from points that are inside in x but still outside in y, so it may use values that are not final yet. Then the y pass overwrites it from points that are inside in y. Those points are x-ghosts on the outer x face, already filled by the x pass from final values. So the last write always uses final values. The same argument works for z, and for ghosts next to a neighbour process, since the neighbour data arrived during the halo exchange, before any extrapolation. Every process does exactly the same extrapolation arithmetic on exactly the same values, so the result is the same on every layout (NFR1).

### 6.3 Sommerfeld outer boundary (FR4)

Far from the black hole each variable behaves like an outgoing spherical wave on top of its flat space value f0:

    f = f0 + u(r − t) / r

which gives the condition

    d_t f = − (x^i / r) d_i f − (f − f0) / r

with wave speed 1. The value f0 is 1 for chi, alpha, gt11, gt22 and gt33, and 0 for all others.

**Where it is applied.** `rhs` is first computed on all owned points, using the extrapolated outer ghosts. Then `outer_rhs` replaces the right hand side on the owned points of the outermost layer, that is every owned point with index 0 or N − 1 in some outer direction, with the Sommerfeld value. The derivatives d_i f use the normal centred 4th-order stencil `fd::d1`, which reaches into the extrapolated ghosts. Kreiss-Oliger dissipation is not added on this layer.

**If AC7 fails** (too much reflection), the fallback is to apply the condition on the outer 3 layers instead of 1. This only changes the region passed to `outer_rhs`, so it is a small change.

### 6.4 Gauge (FR6.2)

Both gauges are already in the generated kernel, selected at run time:

    d_t alpha  = beta^j d_j alpha − 2 alpha K                         (1+log, lapse = 1+log)
    d_t beta^i = (3/4) B^i + beta^j d_j beta^i                        (shift = gammadriver, shift_advect = 1)
    d_t B^i    = d_t Γ̃^i − beta^j d_j Γ̃^i − eta B^i + beta^j d_j B^i

The code generator was checked against these formulas (`codegen/bssn_codegen.py`, lines 204 to 211). All `beta^j d_j` terms use the 4th-order upwind stencil `fd::up`. For tier 2, eta = 2 / M = 2.

### 6.5 Dissipation and floors

Kreiss-Oliger dissipation with sigma = 0.1 is added to every variable on every owned point except the outermost layer. Since 1+log drives chi to zero at the puncture, chi is kept above `chi_floor` = 1e-6 after each stage, as in the existing code.

### 6.6 Puncture tracking (FR6.4)

The puncture moves with velocity −beta^i at its position. After each full time step:

1. ghosts of u are filled,
2. the process that owns the point interpolates beta^i, alpha and chi there (`mesh/interp.h`),
3. `par::sum` shares the values (the other processes add 0),
4. x_p ← x_p − dt beta(x_p).

This is a first-order (Euler) update. It is enough for tier 2, where the puncture stays at the origin. For tier 3, if the measured track turns out too rough, the update can be moved inside the RK4 stages without changing any other module.

Reporting (fixed 2026-12-05, H4): `norms.csv` reports the *post-move* position, so a row pairs time t_s with the position at t_s. The probe values in the same row (alpha, chi) were measured at the *pre-move* position, because they were interpolated before the move. If a tracked point has no owning block, the tracker aborts instead of silently reporting zeros for it.

The ghost fill in step 1 is an extra halo exchange per step, which is about 1 in 5 of all exchanges. It is only done when there are tracked points, so tier 1 timing is not affected.

### 6.7 Masked norms

For tier 2 the constraint norms skip points closer than `r_mask` to any tracked point (default 2M), because the puncture itself is a singular point where the constraints never converge. The L2 norm is then divided by the number of points actually counted, not the full grid size. `NormEntry` gets a `count` field for this.

The constraints also skip the 3 outermost layers next to an outer face (added in v1.1). Their derivatives use the extrapolated ghosts, and these points are evolved by the Sommerfeld condition, not by the BSSN equations. So the constraints there are not meaningful: the extrapolation error is divided by dx^2 in the second derivatives, which made the H norm grow, not shrink, when dx was halved in the first AC9 run.

## 7. Parameters

All parameters, with defaults. "New" means added in iteration 1.

| Key | Default | Meaning |
|---|---|---|
| **Grid and run** | | |
| `physics` | `wave` | `wave` or `bssn` |
| `n` | `32 32 32` | global points per direction |
| `lower`, `upper` | `0 0 0`, `1 1 1` | box corners |
| `periodic` (new) | `1 1 1` | 1 periodic, 0 outer boundary |
| `dims` | `0 0 0` | process layout; 0 means automatic |
| `rank_weights` | (none) | per-rank speed factors for a weighted decomposition, one positive number per rank in rank order, e.g. `rank_weights="1.9 1"`; absent means the equal split (see below) |
| `cfl` | `0.25` | dt = cfl × smallest dx |
| `t_end` or `steps` | (none) | run length; `steps` wins if both are given |
| `diag_every` | `10` | steps between norms |
| `out_every` | `0` | steps between field files (0 means final only) |
| `write_fields` | `1` | 0 turns off field files |
| `out_vars` | (all) | names of the variables to save, separated by spaces or commas; an unknown name stops the run |
| `out_single` | `0` | 1 saves the field files as floats instead of doubles |
| `out_dir` | `runs/out` | output folder |
| **Wave** | | |
| `wave_modes` | `1 1 1` | standing wave modes |
| **BSSN** | | |
| `bssn_test` | `gauge_wave` | `gauge_wave`, `robust_stability`, `minkowski`, `pulse` (new), `puncture` (new) |
| `lapse` | `harmonic` for gauge wave, else `1+log` | lapse condition |
| `shift` | `none` | `none` or `gammadriver` |
| `shift_advect` | same as shift | 1 adds the beta.d terms to the shift equations |
| `eta` | `2.0` | Gamma-driver damping |
| `ko_sigma` | `0.0` | Kreiss-Oliger strength |
| `chi_floor` | `1e-6` | smallest chi allowed |
| `gw_amp`, `gw_d`, `gw_dir` | `0.01`, `1`, `1 0 0` | gauge wave |
| `noise_amp`, `seed` | `1e-10`, `1` | robust stability |
| `pulse_amp`, `pulse_width` (new) | `1e-3`, `1.0` | Gaussian bump in alpha for AC7 |
| `bh_mass` (new) | `1.0` | list, one mass per puncture |
| `bh_pos` (new) | `0 0 0` | list, 3 numbers per puncture |
| `bh_momentum` (new) | `0 0 0` | list, 3 numbers per puncture: Bowen-York linear momentum; nonzero turns on the u-solve (serial-only) |
| `bh_spin` (new) | `0 0 0` | list, 3 numbers per puncture: Bowen-York spin; \|S\| / M^2 must be < 1 |
| `by_tol` (new) | `1e-10` | u-solve tolerance: largest \|u_new − u_old\| in a sweep |
| `by_max_iter` (new) | `20000` | u-solve sweep limit; exceeding it aborts |
| `by_omega` (new) | `0` | SOR relaxation; 0 means the optimal estimate 2 / (1 + sin(pi / (N + 1))) |
| `r_mask` (new) | `2.0` | radius left out of the constraint norms around each puncture |
| `psi4_enable` (new) | `0` | 1 turns on Psi4 extraction at every diagnostic step, writing `psi4.csv` |
| `psi4_centre` (new) | `0 0 0` | centre of the extraction spheres |
| `psi4_radii` (new) | `5.0` | extraction radii, one per sphere; each must fit inside the box with 4 dx to spare |
| `psi4_lmax` (new) | `2` | modes l = 2..lmax, lmax must be 2, 3 or 4; sphere quadrature is N_theta = 4*lmax + 8, N_phi = 8*lmax + 16 (16 x 32 at lmax = 2) |
| `horizon_enable` (new) | `0` | 1 turns on the apparent-horizon finder at every diagnostic step, writing `horizon.csv` |
| `horizon_rmax` (new) | `3.0` | sphere search: largest radius tried about each tracked puncture |
| `horizon_chi_max` (new) | `0.7` | chi search: largest chi level tried |
| `horizon_chi_width` (new) | `0.005` | chi search: shell width in chi |
| `horizon_method` (new) | `both` | `sphere`, `chi`, or `both` |

Two new parameter files: `params/single_puncture.par` (64^3, box ±8, `periodic = 0 0 0`, `lapse = 1+log`, `shift = gammadriver`, `eta = 2`, `ko_sigma = 0.1`, `t_end = 50`) and `params/outer_pulse.par` (for AC7).

### 7.1 Weighted decomposition (`rank_weights`, P3 item 14)

When the ranks run on machines of different speeds (e.g. an M2 laptop next
to an older i5), the equal split leaves the fast rank idle at every halo
exchange. `rank_weights` gives each rank a relative speed factor — one
positive, finite number per rank, in rank order, in the parameter file or
on the command line (`rank_weights="1.9 1"`). The numbers are relative
speeds, not timings: measure them on the actual machines (a short
single-rank timing run of the same case on each machine is enough) and do
not hard-code one pair of laptops' ratio into the program. Only the ratio
matters — `1.9 1` and `3.8 2` give the same split.

The grid is Cartesian, so a direction is split into slabs, not per-rank
blocks: a slab's share of the points in direction `d` is proportional to
the summed speed of all ranks in that slab (every rank whose coordinate in
direction `d` is the slab's). The rank for a coordinate triple comes from
`MPI_Cart_rank`, so the code does not assume how coordinates map to ranks.
A rank's block is the intersection of its three slabs, so its total
points are the product of its slab shares — exactly its weight share when
the split is one-dimensional (the common two-machine case: a 64-point
direction with weights `1.9 1` splits 42/22), and an approximation to it
for a 2D/3D split. Points are allocated by largest remainder (each slab
gets `floor(ideal)` points, then the leftovers go one each to the largest
fractional remainders, ties to the lower slab index, so the split is
deterministic).

Validation: the list must have exactly one value per rank, and every
value must be finite and > 0, otherwise the run aborts naming the value.
A slab that would get fewer than `NG` (3) points aborts instead of being
silently clamped — a very slow rank cannot be given a block too thin for
the ghost layer, and clamping it would take points from another rank
without saying so. With no `rank_weights` the split is exactly the old
equal split (base `N/p`, leftover points to the first ranks), so
single-rank and unweighted runs are bit-identical to before. The chosen
weights and this rank's block are written to the run log.

## 8. Error handling

Errors are kept simple. Bad parameters and I/O failures call `par::abort` with a clear message, which stops all processes. A NaN or Inf in the norms makes `NormsFile::record` return false on every process at the same step (FR9). The driver then writes the last fields and returns exit code 2.

## 9. Change list from the current code

| Current | After | Kind of change |
|---|---|---|
| `src/par.*`, `params.*` | `src/core/` | moved |
| `src/grid.*`, `decomp.*`, `halo.*` | `src/mesh/` | moved; `Block` gets `outer`; periodic flags from parameters |
| `src/rk4.*` | `src/time/` | moved; `Timer` instead of `double&` |
| `src/diagnostics.*` | `src/output/norms.*` | renamed; adds probe columns and masked count |
| `src/io.*` | `src/output/fields_io.*` | renamed |
| `src/main.cpp` | `src/main.cpp` + `driver/simulation.*` + `output/run_log.*` | split |
| `src/physics.h`, `src/fd.h`, `src/wave.cpp` | `src/physics/` | moved; interface gains `outer_rhs`, tracked points, `norms` |
| `src/bssn.cpp` | `src/physics/bssn/*` | split into 8 files, no change to arithmetic |
| `src/generated/` | `src/physics/bssn/generated/` | moved; codegen output path updated |
| (none) | `core/timer.h`, `mesh/boundary.*`, `mesh/interp.h`, `driver/tracker.*`, `bssn/sommerfeld.*`, `initial_data/puncture.*`, `initial_data/pulse.*`, `tests/unit_tests.cpp` | new |

The restructure (everything except the new files) must not change a single bit of the tier 1 output. Before starting, the current build is used to save reference runs, and each restructure step is compared with them (test plan, section 3).

## 10. Build

CMake builds two programs from the same sources, as now: `bssn_mpi` (MPI and OpenMP) and `bssn_serial` (`-DNO_MPI`, no OpenMP). The source list in `CMakeLists.txt` uses the new paths, and `src/` is the include root, so includes read like `#include "mesh/halo.h"`. A third target, `unit_tests`, builds `tests/unit_tests.cpp` with the serial sources. The flags stay as they are: `-O3 -march=native -Wall -Wextra -ffp-contract=off`. The last one keeps results bit-identical between the two builds.

## 11. Left for later iterations

The design already leaves room for these:

- **Weighted decomposition (iteration 2):** `make_block` takes per-rank sizes instead of an even split. Only `decomp.cpp` changes.
- **Faster kernel (iteration 2):** changes stay inside `physics/bssn/bssn.cpp`, `point_derivs.*` and the code generator.
- **Two punctures (iteration 3):** these need only parameter changes, since `puncture.*` and the tracker already handle a list. (Note, 2026-12-05: this is already implemented — `params/head_on.par`, `scripts/horizon.py`, `scripts/render.py`/`render_stream.py` and the README collision results exist.)
- **Psi4 extraction (iteration 3):** a new `physics/bssn/psi4.*`. (Done, 2026-12-05: `src/physics/bssn/psi4.*` computes Psi4 = (E_ij - i B_ij) conj(m)^i conj(m)^j from the ADM variables reconstructed from BSSN, projects it onto spin-weight -2 harmonics (l = 2) on spheres about `psi4_centre`, and writes `psi4.csv` at every diagnostic step via `src/output/psi4_file.*`; `scripts/plot_psi4.py` plots the modes and an approximate strain from double time integration. Enabled in `params/head_on.par` with radii 4, 5, 6 M. It is wired through a `psi4_names()` / `psi4_values()` extension of the Physics interface, not through `probe` or `norms`, because the extraction spheres are not tracked points and a NaN in Psi4 must not stop the run. Not yet verified: the null tests, the plane-wave sign check in the unit tests, and the head-on waveform have not been run — see the Psi4 report. Extended, 2026-12-05: modes now run to l = 2..psi4_lmax (lmax 2..4) via the Wigner small-d sum (the l = 2 closed forms are kept for l = 2, so l = 2 output is bit-identical at lmax = 2); the strain in `scripts/plot_psi4.py` is now fixed-frequency integration (Reisswig & Pollney) by default, with the old double integral kept behind `--strain approx`; `--extrapolate` fits r*Psi4 vs 1/r across the extraction radii and reports the r -> infinity waveform; `params/head_on_wave.par` is the wave-zone run (box [-12, 12]^3, 100^3, dx about 0.242 M, radii 8, 9, 10 M, lmax = 4). Not yet verified: the new unit tests (harmonics orthonormality and analytic values, FFI on a synthetic sinusoid, 1/r extrapolation) are written but not run, and the wave-zone run has not been run — see the Psi4 Extension report.)
- **Apparent-horizon finder (iteration 3):** a new `physics/bssn/horizon.*`. (Done, 2026-12-05: `src/physics/bssn/horizon.*` computes the expansion Theta = D_i s^i - K + K_ij s^i s^j from the same 4th-order derivatives the RHS uses, searches for the outermost Theta = 0 surface per tracked puncture (coordinate spheres) and globally (levels of chi, as in `scripts/horizon.py`), and writes `horizon.csv` at every diagnostic step via `src/output/horizon_file.*`, with three separate error components per surface (interpolation, bin width, 4th- vs 2nd-order discretisation) and their quadrature sum; `scripts/plot_horizon.py` plots M_irr(t) and R(t) with error bands and marks the common-horizon formation time. Enabled in `params/single_puncture.par` and `params/head_on.par`. It is wired through a `horizon_params()` / `horizon_values()` extension of the Physics interface, again not through `probe` or `norms`, because a missing horizon must not stop the run. Limits: the chi search uses the shell mean of Theta where `horizon.py` uses the median (no points are masked — masking the puncture neighbourhood would delete the shells where the crossing lives); the chi surface is reported as one surface, not split into one piece per hole; the multi-rank partial-sum path is unexercised (no MPI in the build VM). Not yet verified: the unit tests are written but not run, the single-puncture R = 2M check and the head-on common horizon near t = 11 M have not been run — see the Horizon report.)
- **Spinning / Bowen-York punctures:** `bh_momentum` and `bh_spin` give each puncture linear momentum and spin (Bowen-York Atilde_ij, summed over punctures; see section 6.1). With K_ij != 0 the conformal factor is solved for (psi = psi_BL + u, Brandt & Bruegmann puncture method, red-black SOR in `finish_initial_data`); the u-solve is serial-only, and |S| / M^2 must be < 1. New parameter files: `params/spinning_puncture.par` (one hole, M = 1, a = 0.5 along z) and `params/orbital.par` (two 0.5 M holes, quasi-circular orbit from the Newtonian estimate P = mu sqrt(M / d) = 0.144337567). Not yet verified: the unit tests are written but not run, and no spinning or orbital run has been run — see the Bowen-York report.
