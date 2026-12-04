# Test Plan: Hybrid MPI/OpenMP BSSN Solver

CSC 440 Parallel and Distributed Computing, semester project.
Iteration 1, phase 2 (written with the design). Version 1.0, 4 December 2026.

## 1. Purpose

This plan says how each acceptance check in `requirements.md` (AC1 to AC12) is run and judged. The results go into `test_report.md` in phase 4. All commands are run from `code/` after `source env.sh`.

## 2. Kinds of test

1. **Unit tests** (`build/unit_tests`, plain asserts): check single functions with no MPI. They are fast and run on every build.
2. **Regression tests** (`tests/check.sh` through `ctest`): run the solver and compare results with known answers or with another run. They take about a minute.
3. **Reference comparison** (restructure only): compares new runs with runs saved from the code before the restructure. The fields must be equal bit for bit.
4. **Long runs** (AC8, AC9, AC11): run by hand, up to about 10 minutes each. They are not part of `ctest`. I ask before starting them.

## 3. Reference runs (taken before any code change)

These are saved with the current code (commit `d5d89bc`) into `runs/reference/`:

| Name | Command arguments |
|---|---|
| `wave` | `params/wave.par "n=24 24 24" t_end=0.5` |
| `gauge_wave` | `params/gauge_wave.par` |
| `gauge_wave_diag` | `params/gauge_wave_diagonal.par "n=16 16 16" t_end=0.25 write_fields=1` |
| `robust` | `params/robust_stability.par "n=16 16 16" "upper=0.5 0.5 0.5" t_end=0.25 write_fields=1` |

Each one is run serially (`bssn_serial`) and as 2 x 2 (`bssn_mpi`). After each restructure step the same runs are repeated, and `scripts/compare_fields.py runs/reference/<name> runs/now/<name> --tol 0` must report a maximum difference of 0. The `norms.csv` files must also be identical, since the serial build adds them up in the same order.

## 4. Acceptance checks

| AC | How it is run | Pass condition | Kind |
|---|---|---|---|
| AC1 | `ctest -R wave_convergence`: wave equation at n = 16, 32, 64; `convergence.py err_phi_L2` | both ratios in [14, 18] | regression |
| AC2 | `ctest -R parallel_match`: serial against `mpirun` at 1x1, 2x2, 4x2, 3x2 for wave, gauge wave (diagonal), robust stability, and 12 steps (t = 2M) of the puncture at 24^3 | `compare_fields.py --tol 0` prints max difference 0 for every case | regression |
| AC3 | `ctest -R gauge_wave_convergence`: nx = 50, 100, 200 to t = 1 | ratios of `err_alpha_L2` and `H_L2` in [14, 18] | regression |
| AC4 | `ctest -R gauge_wave_diag_convergence`: diagonal wave at n = 12, 24, 48 (new test) | same as AC3 | regression |
| AC5 | `params/robust_stability.par` (24^3, sigma = 0.1, t = 10); read `norms.csv` | `H_L2` at t = 10 not larger than at t = 0; no NaN | regression (about 1 min, in `ctest` with the label `slow`) |
| AC6 | `ctest -R unit` | every assert passes; the cases are listed in section 5 | unit |
| AC7 | `params/outer_pulse.par`: 32^3, box ±8, Gaussian bump in alpha of height 1e-3, run to t = 24 (three box crossings) | max of abs(alpha − 1) at the end is below 5e-5 (5% of the bump) | regression |
| AC8 | `OMP_NUM_THREADS=8 mpirun -np 1 --bind-to none build/bssn_mpi params/single_puncture.par` | no NaN; `p0_alpha` < 0.1 after the collapse; abs(`p0_alpha`(50) − `p0_alpha`(40)) < 0.01; abs(`p0_x`, `p0_y`, `p0_z`) < 0.1 dx | long run |
| AC9 | `single_puncture.par` with `n` = 48 and 64, `t_end=10`; `convergence.py` on `H_L2` with the two dx values | measured order = log(H48 / H64) / log(dx48 / dx64) ≥ 2 | long run |
| AC10 | `ctest -R stop_on_nan`: gauge wave with `cfl=5` on 2 ranks | exit code 2; `log.txt` says "stopped" once; both ranks wrote their last field file with the same step number | regression |
| AC11 | `scripts/run_single_pc.sh` switched to the puncture at 64^3, 10 steps | `runs/scaling/speedup.csv` has T(1), S(p), E(p), compute and communication time for each layout | long run |
| AC12 | `cmake --build build 2>&1 \| grep -c warning` on a clean build | 0 | build |

## 5. Unit test cases (AC6)

| Case | What is checked |
|---|---|
| `fd_exact` | `fd::d1`, `d2`, `d11`, `up` on 3D polynomials of degree up to 4 equal the exact derivative to 1e-10 relative; `fd::ko` gives 0 on polynomials up to degree 5 |
| `fd_order` | `fd::d1` on sin(x) at dx and dx/2: error ratio in [14, 18] |
| `block_sizes` | `make_block` for N = 10 to 100 split over 1 to 7 parts: sizes add up to N, offsets do not overlap, no part is smaller than NG |
| `adm_flat` | `adm_to_bssn` of the flat metric gives chi = 1, gt = delta, At = 0, trK = 0 |
| `adm_conformal` | `adm_to_bssn` of g = psi^4 delta with psi = 1.7 gives chi = psi^(-4) and gt = delta to 1e-14 |
| `extrapolate` | `fill_outer_ghosts` on a field that is a parabola in each direction gives the exact parabola in all ghosts, edges and corners included |
| `interp_exact` | `interpolate` on a cubic polynomial is exact to 1e-12 at random points |
| `owns_point` | over a split into 2 x 2 x 1 blocks, each of 1000 random points is owned by exactly one block |
| `puncture_point` | `puncture_point` at r = 1, M = 1 gives chi = 1 / 1.5^4 and alpha = 1 / 1.5^2 |

## 6. Order of testing

Phase 3 follows the design's change list. After each step:

1. the build has no warnings,
2. `ctest` passes,
3. the reference comparison (section 3) shows a difference of 0.

Only then is the step committed. New features (boundary, interpolation, tracker, puncture) get their unit tests in the same commit that adds them.

## 7. Test environment

- **Laptop A:** Fedora 44, GCC 16.2, Open MPI 5.0.9, CMake 4.3, Python 3.14 with NumPy and Matplotlib in `.venv`.
- **MPI runs:** always use `--bind-to none`. `ctest` also adds `--oversubscribe`.
- **Long runs:** the laptop is plugged in and nothing else heavy runs at the same time, so the timings are fair.
