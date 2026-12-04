# Test Report: Iteration 1

CSC 440 Parallel and Distributed Computing, semester project.
Iteration 1, phase 4 (verification). 4 December 2026.
Runs on laptop A (Fedora 44, i5-1235U, GCC 16.2, Open MPI 5.0.9), code at the commit that adds this report.

## 1. Summary

Eleven of the twelve acceptance checks pass. AC8 passes on stability and on the puncture position, but fails its last condition: the lapse at the puncture is still slowly falling at t = 50M, so it has not "settled" by our own definition. AC9 passes, but only after a change to how the constraint norm is measured, which is explained in section 3. Both points are carried into iteration 2.

| AC | Check | Result | Measured |
|---|---|---|---|
| AC1 | wave equation convergence | pass | ratios 15.83 and 15.96 (order 3.98, 4.00) |
| AC2 | serial equals parallel | pass | max difference 0 for wave, gauge wave, robust stability and black hole, at 1x1, 2x2, 4x2, 3x2 (also 8x1 and 2x2x2 by hand) |
| AC3 | 1D gauge wave convergence | pass | alpha error ratios 15.98, 16.00; H ratios 15.97, 15.98 |
| AC4 | diagonal gauge wave convergence | pass | alpha error ratios 15.72, 15.93; H ratios 15.52, 15.88 |
| AC5 | robust stability to t = 10 | pass | H_L2 from 5.98e-7 down to 3.75e-8 |
| AC6 | unit tests | pass | all cases of test_plan.md section 5 |
| AC7 | outer boundary pulse | pass | max abs(alpha − 1) from 8.19e-4 to 2.19e-6 at t = 24 (0.2% of the bump; limit 5%) |
| AC8 | black hole to t = 50M | **partly fails** | no NaN; puncture stays at the origin; lapse change between t = 40M and 50M is 0.017 (limit 0.01) |
| AC9 | black hole constraint convergence | pass | H order 2.18, momentum order 2.94 (limit 2) |
| AC10 | stop on NaN | pass | exit code 2, both ranks stopped and wrote step 10 |
| AC11 | timing sweep | pass | `runs/scaling/speedup.csv`, table in section 4 |
| AC12 | no compiler warnings | pass | 0 warnings on a clean build |

The restructure itself was checked against reference runs saved before any code change. After every step the fields and the serial `norms.csv` files of the wave, gauge wave (1D and diagonal) and robust stability runs were identical to the reference, both serial and with 4 ranks x 2 threads.

## 2. Single black hole (AC8)

The run used `params/single_puncture.par`: 64^3 points on [−8M, 8M]^3 (dx = 0.254M), 788 steps to t = 50M, 1 rank x 8 threads. It took 7 minutes 41 seconds.

The run is stable to the end, with no NaN. The tracked puncture position stays at the origin to within 1.4e-14, far below the limit of 0.1 dx = 0.025. The lapse at the puncture starts at 0.048 (the pre-collapsed value, interpolated), rises to about 0.31 near t = 5M while the slice adjusts, then falls back below 0.1 by t = 10M and to about 0.07 by t = 20M. At t = 50M the lapse along the x axis grows roughly linearly away from the puncture (0.08, 0.15, 0.23, 0.30, ...), and the shift points outward with a peak of about 0.21. This is the "trumpet" shape that the moving puncture gauge is known to reach.

The lapse at the puncture has not fully stopped changing, though. It goes from 0.0724 at t = 40M to 0.0550 at t = 50M, a change of 0.017, while AC8 asks for less than 0.01. The fall is slow and smooth (about 0.0017 per M), not an instability. Two causes are likely. First, the outer boundary is only 8M away, and gauge waves reflected there keep pushing the slice. Second, the value at the puncture is interpolated from grid points on both sides of a point where the lapse has a kink, so it is not very accurate. We did not change the criterion. Iteration 2 will repeat the run with the boundary further out at the same dx (96^3 on [−12M, 12M]^3, about 25 minutes), to see which cause it is.

The lapse on the middle plane is animated in `runs/ac8/lapse.mp4`, and the central lapse is plotted in `runs/ac8/central_lapse.png`.

## 3. Constraint convergence for the black hole (AC9) and a change to the norms

The first AC9 run gave an H order of −0.44: the constraint got larger, not smaller, on the finer grid. The time series showed why. H jumped from about 1e-4 to 5e-3 in the first few steps, and the jump was bigger at 64^3 than at 48^3. A jump that grows with resolution points to the outer boundary rather than the puncture. On the 3 outermost layers the second derivatives in H use the extrapolated ghosts, so the extrapolation error is divided by dx^2, and these points are evolved by the Sommerfeld condition, not by the BSSN equations. The constraint there does not measure how well BSSN is solved.

We therefore leave those 3 layers out of the constraint norms, as we already did for the sphere r < 2M around the puncture (design.md, section 6.7, v1.1). This changes only what is measured, not the evolution, and the tier 1 norms stay identical because they use periodic grids. With this change:

| Grid | dx | H_L2 at t = 10M | M1_L2 at t = 10M |
|---|---|---|---|
| 48^3 | 0.340 | 1.50e-3 | 9.01e-4 |
| 64^3 | 0.254 | 7.91e-4 | 3.80e-4 |
| order | | 2.18 | 2.94 |

Both pass the limit of 2. The H order is close to the limit, which is common for puncture runs, where the region near the puncture is not smooth.

## 4. Single-PC timing (AC11)

Black hole at 64^3, 10 steps, from `scripts/run_single_pc.sh`. T(1) is the serial build: 21.53 s.

| Layout | p | T(p) (s) | S(p) | E(p) | halo time | of which waiting |
|---|---|---|---|---|---|---|
| 1x1 | 1 | 21.66 | 0.99 | 0.99 | 0% | 0% |
| 1x2 | 2 | 12.40 | 1.74 | 0.87 | 0% | 0% |
| 1x4 | 4 | 7.82 | 2.75 | 0.69 | 0% | 0% |
| 1x8 | 8 | 5.45 | 3.95 | 0.49 | 0% | 0% |
| 2x4 | 8 | 6.21 | 3.47 | 0.43 | 21% | 20% |
| 4x2 | 8 | 6.77 | 3.18 | 0.40 | 28% | 26% |
| 1x12 | 12 | 4.66 | 4.62 | 0.38 | 0% | 0% |
| 2x6 | 12 | 5.45 | 3.95 | 0.33 | 26% | 25% |
| 4x3 | 12 | 5.41 | 3.98 | 0.33 | 26% | 24% |

On this laptop the best layout is 1 rank with all 12 threads (speedup 4.62). Adding MPI ranks on the same laptop costs 20% to 28% of the time in the halo exchange, and almost all of it is waiting, not copying (the copy part is below 1%). As noted in the README, this waiting comes from the ranks finishing their stages at different times on the mix of fast and slow cores, not from the size of the messages. Efficiency falls with more threads because the i5-1235U has only 2 fast cores, and 8 of the 12 threads land on the slower efficiency cores and on hyper-threads.

Inside one step at 1x8 (the AC8 run), the time goes to: right hand side 72%, RK4 update 15%, outer boundary 12%, diagnostics and tracking 3%.

## 5. Problems found during testing and fixed

1. **Box too small for the black hole resolution** (found while implementing): with dx = 0.5M the lapse near the puncture rose to about 0.75. The box was halved to [−8M, 8M] (requirements and design v1.1).
2. **`t_end` silently overrode `steps`**, so a "16 step" test ran 288 steps. Now `steps` wins when both are given.
3. **Kernel generation was not repeatable**: the order of some independent lines changed between SymPy runs. The dependency sort is now by name, so the generated file is the same every time.
4. **Constraint norms included the outer boundary layers** (section 3).
5. **A unit test had a wrong expected value** (∂y∂z of the test polynomial). The code was right and the test was corrected.
