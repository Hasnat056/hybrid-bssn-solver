# Iteration 1 Review

CSC 440 Parallel and Distributed Computing, semester project.
Iteration 1, phase 5 (hand-over). 4 December 2026.

## 1. What iteration 1 delivered

Iteration 1 went through requirements, design, implementation and verification in order, as planned. The tier 1 solver from before was restructured into modules with one job each (`core`, `mesh`, `time`, `driver`, `output`, `physics`), and tier 2, a single black hole, was added on top. The restructure did not change a single bit of the tier 1 output, which we checked after every step against runs saved before the work began. Eleven of the twelve acceptance checks pass, and the twelfth (AC8) passes except for how quickly the lapse settles (`test_report.md`).

## 2. What went well

Writing the design first paid off in a few places. The rule that physics never calls MPI meant the puncture, the outer boundary and the tracker could be added without touching the halo or the decomposition. Serial and parallel runs of the black hole matched bit for bit the first time they were compared, on every layout we tried, including 2 x 2 x 2 where every edge and corner of the outer boundary is shared between ranks. The reference comparison made the restructure safe: if anything had changed the arithmetic, we would have seen it at once.

Splitting `bssn.cpp` removed the second copy of the derivative code and made each piece short enough to read in one go. The speed did not change.

## 3. What did not go to plan

1. **The planned black hole grid was too coarse.** With dx = 0.5M the hole was not resolved. We found this in a short test run, halved the box and updated the requirements and design (v1.1). The lesson is that numerical choices in the design should be tried quickly before the design is signed off.
2. **The constraint norm included the outer boundary layers**, which made AC9 fail at first. The fix was to measure the norms on the BSSN points only. We wrote the reason down in the design and the test report, because changing a measurement after a test fails has to be justified openly.
3. **The lapse at the puncture has not settled by t = 50M** (AC8). We did not loosen the criterion. It goes to iteration 2.

## 4. Where the time goes

For the black hole at 64^3 on 1 rank x 8 threads, one step takes about 0.58 s: 72% right hand side, 15% RK4 update, 12% outer boundary, 3% diagnostics and tracking. The serial build needs about 1.8 microseconds per grid point per RK4 stage. The outer boundary share is high for such a thin part of the grid. The extrapolation loops walk the x faces with a stride, and the Sommerfeld loop recomputes the radius for every variable, so there is easy work to save there.

On this laptop several ranks are always slower than one rank with all threads, because the ranks wait for each other at every halo exchange (20% to 28% of the time). Across three laptops of different speeds this waiting will get worse, which is why weighted block sizes are in iteration 2.

## 5. Plan for iteration 2

In order of importance:

1. **Settle AC8:** rerun the black hole with the boundary further out at the same dx (96^3 on [−12M, 12M]^3), to see whether the drifting lapse comes from the near boundary.
2. **Faster kernel:** profile `rhs`, then try the obvious steps first: compute the derivatives of a whole row at once instead of point by point, and cut the boundary overhead. Keep bit-identical serial and parallel results.
3. **Builds on Ubuntu and macOS:** install the same Open MPI version on all three laptops, and add build notes.
4. **Weighted decomposition:** a per-rank speed factor in `make_block`, measured from a short calibration run on each laptop.
5. **Runs across the three laptops over WiFi:** strong scaling on the black hole, with the compute and communication split from `timings.csv`.

Tier 3 (head-on collision and Psi4) follows in iteration 3, as planned in the requirements. (Note, 2026-12-05: the head-on collision run itself — `params/head_on.par`, the movies and the horizon estimate — is already implemented; Psi4 extraction is what still follows.)
