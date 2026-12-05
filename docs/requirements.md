# Requirements: Hybrid MPI/OpenMP BSSN Solver

CSC 440 Parallel and Distributed Computing, semester project.
Iteration 1, phase 1 (requirements). Version 1.1, 4 December 2026 (1.1: black hole box changed, see AC8).

## 1. Purpose

This document says what the solver has to do and how we will know it does it. It does not say how the code is built; that is the job of `design.md`. Every requirement has a number (FR for functional, NFR for non-functional, AC for acceptance), so the design, the tests and the report can point back to it.

The project is done in iterations. Iteration 1 is planned in full here, in a waterfall way: requirements, then design, then implementation, then verification. Later iterations are only listed at the end so that the design leaves room for them.

## 2. Background and scope

The solver evolves Einstein's equations in the BSSN form, using the chi version of the conformal factor, 4th-order finite differences in space and classic RK4 in time. The 3D grid is split into blocks, one per MPI process, and OpenMP threads share the work inside each block. The method itself is explained in `BSSN_Solver_Background_and_Approach.html`. (Note, 2026-12-05: that file is not in this repository, so this citation cannot be followed from the repo as it stands.)

The machines are three laptops on WiFi:

| Machine | CPU | Threads | Memory | OS |
|---|---|---|---|---|
| Laptop A | Intel i5-1235U (2 fast + 8 efficiency cores) | 12 | 15 GB | Fedora 44 |
| Laptop B | AMD Ryzen 5 (3rd gen, about 4 cores) | about 8 | to confirm | Ubuntu |
| Laptop C | Apple M2 (4 fast + 4 efficiency cores) | 8 | 16 GB | macOS |

Iteration 1 runs on laptop A only, but it must already build on all three (NFR3).

The test problems come in three tiers:

1. **Tier 1:** flat space tests with known answers, the gauge wave and the robust stability test from the Apples with Apples suite.
2. **Tier 2:** a single non-spinning black hole (puncture), evolved with the moving puncture gauge.
3. **Tier 3:** two black holes colliding head on, with the gravitational waves they send out.

Iteration 1 covers tiers 1 and 2. Tier 1 code already exists and passes its tests. In iteration 1 it is restructured to match the design and then checked again.

## 3. Functional requirements

**FR1. Parallel grid.** The solver works on a 3D Cartesian grid of N1 x N2 x N3 points. The grid is split into blocks over P MPI processes using a 3D process layout, and each process uses T OpenMP threads on its own block. P and T are chosen at run time. Each block keeps 3 ghost layers, which is the reach of the widest stencil.

**FR2. Serial build.** The same source also builds as a plain serial program with no MPI and no OpenMP. Its run time is T(1), the baseline for speedup.

**FR3. Parameters.** Every run is controlled by a text parameter file with one `key = value` per line. Any value can be overridden on the command line. All values used are written to the run log, so a run can be repeated.

**FR4. Boundaries.** Each direction is either periodic or has an outer boundary, set by a parameter. Tier 1 uses periodic boundaries. Tier 2 uses an outer boundary where outgoing waves leave the grid with little reflection (a Sommerfeld radiative condition).

**FR5. Tier 1 tests.**
- FR5.1 Gauge wave: flat space in wavy coordinates, travelling along x or along the diagonal, harmonic lapse, zero shift. The error against the exact solution is reported.
- FR5.2 Robust stability: flat space plus random noise of size about 1e-10 in all 24 variables, harmonic lapse. The noise must not depend on the number of processes.

**FR6. Tier 2 test: single black hole.**
- FR6.1 Initial data: one puncture of mass M at the origin, using the Brill-Lindquist conformal factor psi = 1 + M / (2 r), with zero extrinsic curvature.
- FR6.2 Gauge: 1+log lapse and Gamma-driver shift, both with advection terms (the "moving puncture" gauge). The starting lapse is psi^(-2).
- FR6.3 No grid point may sit exactly on the puncture.
- FR6.4 The puncture position is tracked during the run by following the shift.

**FR7. Output.** Every run writes:
- FR7.1 a log with the settings, the process layout and a short line per diagnostic step;
- FR7.2 L2 and max norms over time of the Hamiltonian, momentum and Gamma constraints, plus the test-specific errors or values. For tier 2 these are the lapse at the centre, the puncture position, and constraint norms taken only outside a radius r_mask around the puncture;
- FR7.3 field files with the grid values at chosen steps, one file per process, plus a script that joins them;
- FR7.4 per-process timings: total loop time, physics (RHS) time, halo exchange time split into MPI waiting and copying, and bytes sent.

**FR8. Analysis scripts.** Python scripts to check convergence order, compare two runs point by point, plot norms against time, make animations (MP4 or GIF) from field files, and compute speedup S(p) and efficiency E(p) from a timing sweep.

**FR9. Stop on failure.** If any norm becomes NaN or infinite, all processes stop together at the same step, write their last fields, and the run exits with a non-zero code.

## 4. Non-functional requirements

**NFR1. Same answer in parallel.** For the same parameters, the parallel program with any P x T gives field values that are bit for bit equal to the serial program. Only the norms may differ in the last digits, because sums are added in a different order across processes.

**NFR2. Accuracy.** The scheme is 4th order. On smooth problems, halving dx must reduce the error by a factor close to 16.

**NFR3. Portability.** The code builds with CMake on Fedora (GCC, Open MPI), Ubuntu (GCC, Open MPI) and macOS (Apple clang with libomp, or GCC from Homebrew, and Open MPI from Homebrew). It uses only C++17, MPI and OpenMP, with no other C++ libraries. SymPy is needed only to regenerate the kernels; the generated file is kept in git.

**NFR4. Measurable performance.** Timing output must be enough to compute T(1), T(p), S(p) = T(1) / T(p) and E(p) = S(p) / p, and to show for each process how much time went to computation and how much to communication.

**NFR5. Simple, modular code.** Each module has one job, which is written at the top of its header. Physics code never calls MPI, and the driver never knows about BSSN variables. There is no unneeded abstraction: if a plain function does the job, we use a plain function. A teammate who has read the explainer should be able to follow any file.

**NFR6. Reproducible runs.** Runs depend only on the parameters. The noise uses a seeded hash of the global grid position, not a random number generator, so it is the same for every process layout.

**NFR7. Memory.** One state of 24 variables uses 24 x 8 bytes per point, and RK4 keeps 4 copies, so a 128^3 grid needs about 1.6 GB plus ghost layers. This must fit on any one laptop.

## 5. Acceptance criteria

A requirement counts as done only when its acceptance check passes. Iteration 1 is done when all of these pass.

| No. | Check | Pass condition | Covers |
|---|---|---|---|
| AC1 | Wave equation at n = 16, 32, 64 | error ratio per halving between 14 and 18 | FR1, NFR2 |
| AC2 | Serial against parallel at P x T = 1x1, 2x2, 4x2, 3x2, for the wave equation, gauge wave, robust stability and single black hole (short runs) | maximum field difference exactly 0 | NFR1, FR1, FR2 |
| AC3 | Gauge wave along x, nx = 50, 100, 200, to t = 1 | ratio of alpha error and of the H constraint per halving between 14 and 18 | FR5.1, NFR2 |
| AC4 | Diagonal gauge wave | same ratios as AC3 | FR5.1 |
| AC5 | Robust stability with Kreiss-Oliger sigma = 0.1 to t = 10 | L2 of H at t = 10 not larger than at t = 0, and no NaN | FR5.2 |
| AC6 | Unit tests | finite difference stencils exact on polynomials up to degree 4; block sizes add up to N; ADM to BSSN conversion correct for a known metric; outer ghost filling correct | NFR5 |
| AC7 | Outer boundary: flat space with a small Gaussian pulse in the lapse | after the pulse has left the box, the leftover lapse change is below 5% of the starting pulse height | FR4 |
| AC8 | Single black hole, 64^3, box [-8M, 8M], to t = 50M | no NaN; the lapse at the centre drops below 0.1 and between t = 40M and 50M changes by less than 0.01; the puncture stays within 0.1 dx of the origin | FR6 |
| AC9 | Single black hole at 48^3 and 64^3, box [-8M, 8M], to t = 10M | measured convergence order of the H constraint outside r = 2M is at least 2 (puncture codes do not reach the full 4 near the puncture) | FR6, NFR2 |
| AC10 | Stop on failure: a run made to blow up (very large time step) | all processes stop at the same step, exit code non-zero | FR9 |
| AC11 | Timing sweep on laptop A: serial, then 1x1, 1x2, 1x4, 1x8, 2x4, 4x2, 2x6 on 64^3 | S(p), E(p) and the compute and communication split are written to a CSV file | NFR4 |
| AC12 | Clean build on laptop A with `-Wall -Wextra` | no warnings | NFR3, NFR5 |

AC8 is the long run, about 8 minutes at 1 x 8 on laptop A; AC9 takes about 3 minutes.

Change in v1.1 (during implementation): AC8 and AC9 first used the box [-16M, 16M]. That grid (dx about 0.5M) turned out too coarse to resolve the black hole, so the box was halved (design.md, section 6.1).

## 6. Constraints and assumptions

- The language is C++17, built with CMake 3.20 or newer.
- Open MPI must be the same version on all laptops (needed in iteration 2).
- Each laptop must be plugged in, with sleep turned off, during long runs.
- Units are geometric (G = c = 1) and all lengths are in units of M for tier 2.

## 7. Out of scope for iteration 1

These are left for later iterations, but the design must not block them:

- **Iteration 2:** a faster BSSN kernel; runs across the three laptops; block sizes weighted by each laptop's speed; build notes for Ubuntu and macOS.
- **Iteration 3:** the head-on collision (tier 3), with two punctures, gravitational wave extraction (Psi4) and an apparent horizon estimate. (Note, 2026-12-05: the head-on collision itself — two punctures in `params/head_on.par`, the movies and the horizon estimate in `scripts/` — is already implemented; Psi4 extraction is the part still outstanding.)
- **Iteration 4:** final timing study and the report.

Things we do not plan to do at all: mesh refinement, GPU code, checkpoint and restart. If a long run fails it is simply started again.
