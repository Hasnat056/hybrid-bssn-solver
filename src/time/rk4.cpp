#include "time/rk4.h"


// u = u0 + c * k and acc += w * k, over the whole array. Ghost entries of k
// are always zero (rhs only writes owned points), so ghosts of u just get
// u0's ghosts back; they are refilled by the halo exchange before use.
static void axpy_stage(double* __restrict u, const double* __restrict u0, const double* __restrict k,
                       double* __restrict acc, double c, double w, size_t n) {
#pragma omp parallel for schedule(static)
  for (size_t q = 0; q < n; ++q) {
    acc[q] += w * k[q];
    u[q] = u0[q] + c * k[q];
  }
}

void RK4::step(Fields& u, double dt, const std::function<void(Fields&, Fields&)>& eval,
               const std::function<void(Fields&)>& after) {
  const size_t n = u.data.size();
  update.start();
  // P3 item 13: u0_ = u was a serial std::vector assignment (a single-
  // threaded memcpy over the whole state) followed by a separate parallel
  // loop zeroing acc_. Fuse both into one parallel loop: an element-wise
  // copy writes exactly the same values as the memcpy, and zeroing acc_
  // here is identical to zeroing it in its own loop. (Zeroing acc_ must
  // NOT be fused into axpy_stage instead: acc[q] += w*k[q] with acc[q]
  // starting at 0.0 would give 0 + (-0) = +0 where the original gives
  // -0 + ... — a sign-of-zero bit difference in the accumulated sum.)
#pragma omp parallel for schedule(static)
  for (size_t q = 0; q < n; ++q) {
    u0_.data[q] = u.data[q];
    acc_.data[q] = 0.0;
  }
  update.stop();

  const double c[3] = {0.5 * dt, 0.5 * dt, dt};  // where stages 2, 3, 4 are evaluated
  const double w[4] = {1.0, 2.0, 2.0, 1.0};      // weights of k1..k4

  for (int s = 0; s < 4; ++s) {
    eval(u, k_);
    update.start();
    if (s < 3) {
      axpy_stage(u.ptr(), u0_.ptr(), k_.ptr(), acc_.ptr(), c[s], w[s], n);
    } else {
      double* uu = u.ptr();
      const double* a = acc_.ptr();
      const double* k = k_.ptr();
      const double* u0 = u0_.ptr();
      const double h = dt / 6.0;
#pragma omp parallel for schedule(static)
      for (size_t q = 0; q < n; ++q) uu[q] = u0[q] + h * (a[q] + k[q]);
    }
    after(u);
    update.stop();
  }
}
