// Classic fourth-order Runge-Kutta (Section 8 of the explainer).
// RK4 does not know the equations or how ghosts are filled: the caller
// passes both in as functions.
#pragma once
#include <functional>

#include "core/timer.h"
#include "mesh/grid.h"

class RK4 {
 public:
  RK4(int nvars, size_t npts) : u0_(nvars, npts), acc_(nvars, npts), k_(nvars, npts) {}

  // eval(u, k) must fill ghosts of u and compute k = F(u) on owned points.
  // after(u) applies pointwise fixes after each stage.
  void step(Fields& u, double dt,
            const std::function<void(Fields&, Fields&)>& eval,
            const std::function<void(Fields&)>& after);

  Timer update;  // time spent in the vector updates and after()

 private:
  Fields u0_, acc_, k_;  // with u itself: 4 copies of the state
};
