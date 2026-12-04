// Adds up the wall clock time spent in one kind of work (physics, halo,
// output, ...). Use start() and stop() around each piece of that work.
#pragma once
#include "core/par.h"

struct Timer {
  double total = 0;  // seconds, summed over all start/stop pairs
  void start() { t0_ = par::wtime(); }
  void stop() { total += par::wtime() - t0_; }

 private:
  double t0_ = 0;
};
