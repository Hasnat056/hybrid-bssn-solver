// Tracked points (the punctures). Each update, the block that owns a point
// asks the physics for the values there (physics.probe), every rank gets the
// same values through one global sum, and the point moves with the first
// three values (its velocity) for one time step:
//   x <- x + dt * v(x)          (Euler step; design.md, section 6.6)
// The tracker never knows what the values mean.
//
// Reporting split (fixed in the P1 fixes, H4): column_values() reports
// the *post-move* position pos_, so a norms.csv row pairs time t_s with
// the position at t_s. The probe values in the same row (alpha, chi, ...)
// were measured at measured_at_, the *pre-move* position, because they
// were interpolated before the move; they are the values at time t_s at
// the position the puncture had at the start of the step. If a tracked
// point has no owning block, update() aborts instead of silently
// reporting zeros for it.
#pragma once
#include <string>
#include <vector>

#include "physics/physics.h"

class Tracker {
 public:
  explicit Tracker(const Physics& phys);
  bool empty() const { return pos_.empty(); }
  const std::vector<Point>& positions() const { return pos_; }

  // Measures the values at the current positions (ghosts of u must be
  // filled), then moves the points by dt (dt = 0: measure only).
  void update(const Physics& phys, const Block& b, const Fields& u, double dt);

  // For norms.csv: p<q>_x, p<q>_y, p<q>_z, then p<q>_<probe name> for the
  // probe values after the velocity. The positions are the post-move
  // positions (see the note above); the probe values were measured at
  // the pre-move position measured_at_.
  std::vector<std::string> column_names() const;
  std::vector<double> column_values() const;

 private:
  std::vector<std::string> names_;   // probe names
  std::vector<Point> pos_;           // current positions
  std::vector<Point> measured_at_;   // positions of the last measurement
  std::vector<double> values_;       // last probe values, names_.size() per point
};
