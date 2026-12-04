// Tracked points (the punctures). Each update, the block that owns a point
// asks the physics for the values there (physics.probe), every rank gets the
// same values through one global sum, and the point moves with the first
// three values (its velocity) for one time step:
//   x <- x + dt * v(x)          (Euler step; design.md, section 6.6)
// The tracker never knows what the values mean.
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
  // probe values after the velocity; and the matching numbers from the
  // last update (position where they were measured).
  std::vector<std::string> column_names() const;
  std::vector<double> column_values() const;

 private:
  std::vector<std::string> names_;   // probe names
  std::vector<Point> pos_;           // current positions
  std::vector<Point> measured_at_;   // positions of the last measurement
  std::vector<double> values_;       // last probe values, names_.size() per point
};
