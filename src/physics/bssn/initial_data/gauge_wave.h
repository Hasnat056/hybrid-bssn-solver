// Apples with Apples gauge wave: flat space in wavy coordinates, with a
// known exact solution at every time. Travels along the unit vector n:
//   ds^2 = -H dt^2 + (delta_ij + (H - 1) n_i n_j) dx^i dx^j,
//   H = 1 - A sin(2 pi (n.x - t) / d)
// n = (1,0,0) is the standard 1D test; a diagonal n checks every direction
// and the mixed derivatives (the box must then be d / n_i long in each direction).
#pragma once
#include "core/params.h"

namespace bssn {

struct GaugeWave {
  double amp = 0.01;  // A  (gw_amp)
  double d = 1.0;     // wavelength along n  (gw_d)
  double n[3] = {1, 0, 0};  // unit direction  (gw_dir, normalised)
};

GaugeWave read_gauge_wave(const Params& p);

// All 24 BSSN variables of the exact solution at (x, y, z, t), including Gt^i.
void gauge_wave_point(const GaugeWave& gw, double x, double y, double z, double t, double* u);

}  // namespace bssn
