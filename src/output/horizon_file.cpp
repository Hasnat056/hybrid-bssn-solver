#include "output/horizon_file.h"

#include "core/par.h"

HorizonFile::HorizonFile(const std::string& out_dir, const HorizonParams& params, const double dx[3]) {
  cfg_.enabled = params.enabled;
  cfg_.rmax = params.rmax;
  cfg_.chi_max = params.chi_max;
  cfg_.chi_width = params.chi_width;
  cfg_.method = params.method;
  for (int d = 0; d < 3; ++d) dx_[d] = dx[d];
  if (par::rank() == 0) {
    f_ = std::fopen((out_dir + "/horizon.csv").c_str(), "w");
    if (!f_) par::abort("cannot write " + out_dir + "/horizon.csv");
  }
}

HorizonFile::~HorizonFile() {
  if (f_) std::fclose(f_);
}

int HorizonFile::record(int step, double t, std::vector<double>& values, const std::vector<Point>& centres) {
  par::sum(values);  // element-wise global sum, in place, on every rank
  last_ = bssn::horizon_surfaces_from_bins(values, cfg_, dx_, centres);
  if (par::rank() == 0) {
    if (!header_done_) {
      std::fprintf(f_, "step,time,surface,method,cx,cy,cz,r_h,R,area,M_irr,dTheta_dcoord,coord,"
                       "err_r_interp,err_r_bin,err_r_disc,err_r,err_R,err_M\n");
      header_done_ = true;
    }
    for (const auto& sf : last_) {
      std::fprintf(f_, "%d,%.10e,%s,%s,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%s,%.10e,%.10e,%.10e,"
                       "%.10e,%.10e,%.10e\n",
                   step, t, sf.id.c_str(), sf.method.c_str(), sf.centre[0], sf.centre[1], sf.centre[2], sf.r_h,
                   sf.R, sf.area, sf.m_irr, sf.dtheta_dcoord, sf.method == "chi" ? "chi" : "r", sf.err_r_interp,
                   sf.err_r_bin, sf.err_r_disc, sf.err_r, sf.err_R, sf.err_M);
    }
    std::fflush(f_);
  }
  return static_cast<int>(last_.size());
}
