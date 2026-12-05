#include "output/psi4_file.h"

#include "core/par.h"

Psi4File::Psi4File(const std::string& out_dir, const std::vector<std::string>& names) : names_(names) {
  if (par::rank() == 0) {
    f_ = std::fopen((out_dir + "/psi4.csv").c_str(), "w");
    if (!f_) par::abort("cannot write " + out_dir + "/psi4.csv");
  }
}

Psi4File::~Psi4File() {
  if (f_) std::fclose(f_);
}

void Psi4File::record(int step, double t, std::vector<double>& values) {
  par::sum(values);  // element-wise global sum, in place, on every rank
  if (par::rank() == 0) {
    if (!header_done_) {
      std::fprintf(f_, "step,time");
      for (const auto& name : names_) std::fprintf(f_, ",%s", name.c_str());
      std::fprintf(f_, "\n");
      header_done_ = true;
    }
    std::fprintf(f_, "%d,%.10e", step, t);
    for (double v : values) std::fprintf(f_, ",%.10e", v);
    std::fprintf(f_, "\n");
    std::fflush(f_);
  }
}
