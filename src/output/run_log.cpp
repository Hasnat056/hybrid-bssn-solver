#include "output/run_log.h"

#include <vector>

#include "core/par.h"

RunLog::RunLog(const std::string& out_dir) : dir_(out_dir) {
  if (par::rank() == 0) {
    f_ = std::fopen((dir_ + "/log.txt").c_str(), "w");
    if (!f_) par::abort("cannot write " + dir_ + "/log.txt");
  }
}

RunLog::~RunLog() {
  if (f_) std::fclose(f_);
}

void RunLog::line(const std::string& s) {
  if (par::rank() != 0) return;
  std::printf("%s\n", s.c_str());
  file_only(s);
}

void RunLog::file_only(const std::string& s) {
  if (par::rank() != 0) return;
  std::fprintf(f_, "%s\n", s.c_str());
  std::fflush(f_);
}

void RunLog::timings(const RunTimes& m, double total_seconds) {
  const std::vector<double> mine = {static_cast<double>(par::rank()), m.loop, m.rhs, m.halo, m.halo_wait,
                                    m.halo_copy, m.bc, m.update, m.diag, m.io, m.bytes_sent, m.owned_points};
  const std::vector<double> all = par::gather(mine);
  if (par::rank() != 0) return;

  FILE* tf = std::fopen((dir_ + "/timings.csv").c_str(), "w");
  if (!tf) par::abort("cannot write " + dir_ + "/timings.csv");
  std::fprintf(tf, "rank,ranks,threads,steps,loop_s,rhs_s,halo_s,halo_wait_s,halo_copy_s,bc_s,update_s,diag_s,io_s,"
                   "bytes_sent,owned_points\n");
  const size_t w = mine.size();
  for (int r = 0; r < par::size(); ++r) {
    const double* x = &all[r * w];
    std::fprintf(tf, "%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.0f,%.0f\n", static_cast<int>(x[0]),
                 par::size(), par::num_threads(), m.steps, x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10],
                 x[11]);
  }
  std::fclose(tf);

  char buf[320];
  std::snprintf(buf, sizeof buf,
                "time loop %.3f s (rhs %.3f, halo %.3f [wait %.3f, copy %.3f], boundary %.3f, update %.3f, "
                "diag %.3f on rank 0), total %.3f s",
                m.loop, m.rhs, m.halo, m.halo_wait, m.halo_copy, m.bc, m.update, m.diag, total_seconds);
  line(buf);
}
