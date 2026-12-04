// log.txt (settings, one line per diagnostic step, timing summary) and
// timings.csv (one row per rank). Rank 0 writes both; other ranks only take
// part in gathering the timings.
#pragma once
#include <cstdio>
#include <string>

// Times and counts of one rank for the whole time loop, in seconds.
struct RunTimes {
  int steps = 0;
  double loop = 0;     // the whole time loop
  double rhs = 0;      // physics right hand side
  double halo = 0;     // ghost exchange, all of it
  double halo_wait = 0;  // ... waiting in MPI_Waitall
  double halo_copy = 0;  // ... packing, unpacking, periodic copies
  double bc = 0;       // outer ghosts and outer boundary right hand side
  double update = 0;   // RK4 vector updates and after_update
  double diag = 0;     // norms and tracked points
  double io = 0;       // field files
  double bytes_sent = 0;
  double owned_points = 0;
};

class RunLog {
 public:
  explicit RunLog(const std::string& out_dir);
  ~RunLog();
  // Writes s to log.txt and prints it (rank 0 only; other ranks do nothing).
  void line(const std::string& s);
  // Writes s to log.txt only.
  void file_only(const std::string& s);
  // Gathers every rank's times (all ranks must call this), writes
  // timings.csv and a summary line.
  void timings(const RunTimes& mine, double total_seconds);

 private:
  std::string dir_;
  FILE* f_ = nullptr;
};
