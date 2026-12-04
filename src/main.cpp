// Hybrid MPI/OpenMP BSSN solver. Usage:
//   mpirun -np P --bind-to none build/bssn_mpi PARFILE [key=value ...]
//   build/bssn_serial PARFILE [key=value ...]
// The five stages of a run are in driver/simulation.h.
#include "core/par.h"
#include "core/params.h"
#include "driver/simulation.h"

int main(int argc, char** argv) {
  par::init(&argc, &argv);
  int code = 0;
  {
    Simulation sim(Params::load(argc, argv));
    code = sim.run();
  }  // files are closed here, before MPI stops
  par::finalize();
  return code;
}
