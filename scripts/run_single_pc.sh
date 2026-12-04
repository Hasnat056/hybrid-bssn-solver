#!/usr/bin/env bash
# Single-PC timing baseline: the serial build for T(1), then the MPI+OpenMP
# build with several (ranks x threads) mixes, on the diagonal gauge wave.
# Usage: source env.sh && scripts/run_single_pc.sh [grid sizes...]   (default: 64 96)
# Results: runs/scaling/<N>/<config>/timings.csv, summary in runs/scaling/speedup.csv
set -euo pipefail
cd "$(dirname "$0")/.."
SIZES=("${@:-64 96}"); [ $# -eq 0 ] && SIZES=(64 96)
STEPS=${STEPS:-10}
CONFIGS=("1 1" "1 2" "1 4" "1 8" "1 12" "2 4" "2 6" "4 2" "4 3")
L=1.7320508075688772
for N in "${SIZES[@]}"; do
  base=(params/gauge_wave_diagonal.par "n=$N $N $N" "upper=$L $L $L" steps=$STEPS diag_every=1000000 write_fields=0)
  echo "== grid $N^3, $STEPS steps"
  build/bssn_serial "${base[@]}" out_dir=runs/scaling/$N/serial | tail -1
  for cfg in "${CONFIGS[@]}"; do set -- $cfg
    OMP_NUM_THREADS=$2 mpirun -np $1 --bind-to none build/bssn_mpi "${base[@]}" out_dir=runs/scaling/$N/${1}x${2} | tail -1 | sed "s/^/  ${1}x${2}: /"
  done
done
python scripts/speedup.py runs/scaling
