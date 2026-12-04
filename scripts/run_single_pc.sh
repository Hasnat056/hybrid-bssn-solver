#!/usr/bin/env bash
# Single-PC timing sweep (AC11): the serial build for T(1), then the
# MPI+OpenMP build with several (ranks x threads) layouts, on the single
# black hole for a fixed number of steps.
# Usage: source env.sh && scripts/run_single_pc.sh [grid sizes...]   (default: 64)
#        STEPS=20 scripts/run_single_pc.sh 64 96
# Results: runs/scaling/<N>/<layout>/timings.csv, summary in runs/scaling/speedup.csv
set -euo pipefail
cd "$(dirname "$0")/.."
SIZES=("$@"); [ $# -eq 0 ] && SIZES=(64)
STEPS=${STEPS:-10}
CONFIGS=("1 1" "1 2" "1 4" "1 8" "1 12" "2 4" "2 6" "4 2" "4 3")
for N in "${SIZES[@]}"; do
  base=(params/single_puncture.par "n=$N $N $N" steps=$STEPS diag_every=1000000 write_fields=0 out_every=0)
  echo "== grid $N^3, $STEPS steps"
  build/bssn_serial "${base[@]}" out_dir=runs/scaling/$N/serial | tail -1 | sed "s/^/  serial: /"
  for cfg in "${CONFIGS[@]}"; do set -- $cfg
    OMP_NUM_THREADS=$2 mpirun -np $1 --bind-to none build/bssn_mpi "${base[@]}" out_dir=runs/scaling/$N/${1}x${2} \
      | tail -1 | sed "s/^/  ${1}x${2}: /"
  done
done
python scripts/speedup.py runs/scaling
