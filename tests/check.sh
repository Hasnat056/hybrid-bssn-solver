#!/usr/bin/env bash
# Automated checks, run by ctest from the build directory:  ctest --output-on-failure
# Needs mpirun and the Python venv on PATH (source env.sh first).
set -euo pipefail
NAME=$1; BUILD=$2; SRC=$3
OUT="$BUILD/test_runs/$NAME"; rm -rf "$OUT"; mkdir -p "$OUT"
SERIAL="$BUILD/bssn_serial"; MPI="$BUILD/bssn_mpi"
MPIRUN=(mpirun --oversubscribe --bind-to none)
PY=python3; [ -x "$SRC/.venv/bin/python" ] && PY="$SRC/.venv/bin/python"
cd "$SRC"

match() {  # match PARFILE "args..." RANKS THREADS
  local par=$1 ranks=$3 threads=$4; shift 2; local -a extra=("$@")
  "$SERIAL" "$par" "${ARGS[@]}" out_dir="$OUT/serial" > /dev/null
  OMP_NUM_THREADS=$threads "${MPIRUN[@]}" -np "$ranks" "$MPI" "$par" "${ARGS[@]}" out_dir="$OUT/mpi_${ranks}x${threads}" > /dev/null
  "$PY" scripts/compare_fields.py "$OUT/serial" "$OUT/mpi_${ranks}x${threads}" --tol 0
}

case $NAME in
  wave_convergence)
    for n in 16 32 64; do OMP_NUM_THREADS=4 "$MPI" params/wave.par "n=$n $n $n" write_fields=0 out_dir="$OUT/n$n" > /dev/null; done
    "$PY" scripts/convergence.py err_phi_L2 "$OUT/n16" "$OUT/n32" "$OUT/n64" ;;
  wave_parallel_match)
    ARGS=("n=24 24 24" t_end=0.5); match params/wave.par x 4 2 ;;
  gauge_wave_convergence)
    for n in 50 100 200; do w=$("$PY" -c "print(4/$n)")
      OMP_NUM_THREADS=2 "$MPI" params/gauge_wave.par "n=$n 4 4" "upper=0.5 $w $w" write_fields=0 out_dir="$OUT/n$n" > /dev/null; done
    "$PY" scripts/convergence.py err_alpha_L2 "$OUT/n50" "$OUT/n100" "$OUT/n200"
    "$PY" scripts/convergence.py H_L2 "$OUT/n50" "$OUT/n100" "$OUT/n200" ;;
  bssn_parallel_match)
    ARGS=("n=16 16 16" t_end=0.25 write_fields=1 diag_every=1000); match params/gauge_wave_diagonal.par x 4 2
    ARGS=("n=16 16 16" "upper=0.5 0.5 0.5" t_end=0.25 write_fields=1 diag_every=1000); match params/robust_stability.par x 3 2 ;;
  *) echo "unknown test $NAME"; exit 2 ;;
esac
