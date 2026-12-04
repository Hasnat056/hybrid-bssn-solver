#!/usr/bin/env bash
# Regression checks, run by ctest (see test_plan.md, section 4):
#   source env.sh && ctest --test-dir build --output-on-failure
# Needs mpirun and the Python venv on PATH (source env.sh first).
set -euo pipefail
NAME=$1; BUILD=$2; SRC=$3
OUT="$BUILD/test_runs/$NAME"; rm -rf "$OUT"; mkdir -p "$OUT"
SERIAL="$BUILD/bssn_serial"; MPI="$BUILD/bssn_mpi"
MPIRUN=(mpirun --oversubscribe --bind-to none)
PY=python3; [ -x "$SRC/.venv/bin/python" ] && PY="$SRC/.venv/bin/python"
cd "$SRC"

# match NAME PARFILE ARGS...: serial run against MPI runs at the layouts of AC2.
match() {
  local name=$1 par=$2; shift 2
  "$SERIAL" "$par" "$@" out_dir="$OUT/$name/serial" > /dev/null
  for cfg in "1 1" "2 2" "4 2" "3 2"; do
    local ranks=${cfg% *} threads=${cfg#* } run="$OUT/$name/${cfg/ /x}"
    OMP_NUM_THREADS=$threads "${MPIRUN[@]}" -np "$ranks" "$MPI" "$par" "$@" out_dir="$run" > /dev/null
    local ok=0
    "$PY" scripts/compare_fields.py "$OUT/$name/serial" "$run" --tol 0 > "$run/compare.txt" || ok=1
    echo "$name ${cfg/ /x}: $(tail -1 "$run/compare.txt")"
    [ $ok -eq 0 ]
  done
}

# last_value RUN COLUMN: value of COLUMN in the last row of norms.csv
last_value() { "$PY" -c "import csv,sys; print(list(csv.DictReader(open(sys.argv[1])))[-1][sys.argv[2]])" "$1/norms.csv" "$2"; }

case $NAME in
  wave_convergence)        # AC1
    for n in 16 32 64; do OMP_NUM_THREADS=4 "$MPI" params/wave.par "n=$n $n $n" write_fields=0 out_dir="$OUT/n$n" > /dev/null; done
    "$PY" scripts/convergence.py err_phi_L2 "$OUT/n16" "$OUT/n32" "$OUT/n64" ;;

  parallel_match)          # AC2
    match wave params/wave.par "n=24 24 24" t_end=0.5
    match gauge_wave_diag params/gauge_wave_diagonal.par "n=16 16 16" t_end=0.25 write_fields=1
    match robust params/robust_stability.par "n=16 16 16" "upper=0.5 0.5 0.5" t_end=0.25 write_fields=1
    match puncture params/single_puncture.par "n=24 24 24" t_end=2 out_every=0 ;;   # 12 steps

  gauge_wave_convergence)  # AC3
    for n in 50 100 200; do w=$("$PY" -c "print(4/$n)")
      OMP_NUM_THREADS=2 "$MPI" params/gauge_wave.par "n=$n 4 4" "upper=0.5 $w $w" write_fields=0 out_dir="$OUT/n$n" > /dev/null; done
    "$PY" scripts/convergence.py err_alpha_L2 "$OUT/n50" "$OUT/n100" "$OUT/n200"
    "$PY" scripts/convergence.py H_L2 "$OUT/n50" "$OUT/n100" "$OUT/n200" ;;

  gauge_wave_diag_convergence)  # AC4
    for n in 12 24 48; do OMP_NUM_THREADS=4 "$MPI" params/gauge_wave_diagonal.par "n=$n $n $n" t_end=0.5 out_dir="$OUT/n$n" > /dev/null; done
    "$PY" scripts/convergence.py err_alpha_L2 "$OUT/n12" "$OUT/n24" "$OUT/n48"
    "$PY" scripts/convergence.py H_L2 "$OUT/n12" "$OUT/n24" "$OUT/n48" ;;

  robust_stability)        # AC5
    OMP_NUM_THREADS=4 "$MPI" params/robust_stability.par out_dir="$OUT/run" > /dev/null
    "$PY" - "$OUT/run/norms.csv" <<'EOF'
import csv, math, sys
rows = list(csv.DictReader(open(sys.argv[1])))
h0, h1 = float(rows[0]["H_L2"]), float(rows[-1]["H_L2"])
print(f"H_L2 at t=0: {h0:.3e}, at t={float(rows[-1]['time']):.1f}: {h1:.3e}")
sys.exit(0 if math.isfinite(h1) and h1 <= h0 else 1)
EOF
    ;;

  outer_pulse)             # AC7
    OMP_NUM_THREADS=4 "$MPI" params/outer_pulse.par write_fields=0 out_dir="$OUT/run" > /dev/null
    d=$(last_value "$OUT/run" dalpha_max)
    echo "max |alpha - 1| at the end: $d (must be below 5e-5)"
    "$PY" -c "import sys; sys.exit(0 if float('$d') < 5e-5 else 1)" ;;

  stop_on_nan)             # AC10
    set +e
    OMP_NUM_THREADS=1 "${MPIRUN[@]}" -np 2 "$MPI" params/gauge_wave.par cfl=5 t_end=20 diag_every=5 out_dir="$OUT/run" > /dev/null
    code=$?; set -e
    echo "exit code $code"
    [ "$code" -eq 2 ]
    [ "$(grep -c '^stopped' "$OUT/run/log.txt")" -eq 1 ]
    n0=$(ls "$OUT/run" | grep -c '_r0000.bin'); n1=$(ls "$OUT/run" | grep -c '_r0001.bin')
    [ "$n0" -eq 1 ] && [ "$n1" -eq 1 ]
    [ "$(ls "$OUT/run"/*_r0000.bin | sed 's/_r0000//')" = "$(ls "$OUT/run"/*_r0001.bin | sed 's/_r0001//')" ]
    echo "both ranks stopped at the same step" ;;

  *) echo "unknown test $NAME"; exit 2 ;;
esac
