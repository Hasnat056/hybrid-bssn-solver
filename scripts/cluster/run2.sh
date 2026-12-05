#!/bin/bash
# Runs the solver on two laptops: rank 0 on this laptop, rank 1 on the Mac.
#
#   scripts/cluster/run2.sh PARFILE out_dir=runs/NAME [key=value ...]
#
# Both laptops need Open MPI 5.0.9 built from the same source in ~/bssn_pdc/openmpi
# (see README, "Two laptops"), and passwordless ssh to the Mac. Set the Mac's
# address and user name first, for example:
#   REMOTE_HOST=192.168.1.20 REMOTE_USER=name scripts/cluster/run2.sh ...
# Ports 10000-10999 are used because Fedora's firewall blocks port 1024.
# After the run the Mac's field files are copied back into the local out_dir.
set -e
REMOTE_HOST=${REMOTE_HOST:?set REMOTE_HOST to the IP address of the Mac}
export REMOTE_USER=${REMOTE_USER:?set REMOTE_USER to the user name on the Mac}
export LOCAL_ROOT=${LOCAL_ROOT:-$HOME/bssn_pdc}
export REMOTE_ROOT=${REMOTE_ROOT:-/Users/$REMOTE_USER/bssn_pdc}
LOCAL_THREADS=${LOCAL_THREADS:-12}
REMOTE_THREADS=${REMOTE_THREADS:-8}
SUBNET=${SUBNET:-${REMOTE_HOST%.*}.0/24}

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_CODE=$REMOTE_ROOT/code
PAR=$1; shift
OUT=""
for a in "$@"; do case $a in out_dir=*) OUT=${a#out_dir=} ;; esac; done
[ -n "$OUT" ] || { echo "give out_dir=runs/NAME"; exit 1; }

# The agent path must not contain spaces, so keep a copy next to Open MPI.
cp "$CODE/scripts/cluster/ssh_map.sh" "$LOCAL_ROOT/ssh_map.sh"
export PATH=$LOCAL_ROOT/openmpi/bin:$PATH

# Same parameter file on both sides (the Mac copy may be older).
rsync -q "$CODE/$PAR" "$REMOTE_USER@$REMOTE_HOST:$REMOTE_CODE/$PAR"
# The solver only creates out_dir on rank 0's laptop.
ssh -l "$REMOTE_USER" "$REMOTE_HOST" "mkdir -p '$REMOTE_CODE/$OUT'"

mpirun --prtemca plm_ssh_agent "$LOCAL_ROOT/ssh_map.sh" --prtemca plm_ssh_no_tree_spawn 1 \
  --mca pml ob1 --mca btl tcp,self --mca btl_tcp_if_include "$SUBNET" --mca btl_tcp_port_min_v4 10000 --mca btl_tcp_port_range_v4 1000 --prtemca oob_tcp_if_include "$SUBNET" --bind-to none \
  -np 1 --host localhost:1 --wdir "$CODE" \
    /usr/bin/env OMP_NUM_THREADS=$LOCAL_THREADS OMP_PROC_BIND=false "$CODE/build-cluster/bssn_mpi" "$PAR" "$@" \
  : -np 1 --host "$REMOTE_HOST:1" --wdir "$REMOTE_CODE" \
    /usr/bin/env OMP_NUM_THREADS=$REMOTE_THREADS "$REMOTE_CODE/build/bssn_mpi" "$PAR" "$@"

# Bring the Mac's field files (rank 1) back so the scripts see the whole grid.
rsync -aq "$REMOTE_USER@$REMOTE_HOST:$REMOTE_CODE/$OUT/" "$CODE/$OUT/" --include='fields_*_r*.bin' --exclude='*'
echo "done: $CODE/$OUT"
