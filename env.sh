# Source this file before building or running:  source env.sh
# Loads Open MPI (Fedora puts it behind environment modules) and the Python venv.
if [ -f /etc/profile.d/modules.sh ]; then . /etc/profile.d/modules.sh; fi
module load mpi/openmpi-x86_64 2>/dev/null || true
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/.venv/bin/activate" ]; then . "$HERE/.venv/bin/activate"; fi
export OMP_PROC_BIND=${OMP_PROC_BIND:-false}
