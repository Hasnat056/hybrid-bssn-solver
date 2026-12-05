#!/bin/bash
# mpirun uses this instead of plain ssh (plm_ssh_agent) to start the Open MPI
# daemon on the remote laptop. Open MPI always sends this laptop's install
# path, but the remote laptop keeps its copy under its own home folder
# (/home/<user> on Linux, /Users/<user> on macOS), so we swap the path.
# LOCAL_ROOT, REMOTE_ROOT and REMOTE_USER come from run2.sh.
args=()
for a in "$@"; do args+=("${a//$LOCAL_ROOT/$REMOTE_ROOT}"); done
exec /usr/bin/ssh -l "$REMOTE_USER" "${args[@]}"
