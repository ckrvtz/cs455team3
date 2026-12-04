#!/usr/bin/env bash
# mpi_local.sh: launch an MPI program on this machine (the development
# container or a workstation; ROADMAP_MPI.md §4.1, §4.2). Cluster jobs use
# scripts/slurm/ instead.
#
#   scripts/mpi_local.sh -np 4 bin/mpi-float/train_mpi --config configs/smoke.cfg
#
# Runs: timeout -k 10 $MPI_TIMEOUT $MPIRUN [local flags] $MPIRUN_FLAGS <args...>
#   MPIRUN        launcher (default mpirun)
#   MPIRUN_FLAGS  extra launcher flags (word-split; default empty)
#   MPI_TIMEOUT   seconds before the whole job is killed (default 300), so a
#                 deadlock fails instead of hanging (CLAUDE.md §3, §10)
# Local flags, only for OpenMPI's mpirun (its --version says "Open MPI"):
#   --tag-output     every output line names its rank (D-M9)
#   --oversubscribe  more ranks than cores is allowed (container testing only;
#                    such runs are never timed, CLAUDE.md §2); never added
#                    inside a Slurm job (SLURM_JOB_ID set)
# When run as root (the container), the OpenMPI root-allow variables are set
# for this launch only. They never appear in code or in cluster scripts.
#
# Exit status: the launcher's; 124 if the timeout fired (reported on stderr).
set -u

MPIRUN=${MPIRUN:-mpirun}
MPIRUN_FLAGS=${MPIRUN_FLAGS:-}
MPI_TIMEOUT=${MPI_TIMEOUT:-300}

if [ $# -eq 0 ]; then
    echo "usage: scripts/mpi_local.sh -np N program [args...]" >&2
    exit 2
fi
if ! command -v "$MPIRUN" >/dev/null 2>&1; then
    echo "mpi_local.sh: launcher '$MPIRUN' not found (install OpenMPI or set MPIRUN=)" >&2
    exit 2
fi
case $MPI_TIMEOUT in
    ''|*[!0-9]*) echo "mpi_local.sh: MPI_TIMEOUT must be a whole number of seconds (got '$MPI_TIMEOUT')" >&2; exit 2 ;;
esac

local_flags=()
if "$MPIRUN" --version 2>/dev/null | grep -q "Open MPI"; then
    local_flags=(--tag-output)
    [ -z "${SLURM_JOB_ID:-}" ] && local_flags+=(--oversubscribe)
fi
if [ "$(id -u)" -eq 0 ]; then
    export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
fi

# shellcheck disable=SC2086  # MPIRUN_FLAGS is a list of flags
timeout -k 10 "$MPI_TIMEOUT" "$MPIRUN" "${local_flags[@]}" $MPIRUN_FLAGS "$@"
rc=$?
if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
    echo "mpi_local.sh: TIMEOUT: killed after ${MPI_TIMEOUT} s: $MPIRUN $*" >&2
    exit 124
fi
exit $rc
