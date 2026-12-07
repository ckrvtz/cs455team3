# shellcheck shell=bash disable=SC2034  # TRAIN_BIN, VAL_BIN, MAKE_VARS are read by the jobs
# common.sh: sourced by every scripts/slurm/*.sbatch job (ROADMAP_MPI.md §4.7,
# M4.1). It is the only place that knows how jobs are launched; the job
# bodies stay the same whatever the survey (M5.1) finds, and a cluster
# without Slurm changes only launch and the job header.
#
# Two kinds of cluster:
#   Slurm     submit the jobs with sbatch; the geometry comes from SLURM_*.
#   hostfile  no scheduler: run the jobs with bash on the first node, and
#             mpirun starts the ranks over ssh on the nodes listed in
#             HOSTFILE (cluster.env; an OpenMPI hostfile, gitignored). The
#             job's geometry comes from NODES (default 1: this node only)
#             and NP (default CORES_PER_NODE x NODES). scripts/slurm/CLUSTER_INFO.md
#             describes the two-node cluster this mode was added for.
#
# Sourcing it:
#   - set -euo pipefail; cd to the repository root: TSLM_ROOT, else
#     SLURM_SUBMIT_DIR (submit from the root), else the current directory;
#   - loads CLUSTER_ENV (default scripts/slurm/cluster.env, gitignored) and
#     stops while an assignment still holds __FILL_ME__ or a parameter of
#     cluster.env.example is missing;
#   - `module load $MODULES` when MODULES is not empty;
#   - sets MAKE_VARS, the make variables from cluster.env (CUDA_ARCH, NVCC,
#     NVCC_CCBIN, MPICXX, each when not empty);
#   - hostfile mode (HOSTFILE not empty): checks LAUNCHER=mpirun and that
#     this node is listed, writes JOB_HOSTFILE (this node first, then the
#     next NODES-1 listed nodes; removed when the job exits) and exports
#     MPI_LOCAL_CLUSTER=1 (scripts/mpi_local.sh: no --oversubscribe, the
#     TSLM_* environment forwarded to the remote ranks).
# Functions:
#   run <cmd...>           echo "$ cmd", then run it
#   mk <make args...>      run make "${MAKE_VARS[@]}" <args>
#   job_header <title>     date, commit, cluster, host, Slurm geometry, CPU,
#                          compilers, OpenMPI, nvcc and GPUs. Job output may
#                          name hosts: it is never committed; README.md says
#                          what to copy back.
#   job_ntasks             SLURM_NTASKS, else NP, else CORES_PER_NODE x
#                          job_nodes in hostfile mode, else 2 (a local dry run)
#   job_nodes              SLURM_JOB_NUM_NODES, else NODES in hostfile mode,
#                          else 1
#   cluster_job            true inside a Slurm job or in hostfile mode (real
#                          cluster nodes: no oversubscription, real output
#                          directories)
#   gpu_count              GPUs visible on this node (0 without nvidia-smi)
#   minutes_left           whole minutes until the Slurm job ends (squeue
#                          %L); outside Slurm JOB_MINUTES, which is required
#   launch_timeout         seconds for one launch: LAUNCH_TIMEOUT, else the
#                          job's time left minus 2 minutes (Slurm), else
#                          JOB_MINUTES x 60 (outside Slurm), else 3600. Call it
#                          as t=$(launch_timeout) || die ...: a failure inside
#                          $(...) does not stop the caller by itself.
#   mpirun_flags <placement> [<np> <nodes>]
#                          MPIRUN_FLAGS for mpirun (scripts/mpi_local.sh,
#                          make test-mpi, make equiv): LAUNCHER_FLAGS when
#                          LAUNCHER=mpirun, --hostfile JOB_HOSTFILE in
#                          hostfile mode, plus, on more than one node,
#                            packed: nothing (mpirun fills the first node)
#                            spread: --map-by node (consecutive ranks on
#                                    different nodes)
#                            ppr:    --map-by ppr:<np/nodes>:node (exactly
#                                    np/nodes ranks on each of <nodes> nodes)
#   launch <np> [<nodes>] <cmd...>
#                          run cmd on np ranks with launch_timeout:
#                            srun:   timeout srun --label $LAUNCHER_FLAGS [-N nodes] -n np cmd
#                            mpirun: scripts/mpi_local.sh -np np cmd (adds
#                                    --tag-output and the timeout;
#                                    MPIRUN_FLAGS = mpirun_flags ppr)
#                          <nodes> is a number; leave it out to let the
#                          launcher place the ranks.
#   launch_setup <np> [<nodes>]
#                          the same launcher for scripts/bench.sh: sets
#                          LAUNCH_CMD (its LAUNCH) and exports MPIRUN_FLAGS
#                          and MPI_TIMEOUT
#   version_make <v>       make arguments of version v: serial, cuda, mpi,
#                          mpi_cuda (ROADMAP_MPI.md §7 item 7), and the
#                          causal-tile CUDA builds cuda_causal, mpi_cuda_causal
#                          (ATTENTION=causal, D-M17)
#   version_bin <v>        its release bin directory (bin, bin/cuda-float, ...)
#   version_train <v>      its training app (train_serial, train_cuda, ...)
#   stage_data             sets TRAIN_BIN and VAL_BIN: DATA_DIR/{train,val}.bin,
#                          or copies in SCRATCH_LOCAL on every node of the job
#                          (srun under Slurm, one mpirun rank per node in
#                          hostfile mode)
#   require_repo_data      make equiv (small) and scripts/bench.sh read
#                          data/{train,val}.bin: checks they exist (data/ may
#                          be a symlink to DATA_DIR)
# make test-mpi and make equiv always launch with OpenMPI's mpirun (through
# scripts/mpi_local.sh), which places the ranks inside the Slurm allocation,
# or on the JOB_HOSTFILE nodes in hostfile mode.
set -euo pipefail

TSLM_ROOT=${TSLM_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$TSLM_ROOT"
if [ ! -f Makefile ] || [ ! -f scripts/slurm/common.sh ]; then
    echo "common.sh: $TSLM_ROOT is not the repository root (submit from the root or set TSLM_ROOT)" >&2
    exit 2
fi

die() { echo "slurm job: $*" >&2; exit 2; }
run() { echo "\$ $*"; "$@"; }

CLUSTER_ENV=${CLUSTER_ENV:-scripts/slurm/cluster.env}
[ -f "$CLUSTER_ENV" ] || die "$CLUSTER_ENV not found: cp scripts/slurm/cluster.env.example scripts/slurm/cluster.env and fill it (scripts/slurm/README.md)"
if grep -nE '^[^#]*__FILL_ME__' "$CLUSTER_ENV" >&2; then
    die "$CLUSTER_ENV still holds __FILL_ME__ placeholders (lines above)"
fi
# shellcheck source=/dev/null
. "$CLUSTER_ENV"
for v in CLUSTER_NAME MODULES PARTITION_CPU PARTITION_GPU ACCOUNT QOS CORES_PER_NODE GPUS_PER_NODE GPU_GRES \
         CUDA_ARCH NVCC NVCC_CCBIN MPICXX LAUNCHER LAUNCHER_FLAGS HOSTFILE DATA_DIR RUNS_DIR SCRATCH_LOCAL; do
    [ -n "${!v+x}" ] || die "$CLUSTER_ENV does not set $v (see cluster.env.example)"
done
case $LAUNCHER in srun|mpirun) ;; *) die "LAUNCHER must be srun or mpirun (got '$LAUNCHER')" ;; esac
[[ $CLUSTER_NAME =~ ^[A-Za-z0-9._-]+$ ]] || die "CLUSTER_NAME may hold only letters, digits, '.', '_' and '-' (got '$CLUSTER_NAME'); it is the bench TAG"
[ -n "$RUNS_DIR" ] || die "RUNS_DIR must not be empty"
[[ $CORES_PER_NODE =~ ^[1-9][0-9]*$ ]] || die "CORES_PER_NODE must be a positive whole number (got '$CORES_PER_NODE')"
[[ $GPUS_PER_NODE =~ ^[0-9]+$ ]] || die "GPUS_PER_NODE must be a whole number (got '$GPUS_PER_NODE')"

if [ -n "$MODULES" ]; then
    type module >/dev/null 2>&1 || die "MODULES is set but there is no 'module' command"
    # shellcheck disable=SC2086  # a list of modules
    module load $MODULES
fi

MAKE_VARS=()
for v in CUDA_ARCH NVCC NVCC_CCBIN MPICXX; do
    if [ -n "${!v}" ]; then MAKE_VARS+=("$v=${!v}"); fi
done
mk() { run make "${MAKE_VARS[@]+"${MAKE_VARS[@]}"}" "$@"; }

# ---- hostfile mode (a cluster without a scheduler) ---------------------------
# The host names of a hostfile: the first word of each line, without comments.
hostfile_hosts() { sed -e 's/#.*//' "$1" | awk 'NF { print $1 }'; }
# This machine's IP addresses, space-separated with a leading and trailing
# space.
local_addrs() {
    local a
    a=$(hostname -I 2>/dev/null) || a=""
    if command -v ip >/dev/null 2>&1; then
        a="$a $(ip -o addr show 2>/dev/null | awk '{ sub(/\/.*/, "", $4); print $4 }' | tr '\n' ' ')"
    fi
    echo " $a "
}
# True if host $1 names this machine: one of its host names, or a name that
# resolves (getent, so /etc/hosts counts) to a loopback address or to one of
# its own addresses. The second test matters when the hostfile uses the
# /etc/hosts names and the machine's own hostname is something else (e.g.
# Fedora's default "fedora").
is_this_host() {
    case $1 in localhost|127.*|::1) return 0 ;; esac
    local n addrs ip
    for n in "$(hostname 2>/dev/null)" "$(hostname -s 2>/dev/null)" "$(hostname -f 2>/dev/null)"; do
        [ -n "$n" ] && [ "$1" = "$n" ] && return 0
    done
    addrs=$(local_addrs)
    for ip in $(getent ahosts "$1" 2>/dev/null | awk '{ print $1 }' | sort -u); do
        case $ip in 127.*|::1) return 0 ;; esac
        [[ $addrs == *" $ip "* ]] && return 0
    done
    return 1
}
JOB_HOSTFILE=""
if [ -n "$HOSTFILE" ]; then
    [ -n "${SLURM_JOB_ID:-}" ] && die "HOSTFILE is for a cluster without Slurm; leave it empty inside a Slurm job"
    [ "$LAUNCHER" = mpirun ] || die "HOSTFILE needs LAUNCHER=mpirun (got '$LAUNCHER')"
    [ -r "$HOSTFILE" ] || die "HOSTFILE=$HOSTFILE is not readable (cluster.env)"
    mapfile -t _hosts < <(hostfile_hosts "$HOSTFILE")
    [ ${#_hosts[@]} -ge 1 ] || die "HOSTFILE=$HOSTFILE lists no hosts"
    NODES=${NODES:-1}
    [[ $NODES =~ ^[1-9][0-9]*$ ]] || die "NODES must be a positive whole number (got '$NODES')"
    [ "$NODES" -le ${#_hosts[@]} ] || die "NODES=$NODES but HOSTFILE lists ${#_hosts[@]} host(s)"
    _self=-1
    for i in "${!_hosts[@]}"; do if is_this_host "${_hosts[i]}"; then _self=$i; break; fi; done
    [ "$_self" -ge 0 ] || die "this machine ($(hostname 2>/dev/null)) is not listed in HOSTFILE=$HOSTFILE: run the jobs on a listed node (rank 0 runs here and writes the run files)"
    # This node first (rank 0 and the run files stay here), then the others
    # in the listed order, NODES lines in all. awk reads all of its input and
    # counts the lines itself: a reader that stops early (head -n 0, awk's
    # exit) would SIGPIPE the writer, which set -o pipefail turns into a job
    # failure (exit 141; M5.2).
    JOB_HOSTFILE=$(mktemp "${TMPDIR:-/tmp}/tslm-hostfile.XXXXXX")
    trap 'rm -f "$JOB_HOSTFILE"' EXIT
    sed -e 's/#.*//' "$HOSTFILE" | awk -v h="${_hosts[_self]}" -v n=$((NODES - 1)) '
        NF && $1 == h && !self { self = $0 }
        NF && $1 != h && c < n { other[++c] = $0 }
        END { print self; for (i = 1; i <= c; i++) print other[i] }' > "$JOB_HOSTFILE"
    export MPI_LOCAL_CLUSTER=1
    unset _hosts _self i
fi

have_gpu() { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; }
gpu_count() { if have_gpu; then nvidia-smi -L | grep -c '^GPU'; else echo 0; fi; }
job_nodes() {
    if [ -n "${SLURM_JOB_NUM_NODES:-}" ]; then echo "$SLURM_JOB_NUM_NODES"
    elif [ -n "$JOB_HOSTFILE" ]; then echo "$NODES"
    else echo 1; fi
}
job_ntasks() {
    if [ -n "${SLURM_NTASKS:-}" ]; then echo "$SLURM_NTASKS"
    elif [ -n "${NP:-}" ]; then echo "$NP"
    elif [ -n "$JOB_HOSTFILE" ]; then echo $((CORES_PER_NODE * NODES))
    else echo 2; fi
}
cluster_job() { [ -n "${SLURM_JOB_ID:-}" ] || [ -n "$JOB_HOSTFILE" ]; }

minutes_left() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        local left d=0 h=0 m=0 s=0 p
        left=$(squeue -h -j "$SLURM_JOB_ID" -o %L) || die "squeue cannot report the time left of job $SLURM_JOB_ID"
        case $left in UNLIMITED|NOT_SET|INVALID|"") die "job $SLURM_JOB_ID has no time limit ('$left'); submit with --time" ;; esac
        if [[ $left == *-* ]]; then d=${left%%-*}; left=${left#*-}; fi
        IFS=: read -r -a p <<< "$left"
        case ${#p[@]} in
            3) h=${p[0]} m=${p[1]} s=${p[2]} ;;
            2) m=${p[0]} s=${p[1]} ;;
            1) s=${p[0]} ;;
            *) die "cannot parse squeue's time left '$left'" ;;
        esac
        echo $(( (10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s) / 60 ))
    else
        [ -n "${JOB_MINUTES:-}" ] || die "outside Slurm, set JOB_MINUTES (the minutes this job may take)"
        echo "$JOB_MINUTES"
    fi
}

launch_timeout() {
    if [ -n "${LAUNCH_TIMEOUT:-}" ]; then echo "$LAUNCH_TIMEOUT"
    elif [ -n "${SLURM_JOB_ID:-}" ]; then
        local m; m=$(minutes_left) || exit 2; echo $(( m > 3 ? (m - 2) * 60 : 60 ))
    elif [ -n "${JOB_MINUTES:-}" ]; then
        [[ $JOB_MINUTES =~ ^[1-9][0-9]*$ ]] || { echo "JOB_MINUTES must be a positive whole number (got '$JOB_MINUTES')" >&2; exit 2; }
        echo $((JOB_MINUTES * 60))
    else echo 3600; fi
}

mpirun_flags() {
    local placement=$1 np=${2:-} nodes=${3:-} f=""
    [ "$LAUNCHER" = mpirun ] && f=$LAUNCHER_FLAGS
    if [ -n "$JOB_HOSTFILE" ]; then f="${f:+$f }--hostfile $JOB_HOSTFILE"; fi
    case $placement in
        packed) ;;
        spread) if [ "$(job_nodes)" -gt 1 ]; then f="${f:+$f }--map-by node"; fi ;;
        ppr)
            if [ -n "$nodes" ] && [ "$(job_nodes)" -gt 1 ]; then
                [ $((np % nodes)) -eq 0 ] || die "$np ranks do not split evenly over $nodes nodes"
                f="${f:+$f }--map-by ppr:$((np / nodes)):node"
            fi ;;
        *) die "mpirun_flags: placement must be packed, spread or ppr (got '$placement')" ;;
    esac
    echo "$f"
}

launch_setup() {
    local np=$1 nodes=${2:-} t
    t=$(launch_timeout) || die "no launch timeout (see the message above)"
    if [ "$LAUNCHER" = srun ]; then
        LAUNCH_CMD="timeout -k 30 $t srun --label $LAUNCHER_FLAGS${nodes:+ -N $nodes} -n $np"
    else
        MPIRUN_FLAGS=$(mpirun_flags ppr "$np" "$nodes")
        export MPIRUN_FLAGS MPI_TIMEOUT=$t
        LAUNCH_CMD="scripts/mpi_local.sh -np $np"
    fi
}

launch() {
    local np=$1 nodes=""; shift
    if [[ ${1:-} =~ ^[0-9]+$ ]]; then nodes=$1; shift; fi
    (
        launch_setup "$np" "$nodes"
        read -r -a pre <<< "$LAUNCH_CMD"
        if [ "$LAUNCHER" = mpirun ]; then echo "(MPIRUN_FLAGS='$MPIRUN_FLAGS' MPI_TIMEOUT=$MPI_TIMEOUT)"; fi
        run "${pre[@]}" "$@"
    )
}

version_make() {
    case $1 in
        serial) echo "" ;; cuda) echo "BACKEND=cuda" ;; mpi) echo "COMM=mpi" ;; mpi_cuda) echo "BACKEND=cuda COMM=mpi" ;;
        cuda_causal) echo "BACKEND=cuda ATTENTION=causal" ;; mpi_cuda_causal) echo "BACKEND=cuda COMM=mpi ATTENTION=causal" ;;
        *) die "unknown version '$1' (serial, cuda, mpi, mpi_cuda, cuda_causal, mpi_cuda_causal)" ;;
    esac
}
version_bin() {
    case $1 in
        serial) echo bin ;; cuda) echo bin/cuda-float ;; mpi) echo bin/mpi-float ;; mpi_cuda) echo bin/mpi-cuda-float ;;
        cuda_causal) echo bin/cuda-causal-float ;; mpi_cuda_causal) echo bin/mpi-cuda-causal-float ;;
        *) die "unknown version '$1' (serial, cuda, mpi, mpi_cuda, cuda_causal, mpi_cuda_causal)" ;;
    esac
}
version_train() {
    case $1 in
        serial) echo train_serial ;; cuda|cuda_causal) echo train_cuda ;; mpi) echo train_mpi ;;
        mpi_cuda|mpi_cuda_causal) echo train_mpi_cuda ;;
        *) die "unknown version '$1' (serial, cuda, mpi, mpi_cuda, cuda_causal, mpi_cuda_causal)" ;;
    esac
}

stage_data() {
    local f
    for f in train.bin val.bin; do [ -f "$DATA_DIR/$f" ] || die "$DATA_DIR/$f not found (DATA_DIR in $CLUSTER_ENV)"; done
    if [ -z "$SCRATCH_LOCAL" ]; then
        TRAIN_BIN=$DATA_DIR/train.bin VAL_BIN=$DATA_DIR/val.bin
        return
    fi
    local dst=$SCRATCH_LOCAL/tslm-data-${SLURM_JOB_ID:-local}
    local nodes; nodes=$(job_nodes)
    if [ "$nodes" -gt 1 ]; then
        local copy="mkdir -p '$dst' && cp '$DATA_DIR/train.bin' '$DATA_DIR/val.bin' '$dst/'"
        if [ -n "${SLURM_JOB_ID:-}" ]; then
            run srun -N "$nodes" --ntasks-per-node=1 bash -c "$copy"
        elif [ -n "$JOB_HOSTFILE" ]; then
            # One rank per node; DATA_DIR must be readable on every node.
            run env MPIRUN_FLAGS="$(mpirun_flags packed) --map-by ppr:1:node" MPI_TIMEOUT=3600 \
                scripts/mpi_local.sh -np "$nodes" bash -c "$copy"
        else
            die "SCRATCH_LOCAL staging on $nodes nodes needs a Slurm job or a HOSTFILE"
        fi
    else
        run mkdir -p "$dst"
        run cp "$DATA_DIR/train.bin" "$DATA_DIR/val.bin" "$dst/"
    fi
    TRAIN_BIN=$dst/train.bin VAL_BIN=$dst/val.bin
}

require_repo_data() {
    local f
    for f in data/train.bin data/val.bin; do
        [ -f "$f" ] || die "$f not found; scripts/bench.sh and make equiv read data/: ln -s \"$DATA_DIR\" data (data/ is gitignored)"
    done
}

job_header() {
    echo "==== $1"
    echo "date:     $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local dirty=""; git diff --quiet HEAD -- 2>/dev/null || dirty="-dirty"
    echo "commit:   $(git rev-parse HEAD 2>/dev/null || echo unknown)$dirty"
    echo "cluster:  $CLUSTER_NAME ($CLUSTER_ENV)"
    echo "host:     $(hostname 2>/dev/null || echo '?')${SLURM_JOB_NODELIST:+, nodes $SLURM_JOB_NODELIST}"
    if [ -n "$JOB_HOSTFILE" ]; then
        echo "hostfile: $HOSTFILE; nodes $(job_nodes) of $(hostfile_hosts "$HOSTFILE" | wc -l), tasks $(job_ntasks) (no scheduler)"
    else
        echo "slurm:    job ${SLURM_JOB_ID:-none}, nodes $(job_nodes), tasks ${SLURM_NTASKS:-unset}, tasks/node ${SLURM_NTASKS_PER_NODE:-unset}, cpus/task ${SLURM_CPUS_PER_TASK:-unset}, partition ${SLURM_JOB_PARTITION:-none}"
    fi
    echo "cpu:      $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: //'), $(nproc 2>/dev/null || echo '?') cores visible"
    echo "g++:      $(g++ --version 2>/dev/null | head -n 1 || echo 'not available')"
    echo "mpicxx:   $(${MPICXX:-mpicxx} --version 2>/dev/null | head -n 1 || echo 'not available')"
    echo "openmpi:  $(ompi_info --version 2>/dev/null | head -n 1 || echo 'ompi_info not available')"
    echo "launcher: $LAUNCHER $LAUNCHER_FLAGS"
    echo "nvcc:     $(${NVCC:-nvcc} --version 2>/dev/null | tail -n 1 || echo 'not available')"
    if have_gpu; then
        nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null |
            sed 's/^/gpu:      /'
    else
        echo "gpu:      none visible"
    fi
    echo "===="
}
