#!/bin/bash
#SBATCH --job-name=tslm-bench
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
# bench.sbatch: the ROADMAP_MPI.md §7 benchmark grid on the cluster (§4.7,
# M5.4). Exclusive nodes; run build.sbatch (clean builds) first. Submit from
# the repository root (scripts/slurm/README.md), one rank per core:
#   sbatch -p <PARTITION_CPU> -N 1 -n 8 scripts/slurm/bench.sbatch
#   sbatch -p <PARTITION_CPU> -N 2 -n 16 --ntasks-per-node=8 scripts/slurm/bench.sbatch
#   sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,BENCH_VERSIONS="cuda mpi_cuda" scripts/slurm/bench.sbatch
# Without Slurm (HOSTFILE in cluster.env), run it with bash on a listed node:
#   NODES=2 NP=8 bash scripts/slurm/bench.sbatch
# For each version, workload and (MPI) world size and scaling mode,
# scripts/bench.sh with BIN, VERSION, NP, SCALING, TAG, MACHINE_ID, DATA,
# OUT_DIR and LAUNCH set here; rows go to
# <OUT_DIR>/<version>_<TAG>_<workload>[_np<N>_<scaling>].csv.
#   BENCH_VERSIONS   serial, cuda, mpi, mpi_cuda, cuda_causal,
#                    mpi_cuda_causal (default "serial mpi", plus "cuda
#                    mpi_cuda cuda_causal mpi_cuda_causal" when a GPU is
#                    visible: M5.4 measures both attention modes, D-M17).
#                    serial, cuda and cuda_causal run one process (§7 item
#                    7: one cluster core / GPU).
#   BENCH_WORKLOADS  default "W-A W-B" (ROADMAP §12)
#   BENCH_RUNS       runs per CSV (default 3, ROADMAP §12)
#   BENCH_SCALING    default "strong weak" (§7 items 4, 5)
#   BENCH_NPS        MPI world sizes (default 1, 2, 4, ... up to the job's
#                    tasks; mpi_cuda: up to the GPUs on the job's nodes). Strong
#                    scaling skips sizes that do not divide the global batch
#                    32 (T-M3).
#   BENCH_PLACEMENT  packed (default): fill each node with the job's tasks
#                    per node (CUDA versions: with one rank per GPU, D-M13)
#                    before using the next one; spread: one rank per node
#                    (needs nodes >= np; §7 item 6's comparison)
#   BENCH_ALLREDUCE  1 (default): also bench_allreduce for mpi and mpi_cuda
#                    (not mpi_cuda_causal: the allreduce does not depend on
#                    the attention mode) at each world size >= 2, to
#                    <OUT_DIR>/allreduce_<version>_<TAG>.csv
#   BENCH_OUT_DIR    default bench/ inside a Slurm job or in hostfile mode;
#                    runs/bench_dryrun otherwise (container dry runs are
#                    never recorded)
#   TAG              default CLUSTER_NAME
# MACHINE_ID, ROADMAP_MPI.md §7 item 1:
#   <cluster>:<nodes>n x <ranks per node>r:<CPU model>[:<GPU model>:<driver>]
# (commas removed: it is a CSV field). Rank binding (--bind-to core, or srun
# --cpu-bind=cores) comes from LAUNCHER_FLAGS in cluster.env. Training data:
# DATA_DIR, staged to SCRATCH_LOCAL when that is set.
# The *_causal versions are the ATTENTION=causal builds (bin/cuda-causal-float/,
# bin/mpi-cuda-causal-float/; D-M17, M3.6); their rows say so in the version
# column, and every speedup table built from them names the mode.
# shellcheck source=scripts/slurm/common.sh
. "${TSLM_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

NTASKS=$(job_ntasks)
NODES=$(job_nodes)
[ $((NTASKS % NODES)) -eq 0 ] || die "the job's $NTASKS tasks do not split evenly over $NODES nodes"
TPN=$((NTASKS / NODES))
GPUS=$(gpu_count)
default_versions="serial mpi"
if [ "$GPUS" -gt 0 ]; then default_versions="serial mpi cuda mpi_cuda cuda_causal mpi_cuda_causal"; fi
BENCH_VERSIONS=${BENCH_VERSIONS:-$default_versions}
BENCH_WORKLOADS=${BENCH_WORKLOADS:-W-A W-B}
BENCH_RUNS=${BENCH_RUNS:-3}
BENCH_SCALING=${BENCH_SCALING:-strong weak}
BENCH_PLACEMENT=${BENCH_PLACEMENT:-packed}
BENCH_ALLREDUCE=${BENCH_ALLREDUCE:-1}
TAG=${TAG:-$CLUSTER_NAME}
if cluster_job; then OUT_DIR=${BENCH_OUT_DIR:-bench}; else OUT_DIR=${BENCH_OUT_DIR:-runs/bench_dryrun}; fi
case $BENCH_PLACEMENT in packed|spread) ;; *) die "BENCH_PLACEMENT must be packed or spread (got '$BENCH_PLACEMENT')" ;; esac

CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //; s/,//g')
GPU_ID=""
if [ "$GPUS" -gt 0 ]; then
    GPU_ID=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i 0 | sed 's/, */:/; s/,//g')
fi

# Powers of two from 1 up to $1.
pow2_upto() { local n=1 out=""; while [ "$n" -le "$1" ]; do out="${out:+$out }$n"; n=$((n * 2)); done; echo "$out"; }
# Nodes used by $1 ranks of version $2 under BENCH_PLACEMENT; packed CUDA
# ranks fill each node's GPUs, one rank per GPU (D-M13), and share them only
# when the job has too few nodes (a local V3 dry run).
nodes_for() {
    local np=$1 tpn=$TPN n
    case $2 in *cuda|*cuda_causal) if [ "$GPUS" -gt 0 ]; then tpn=$GPUS; fi ;; esac
    if [ "$BENCH_PLACEMENT" = spread ]; then
        [ "$np" -le "$NODES" ] || die "BENCH_PLACEMENT=spread: $np ranks need $np nodes, the job has $NODES"
        echo "$np"
    else
        n=$(( (np + tpn - 1) / tpn ))
        echo $(( n < NODES ? n : NODES ))
    fi
}
machine_id() {  # <nodes> <ranks per node> <version>
    local id="$CLUSTER_NAME:${1}n x ${2}r:$CPU_MODEL"
    case $3 in *cuda|*cuda_causal) id="$id:$GPU_ID" ;; esac
    echo "$id"
}

job_header "bench.sbatch: versions '$BENCH_VERSIONS', workloads '$BENCH_WORKLOADS', $BENCH_RUNS runs, scaling '$BENCH_SCALING', placement $BENCH_PLACEMENT, $NTASKS tasks on $NODES node(s) -> $OUT_DIR"
stage_data
mkdir -p "$OUT_DIR"

pass=0 fail=0 failed=""
record() { if "$@"; then pass=$((pass + 1)); else fail=$((fail + 1)) failed="$failed [$*]"; fi; }
for v in $BENCH_VERSIONS; do
    bin=$(version_bin "$v")
    case $v in *cuda|*cuda_causal) [ "$GPUS" -gt 0 ] || die "version $v needs a GPU and none is visible" ;; esac
    [ -x "$bin/bench" ] || die "$bin/bench not found: run build.sbatch first"
    if [ "$v" = serial ] || [ "$v" = cuda ] || [ "$v" = cuda_causal ]; then
        for w in $BENCH_WORKLOADS; do
            echo "== $v $w (1 process)"
            t=$(launch_timeout) || die "no launch timeout"
            # NP= and LAUNCH=: one process even when the job's environment
            # sets NP (bench.sh would otherwise launch NP ranks).
            record env NP= LAUNCH= BIN="$bin" VERSION="$v" TAG="$TAG" MACHINE_ID="$(machine_id 1 1 "$v")" OUT_DIR="$OUT_DIR" \
                DATA="$TRAIN_BIN" timeout -k 30 "$t" scripts/bench.sh "$w" "$BENCH_RUNS"
        done
        continue
    fi
    if [ "$v" = mpi ]; then cap=$NTASKS; else cap=$(( GPUS * NODES < NTASKS ? GPUS * NODES : NTASKS )); fi
    for np in ${BENCH_NPS:-$(pow2_upto "$cap")}; do
        [ "$np" -le "$NTASKS" ] || { echo "== $v np $np: skipped (the job has $NTASKS tasks)"; continue; }
        nodes=$(nodes_for "$np" "$v")
        [ $((np % nodes)) -eq 0 ] || { echo "== $v np $np: skipped ($np ranks do not split evenly over $nodes nodes)"; continue; }
        launch_setup "$np" "$nodes"
        mid=$(machine_id "$nodes" $((np / nodes)) "$v")
        for s in $BENCH_SCALING; do
            for w in $BENCH_WORKLOADS; do
                if [ "$s" = strong ] && [ $((32 % np)) -ne 0 ]; then
                    echo "== $v $w np $np strong: skipped (global batch 32 does not divide by $np)"; continue
                fi
                echo "== $v $w np $np $s ($mid; LAUNCH=$LAUNCH_CMD${MPIRUN_FLAGS:+; MPIRUN_FLAGS=$MPIRUN_FLAGS})"
                record env BIN="$bin" VERSION="$v" NP="$np" SCALING="$s" TAG="$TAG" MACHINE_ID="$mid" OUT_DIR="$OUT_DIR" \
                    DATA="$TRAIN_BIN" LAUNCH="$LAUNCH_CMD" scripts/bench.sh "$w" "$BENCH_RUNS"
            done
        done
        if [ "$BENCH_ALLREDUCE" = 1 ] && [ "$np" -ge 2 ] && [ "$v" != mpi_cuda_causal ]; then
            echo "== $v bench_allreduce np $np ($mid)"
            record launch "$np" "$nodes" "$bin/bench_allreduce" --machine_id "$mid" \
                --out "$OUT_DIR/allreduce_${v}_${TAG}.csv"
        fi
    done
done
echo "== bench.sbatch: $pass passed, $fail failed; CSVs in $OUT_DIR"
if [ "$fail" -ne 0 ]; then echo "FAILED:$failed"; exit 1; fi
