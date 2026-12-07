#!/bin/bash
#SBATCH --job-name=tslm-train
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=slurm-%x-%j.out
# train.sbatch: a resumable training run on the cluster (ROADMAP_MPI.md
# §4.7, M5.5/M5.6). Run build.sbatch first. Submit from the repository root
# (scripts/slurm/README.md), one rank per core (CPU) or per GPU (CUDA):
#   sbatch -p <PARTITION_CPU> -N 1 -n 8 --export=ALL,TRAIN_CONFIG=configs/small.cfg scripts/slurm/train.sbatch
#   sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,TRAIN_VERSION=mpi_cuda scripts/slurm/train.sbatch
# Without Slurm (HOSTFILE in cluster.env), run it with bash on a listed node;
# JOB_MINUTES is the time the run may take (there is no job time limit):
#   NODES=2 NP=8 JOB_MINUTES=120 TRAIN_CONFIG=configs/small.cfg bash scripts/slurm/train.sbatch
#   NODES=2 JOB_MINUTES=120 TRAIN_VERSION=mpi_cuda bash scripts/slurm/train.sbatch
# Variables:
#   TRAIN_VERSION   serial, cuda, mpi (default) or mpi_cuda, or the
#                   causal-tile CUDA builds cuda_causal / mpi_cuda_causal
#                   (D-M17; T-M5: GPU runs use these); serial, cuda and
#                   cuda_causal run one process, mpi one rank per task of
#                   the job, mpi_cuda one rank per GPU of the job's nodes,
#                   spread evenly over them (NP overrides either)
#   TRAIN_CONFIG    config file (default configs/small.cfg)
#   RUN_NAME        default <config name>-<version>-np<ranks>; the run is
#                   RUNS_DIR/RUN_NAME (out_dir = RUNS_DIR)
#   TRAIN_ARGS      further --key value overrides, word-split (for example
#                   "--max_steps 20000 --ckpt_every 250"); batch_size is per
#                   rank, so the global batch is batch_size x ranks
#   TRAIN_MARGIN_MIN minutes kept free at the end of the job for the final
#                   validation and checkpoint (default 10)
#   TRAIN_MINUTES   max_minutes itself, overriding the computation below
#                   (local dry runs, hostfile-mode runs; fractions allowed)
#   LAUNCH_TIMEOUT  seconds before the launch is killed; default under
#                   Slurm the job's time left minus 2 minutes, outside Slurm
#                   (max_minutes + TRAIN_MARGIN_MIN) x 60, rounded up
#   TRAIN_AUTO_REQUEUE 1: when the run stopped on its time budget, short of
#                   max_steps, and made progress, requeue this job (scontrol
#                   requeue) so it resumes; default 0 (resubmit by hand)
# max_minutes = the job's minutes left (squeue %L) - TRAIN_MARGIN_MIN, so the
# loop stops in time and writes ckpt_latest.bin (train.cpp checkpoints the
# step at which the budget runs out). Rank 0's clock decides (D-M7).
# Resume: if RUNS_DIR/RUN_NAME/ckpt_latest.bin exists the run continues from
# it (--resume; the same global batch, seed and seq_len are required, and
# log.csv rows after the checkpoint are dropped); if the run's log.csv
# already reached max_steps the job reports that and exits 0. Requeued and
# resubmitted jobs therefore pick up where the last one stopped. Note: a job
# killed before its first checkpoint (ckpt_every, or the budget stop)
# restarts from scratch.
# Data: DATA_DIR, staged to SCRATCH_LOCAL when that is set.
# shellcheck source=scripts/slurm/common.sh
. "${TSLM_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

TRAIN_VERSION=${TRAIN_VERSION:-mpi}
TRAIN_CONFIG=${TRAIN_CONFIG:-configs/small.cfg}
TRAIN_MARGIN_MIN=${TRAIN_MARGIN_MIN:-10}
TRAIN_AUTO_REQUEUE=${TRAIN_AUTO_REQUEUE:-0}
[ -f "$TRAIN_CONFIG" ] || die "TRAIN_CONFIG=$TRAIN_CONFIG not found"
bin=$(version_bin "$TRAIN_VERSION")/$(version_train "$TRAIN_VERSION")
[ -x "$bin" ] || die "$bin not found: run build.sbatch first"
case $TRAIN_VERSION in
    serial|cuda|cuda_causal) NP=1 ;;
    mpi) NP=$(job_ntasks) ;;
    *) NP=${NP:-$(( $(gpu_count) * $(job_nodes) ))}
       [ "$NP" -ge 1 ] || die "TRAIN_VERSION=$TRAIN_VERSION needs a GPU and none is visible" ;;
esac
# CUDA ranks are spread evenly over the job's nodes (one rank per GPU, D-M13).
NODES_ARG=()
case $TRAIN_VERSION in
    mpi_cuda|mpi_cuda_causal)
        if [ "$(job_nodes)" -gt 1 ] && [ $((NP % $(job_nodes))) -eq 0 ]; then NODES_ARG=("$(job_nodes)"); fi ;;
esac
cfg_name=$(basename "$TRAIN_CONFIG" .cfg)
RUN_NAME=${RUN_NAME:-$cfg_name-$TRAIN_VERSION-np$NP}
dir=$RUNS_DIR/$RUN_NAME
read -r -a extra <<< "${TRAIN_ARGS:-}"

if [ -n "${TRAIN_MINUTES:-}" ]; then
    max_minutes=$TRAIN_MINUTES
else
    left=$(minutes_left)
    max_minutes=$((left - TRAIN_MARGIN_MIN))
    [ "$max_minutes" -ge 1 ] || die "$left minutes left and a margin of $TRAIN_MARGIN_MIN leave no time to train"
fi
# Outside Slurm nothing ends the job, so the launch timeout follows the
# run's own budget: max_minutes plus the margin for the final validation and
# checkpoint (M5.6 found the 3600 s default killing longer runs). Under Slurm,
# or with LAUNCH_TIMEOUT set, launch_timeout decides as before.
if [ -z "${SLURM_JOB_ID:-}" ] && [ -z "${LAUNCH_TIMEOUT:-}" ]; then
    LAUNCH_TIMEOUT=$(awk -v m="$max_minutes" -v g="$TRAIN_MARGIN_MIN" 'BEGIN { t = (m + g) * 60; printf "%d", (t == int(t)) ? t : int(t) + 1 }')
    export LAUNCH_TIMEOUT
fi

job_header "train.sbatch: $TRAIN_VERSION, $NP rank(s), $TRAIN_CONFIG -> $dir, max_minutes $max_minutes${SLURM_RESTART_COUNT:+, restart $SLURM_RESTART_COUNT}"

# The last step in log.csv (0 without one) and the run's max_steps (manifest).
last_step() { if [ -f "$dir/log.csv" ]; then tail -n 1 "$dir/log.csv" | cut -d, -f1 | grep -E '^[0-9]+$' || echo 0; else echo 0; fi; }
resume=()
if [ -f "$dir/ckpt_latest.bin" ]; then
    want=$(sed -n 's/^max_steps=//p' "$dir/manifest.txt" 2>/dev/null || true)
    for ((i = 0; i < ${#extra[@]} - 1; i++)); do
        if [ "${extra[i]}" = --max_steps ]; then want=${extra[i + 1]}; fi
    done
    done_steps=$(last_step)
    if [ -n "$want" ] && [ "$done_steps" -ge "$want" ]; then
        echo "== $dir is complete: log.csv reached step $done_steps of max_steps $want; nothing to do"
        exit 0
    fi
    echo "== resuming $dir from ckpt_latest.bin (log.csv at step $done_steps)"
    resume=(--resume "$dir/ckpt_latest.bin")
else
    echo "== fresh run $dir"
fi
stage_data
before=$(last_step)

cmd=("$bin" --config "$TRAIN_CONFIG" --out_dir "$RUNS_DIR" --run_name "$RUN_NAME"
     --train_data "$TRAIN_BIN" --val_data "$VAL_BIN" --max_minutes "$max_minutes"
     "${resume[@]+"${resume[@]}"}" "${extra[@]+"${extra[@]}"}")
case $TRAIN_VERSION in serial|cuda|cuda_causal) direct=1 ;; *) direct=0 ;; esac
if [ "$NP" = 1 ] && [ "$direct" = 1 ]; then
    t=$(launch_timeout) || die "no launch timeout"
    run timeout -k 30 "$t" "${cmd[@]}"
else
    launch "$NP" "${NODES_ARG[@]+"${NODES_ARG[@]}"}" "${cmd[@]}"
fi

after=$(last_step)
want=$(sed -n 's/^max_steps=//p' "$dir/manifest.txt")
echo "== train.sbatch: $dir at step $after of $want (this job: steps $before -> $after)"
if [ "$after" -lt "$want" ]; then
    if [ "$TRAIN_AUTO_REQUEUE" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ] && [ "$after" -gt "$before" ]; then
        run scontrol requeue "$SLURM_JOB_ID"
    else
        echo "== not finished: submit train.sbatch again with the same RUN_NAME and settings to resume"
    fi
fi
