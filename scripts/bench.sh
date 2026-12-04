#!/usr/bin/env bash
# bench.sh: run a ROADMAP §12 reference workload N times (default 3) with
# bin/bench, appending one row per run to bench/<version>[_<tag>]_<workload>.csv.
#
#   scripts/bench.sh W-A [runs]     small, 50 steps, B=32, T=256
#   scripts/bench.sh W-B [runs]     base,  20 steps, B=32, T=256
#   scripts/bench.sh W-C [runs]     smoke, 200 steps, B=4,  T=32
#
# Environment:
#   BIN         directory of the bench binary (default bin; CUDA: bin/cuda-float)
#   VERSION     CSV version column and file prefix (default serial; CUDA: cuda)
#   TAG         optional machine tag in the file name, so that one version
#               measured on two machines never shares a CSV (ROADMAP_CUDA.md
#               B6.4: the serial re-run on the GPU machine's CPU goes to
#               bench/serial_<tag>_W-*.csv, not the reference Xeon's file).
#               Letters, digits, '.', '_' and '-' only.
#   MACHINE_ID  optional --machine_id override (default: bench's own, which
#               names the CPU, and the GPU and driver in CUDA builds)
#   OUT_DIR     output directory (default bench)
#   DATA        training token file (default data/train.bin)
# MPI (ROADMAP_MPI.md §7, M2.4), all unset by default (a single process as
# before):
#   NP          world size; launches bench through LAUNCH and appends
#               _np<NP>_<SCALING> to the CSV name. BIN then defaults to
#               bin/mpi-float and VERSION to mpi (CUDA + MPI: set
#               BIN=bin/mpi-cuda-float VERSION=mpi_cuda).
#   SCALING     strong (default): the workload's global batch is kept, each
#               rank runs batch_size = batch / NP (NP must divide it; W-A/W-B:
#               32 / NP). weak: each rank runs the workload's batch, so the
#               global batch is batch x NP.
#   LAUNCH      launcher command, word-split, given the bench command after
#               it (default: scripts/mpi_local.sh -np $NP, which adds a
#               timeout, MPI_TIMEOUT, default here 3600 s). Inside a Slurm
#               job: LAUNCH=srun (the allocation sets the rank count). The
#               ranks column of each new row must equal NP; otherwise that
#               row is removed again and bench.sh fails.
# Run on an otherwise idle machine from a clean release build (make clean &&
# make, or make BACKEND=cuda), as ROADMAP §12 requires. Container and
# oversubscribed MPI runs are never recorded (ROADMAP_MPI.md §7 item 10).
set -euo pipefail
W=${1:?usage: scripts/bench.sh W-A|W-B|W-C [runs]}
RUNS=${2:-3}
NP=${NP:-}
SCALING=${SCALING:-strong}
if [[ -n "$NP" ]]; then
  if [[ ! "$NP" =~ ^[1-9][0-9]*$ ]]; then
    echo "NP must be a positive integer (got '$NP')" >&2; exit 1
  fi
  BIN=${BIN:-bin/mpi-float}
  VERSION=${VERSION:-mpi}
  export MPI_TIMEOUT=${MPI_TIMEOUT:-3600}
  LAUNCH=${LAUNCH:-scripts/mpi_local.sh -np $NP}
fi
BIN=${BIN:-bin}
VERSION=${VERSION:-serial}
TAG=${TAG:-}
MACHINE_ID=${MACHINE_ID:-}
OUT_DIR=${OUT_DIR:-bench}
DATA=${DATA:-data/train.bin}
case "$W" in
  W-A) CFG=small STEPS=50 BATCH=32 ;;
  W-B) CFG=base STEPS=20 BATCH=32 ;;
  W-C) CFG=smoke STEPS=200 BATCH=4 ;;
  *) echo "unknown workload '$W' (W-A, W-B or W-C)" >&2; exit 1 ;;
esac
SUFFIX=
if [[ -n "$NP" ]]; then
  case "$SCALING" in
    strong)
      if (( BATCH % NP != 0 )); then
        echo "SCALING=strong: $W's global batch $BATCH is not divisible by NP=$NP" >&2; exit 1
      fi
      BATCH=$((BATCH / NP)) ;;
    weak) ;;
    *) echo "SCALING must be strong or weak (got '$SCALING')" >&2; exit 1 ;;
  esac
  SUFFIX="_np${NP}_${SCALING}"
fi
ARGS=(--config "configs/$CFG.cfg" --max_steps "$STEPS" --batch_size "$BATCH")
if [[ ! "$RUNS" =~ ^[1-9][0-9]*$ ]]; then
  echo "runs must be a positive integer (got '$RUNS')" >&2; exit 1
fi
if [[ -n "$TAG" && ! "$TAG" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "TAG may contain only letters, digits, '.', '_' and '-' (got '$TAG')" >&2; exit 1
fi
if [[ ! -x "$BIN/bench" ]]; then
  echo "no $BIN/bench; build it first (make, make BACKEND=cuda with BIN=bin/cuda-float, or make COMM=mpi)" >&2; exit 1
fi
OUT="$OUT_DIR/${VERSION}${TAG:+_$TAG}_${W}${SUFFIX}.csv"
PREFIX=()
# shellcheck disable=SC2206  # LAUNCH is a command line, split into words on purpose
if [[ -n "$NP" ]]; then PREFIX=($LAUNCH); fi
# The ranks column (6) of the last row of $OUT.
last_ranks() { tail -n 1 "$OUT" | cut -d, -f6; }
EXTRA=()
if [[ -n "$MACHINE_ID" ]]; then EXTRA=(--machine_id "$MACHINE_ID"); fi
mkdir -p "$OUT_DIR"
for i in $(seq 1 "$RUNS"); do
  echo "== $W run $i/$RUNS -> $OUT${NP:+ ($NP ranks x batch $BATCH, $SCALING scaling)}"
  "${PREFIX[@]+"${PREFIX[@]}"}" "$BIN/bench" "${ARGS[@]}" --train_data "$DATA" --version "$VERSION" \
    ${EXTRA[@]+"${EXTRA[@]}"} --out "$OUT"
  if [[ -n "$NP" && "$(last_ranks)" != "$NP" ]]; then
    # bench appended exactly one row just now: take that row back out.
    echo "bench.sh: the new row of $OUT has ranks '$(last_ranks)', expected NP=$NP (check LAUNCH); row removed" >&2
    sed -i '$d' "$OUT"
    exit 1
  fi
done
