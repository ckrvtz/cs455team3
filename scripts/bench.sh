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
# Run on an otherwise idle machine from a clean release build (make clean &&
# make, or make BACKEND=cuda), as ROADMAP §12 requires.
set -euo pipefail
W=${1:?usage: scripts/bench.sh W-A|W-B|W-C [runs]}
RUNS=${2:-3}
BIN=${BIN:-bin}
VERSION=${VERSION:-serial}
TAG=${TAG:-}
MACHINE_ID=${MACHINE_ID:-}
OUT_DIR=${OUT_DIR:-bench}
DATA=${DATA:-data/train.bin}
case "$W" in
  W-A) ARGS=(--config configs/small.cfg --max_steps 50 --batch_size 32) ;;
  W-B) ARGS=(--config configs/base.cfg --max_steps 20 --batch_size 32) ;;
  W-C) ARGS=(--config configs/smoke.cfg --max_steps 200 --batch_size 4) ;;
  *) echo "unknown workload '$W' (W-A, W-B or W-C)" >&2; exit 1 ;;
esac
if [[ ! "$RUNS" =~ ^[1-9][0-9]*$ ]]; then
  echo "runs must be a positive integer (got '$RUNS')" >&2; exit 1
fi
if [[ -n "$TAG" && ! "$TAG" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "TAG may contain only letters, digits, '.', '_' and '-' (got '$TAG')" >&2; exit 1
fi
if [[ ! -x "$BIN/bench" ]]; then
  echo "no $BIN/bench; build it first (make, or make BACKEND=cuda with BIN=bin/cuda-float)" >&2; exit 1
fi
OUT="$OUT_DIR/${VERSION}${TAG:+_$TAG}_${W}.csv"
EXTRA=()
if [[ -n "$MACHINE_ID" ]]; then EXTRA=(--machine_id "$MACHINE_ID"); fi
mkdir -p "$OUT_DIR"
for i in $(seq 1 "$RUNS"); do
  echo "== $W run $i/$RUNS -> $OUT"
  "$BIN/bench" "${ARGS[@]}" --train_data "$DATA" --version "$VERSION" "${EXTRA[@]}" --out "$OUT"
done
