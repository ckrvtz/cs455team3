#!/usr/bin/env bash
# b5_check.sh: run ROADMAP_CUDA.md B5 (integration and sign-off) on the GPU
# machine and collect one report (B5.1-B5.5; §6.2 items 3-6).
#
#   NVCC_CCBIN=/opt/gcc-14/bin/g++-14 scripts/b5_check.sh
#
# Stages (B5_STAGES, default "1 2 3 4 5"; each runs even if an earlier one
# failed, and its exit status, wall time and output go into the report):
#   1  make BACKEND=cuda test                  the whole suite (B5.1)
#   2  make BACKEND=cuda REAL=double test      double kernels + gradcheck (B5.2)
#   3  make BACKEND=cuda sanitize              memcheck, synccheck, racecheck (B5.3)
#   4  make equiv                              §10 protocol, serial vs CUDA,
#                                              with cross-build resume (B5.4;
#                                              needs the D-B9 sign-off first)
#   5  the apps in the CUDA build (B5.5): train_cuda (smoke preset), generate
#      (greedy and sampled), eval, bench (small preset, 13 steps), and the
#      CUDA double build's gradcheck. Their run directory is runs/b5/.
# B5_BACKEND=cpu runs the same stages with the serial builds instead (stage 3
# is skipped: CUDA only; stage 4 is EQUIV_B=cpu): a check of this script on a
# machine without a GPU. Environment for the CUDA builds: NVCC, NVCC_CCBIN,
# CUDA_ARCH, COMPUTE_SANITIZER (passed to make when set). JOBS: make -j.
#
# Writes runs/b5/report.txt: machine (CPU, nvidia-smi, nvcc, compute-sanitizer,
# git commit), then per stage the command, exit status, wall time and full
# output, then a summary table. Exits 0 only if every stage selected passed.
# Needs data/train.bin, data/val.bin and data/vocab_map.txt (stages 4, 5).
set -uo pipefail

B5_BACKEND=${B5_BACKEND:-cuda}
B5_STAGES=${B5_STAGES:-1 2 3 4 5}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 2)}
OUT=runs/b5
REPORT=$OUT/report.txt

case "$B5_BACKEND" in cpu|cuda) ;; *) echo "b5_check.sh: B5_BACKEND must be cpu or cuda (got '$B5_BACKEND')" >&2; exit 2 ;; esac
for s in $B5_STAGES; do
    case "$s" in 1|2|3|4|5) ;; *) echo "b5_check.sh: unknown stage '$s' in B5_STAGES" >&2; exit 2 ;; esac
done

unset MAKEFLAGS MFLAGS MAKELEVEL
VARS=()
if [ "$B5_BACKEND" = cuda ]; then
    VARS+=(BACKEND=cuda)
    [ -n "${NVCC:-}" ] && VARS+=("NVCC=$NVCC")
    [ -n "${NVCC_CCBIN:-}" ] && VARS+=("NVCC_CCBIN=$NVCC_CCBIN")
    [ -n "${CUDA_ARCH:-}" ] && VARS+=("CUDA_ARCH=$CUDA_ARCH")
    [ -n "${COMPUTE_SANITIZER:-}" ] && VARS+=("COMPUTE_SANITIZER=$COMPUTE_SANITIZER")
    BIN=bin/cuda-float TRAIN=$BIN/train_cuda GRADCHECK=bin/cuda-double/gradcheck
else
    BIN=bin TRAIN=bin/train_serial GRADCHECK=bin/release-double/gradcheck
fi

mkdir -p "$OUT"
: > "$REPORT"
say() { echo "$@" | tee -a "$REPORT"; }
section() { say ""; say "== $1"; }

section "machine"
say "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
say "git: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet HEAD -- 2>/dev/null || echo -dirty)"
say "cpu: $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //')"
say "backend: $B5_BACKEND, stages: $B5_STAGES, make vars: ${VARS[*]:-(none)}"
if [ "$B5_BACKEND" = cuda ]; then
    { nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>&1 || true; } | sed 's/^/gpu: /' | tee -a "$REPORT"
    { "${NVCC:-nvcc}" --version 2>&1 | tail -n 2 || true; } | sed 's/^/nvcc: /' | tee -a "$REPORT"
    { "${COMPUTE_SANITIZER:-compute-sanitizer}" --version 2>&1 | tail -n 1 || true; } | sed 's/^/compute-sanitizer: /' | tee -a "$REPORT"
fi

SUMMARY=()
FAIL=0
# run_stage <id> <title> <command...>: runs the command, logs it and its
# output, and records ok/FAIL with the wall time.
run_stage() {
    local id=$1 title=$2
    shift 2
    section "B5.$id $title"
    say "\$ $*"
    local t0 t1 rc
    t0=$(date +%s)
    "$@" 2>&1 | tee -a "$REPORT"
    rc=${PIPESTATUS[0]}
    t1=$(date +%s)
    local st=ok
    [ "$rc" -eq 0 ] || { st=FAIL; FAIL=1; }
    say "-- B5.$id exit $rc, $((t1 - t0)) s"
    SUMMARY+=("$(printf 'B5.%s  %-44s %-4s  %5d s' "$id" "$title" "$st" "$((t1 - t0))")")
}

# Stage 5: every app once, stopping at the first failure (each step needs the
# previous one's checkpoint).
apps_stage() {
    local run=$OUT/smoke ck=$OUT/smoke/ckpt_latest.bin bench_csv=$OUT/bench_${B5_BACKEND}_small.csv
    local gc_vars=(${VARS[@]+"${VARS[@]}"} REAL=double)
    rm -rf "${OUT:?}/smoke" "$bench_csv" "${bench_csv%.csv}.manifest.txt"
    set -e
    make -j"$JOBS" ${VARS[@]+"${VARS[@]}"} all
    make -j"$JOBS" "${gc_vars[@]}" all
    set -x
    "$TRAIN" --config configs/smoke.cfg --out_dir "$OUT" --run_name smoke
    "$BIN/generate" --ckpt "$ck" --prompt "Once upon a time" --greedy 1 --max_new 40
    "$BIN/generate" --ckpt "$ck" --prompt "Once upon a time" --temperature 0.8 --top_k 50 --seed 7
    "$BIN/eval" --ckpt "$ck"
    "$BIN/bench" --config configs/small.cfg --max_steps 13 --out "$bench_csv"
    "$GRADCHECK"
    { set +x; } 2>/dev/null
    echo "manifest device line: $(grep -m1 '^# device:' "$run/manifest.txt")"
    echo "eval samples: $(ls "$run"/samples_*.txt)"
    echo "bench row: $(tail -n 1 "$bench_csv")"
}

for s in $B5_STAGES; do
    case "$s" in
        1) run_stage 1 "full suite (make test)" make -j"$JOBS" ${VARS[@]+"${VARS[@]}"} test ;;
        2) run_stage 2 "double build + gradcheck (REAL=double test)" make -j"$JOBS" ${VARS[@]+"${VARS[@]}"} REAL=double test ;;
        3) if [ "$B5_BACKEND" = cuda ]; then
               run_stage 3 "sanitizers (make sanitize)" make -j"$JOBS" ${VARS[@]+"${VARS[@]}"} sanitize
           else
               section "B5.3 sanitizers: skipped (CUDA only)"
               SUMMARY+=("$(printf 'B5.3  %-44s %-4s' "sanitizers (make sanitize)" skip)")
           fi ;;
        4) EQ=(make equiv "EQUIV_B=$B5_BACKEND")
           [ -n "${NVCC:-}" ] && EQ+=("NVCC=$NVCC")
           [ -n "${NVCC_CCBIN:-}" ] && EQ+=("NVCC_CCBIN=$NVCC_CCBIN")
           [ -n "${CUDA_ARCH:-}" ] && EQ+=("CUDA_ARCH=$CUDA_ARCH")
           run_stage 4 "§10 protocol + cross-build resume (make equiv)" "${EQ[@]}" ;;
        5) run_stage 5 "apps (train, generate, eval, bench, gradcheck)" apps_stage ;;
    esac
done

section "summary ($B5_BACKEND)"
for r in "${SUMMARY[@]}"; do say "$r"; done
if [ "$FAIL" -eq 0 ]; then say "RESULT: PASS"; else say "RESULT: FAIL"; fi
say "report: $REPORT"
exit "$FAIL"
