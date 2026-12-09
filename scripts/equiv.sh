#!/usr/bin/env bash
# equiv.sh: ROADMAP §10 cross-version protocol, serial vs another build
# (ROADMAP_CUDA.md §6.2 item 4; B0.5 tooling, B5.4 the real run; the MPI
# sides ROADMAP_MPI.md §6.3, M2.3).
#
#   scripts/equiv.sh            serial vs CUDA (run on the GPU machine)
#   make equiv                  the same, through make
#   EQUIV_B=cpu make equiv      serial vs serial: a check of the tooling, every
#                               error must be exactly 0
#   make equiv EQUIV_B=mpi EQUIV_NP=4
#                               serial at global batch EQUIV_GB vs EQUIV_NP
#                               ranks of the serial+MPI build at batch
#                               EQUIV_GB / EQUIV_NP each
#   make equiv EQUIV_B=mpi_cuda EQUIV_NP=2
#                               the same against the CUDA+MPI build (one rank
#                               per GPU; from M3.1)
#
# For each preset (EQUIV_PRESETS, default "smoke small"), with the preset's
# config, seed and data:
#   1. step 0: bin/dump_step in both builds writes the batch, the loss and every
#      gradient tensor (runs/equiv/<preset>_{a,b}.tsgd); bin/compare_tensors
#      checks loss rel < 1e-4 and every gradient rel-L2 < 1e-3, and that both
#      dumps saw the same config and batch;
#   2. EQUIV_STEPS (default 100) training steps in both builds (run dirs
#      runs/equiv/<preset>_{a,b}/, validation at the last step only); the
#      final val losses (log.csv) must agree within 1% relative. Both runs
#      also checkpoint at step EQUIV_STEPS - 10;
#   3. cross-build resume (EQUIV_CKPT=1, the default; ROADMAP_CUDA §6.2 item
#      5): b resumes a's checkpoint and a resumes b's (runs/equiv/<preset>_a2b
#      and _b2a), each running the last 10 steps. Every resumed step's train
#      loss must be finite and the final val loss within 1% of BOTH
#      uninterrupted runs. EQUIV_CKPT=0 skips it.
# "a" is the serial release build (bin/), "b" the CUDA release build
# (bin/cuda-float/) or, with EQUIV_B=cpu, the serial build again.
# Prints a table, writes it to runs/equiv/report.txt (with the machine, the
# git commit and the commands), and exits 0 only if every row passes.
#
# MPI sides (EQUIV_B=mpi: bin/mpi-float/, mpi_cuda: bin/mpi-cuda-float/):
#   - side a runs at batch_size EQUIV_GB (default 32), side b at EQUIV_NP
#     (default 4) ranks with batch_size EQUIV_GB / EQUIV_NP (must divide), so
#     both see the same global batch; side b's rank 0 writes the dump (the
#     allreduced gradients and the averaged loss) and the run files;
#   - side b is launched by scripts/mpi_local.sh -np EQUIV_NP, which applies
#     MPIRUN, MPIRUN_FLAGS and a timeout of MPI_TIMEOUT seconds per launch
#     (default here 3600);
#   - the smoke preset uses the committed fixture tests/fixtures/smoke_{train,
#     val}.bin (so it needs no data/), with val_batches as many global
#     batches as smoke_val.bin holds; other presets use the config's data/;
#   - output goes to runs/equiv-<EQUIV_B>/ instead of runs/equiv/.
#
# ATTENTION=causal (M3.6, ROADMAP_MPI.md D-M17; EQUIV_B=cuda or mpi_cuda
# only): side b is the causal-tile build (bin/cuda-causal-float/,
# bin/mpi-cuda-causal-float/) and output goes to runs/equiv-causal/ or
# runs/equiv-mpi_cuda-causal/. Side a is always the serial build. Default
# ATTENTION=cublas: everything as above.
#
# Needs data/train.bin and data/val.bin (scripts/download_data.sh, then
# prepare_data), except for an MPI side with EQUIV_PRESETS=smoke. Builds are
# run first with make (-j$JOBS). Environment for the CUDA build: NVCC,
# NVCC_CCBIN, CUDA_ARCH (passed to make when set). The small preset's 100
# serial steps take a few minutes on a laptop CPU.
set -euo pipefail

EQUIV_B=${EQUIV_B:-cuda}
EQUIV_PRESETS=${EQUIV_PRESETS:-smoke small}
EQUIV_STEPS=${EQUIV_STEPS:-100}
EQUIV_CKPT=${EQUIV_CKPT:-1}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 2)}
EQUIV_NP=${EQUIV_NP:-4}
EQUIV_GB=${EQUIV_GB:-32}
OUT=runs/equiv
ATTENTION=${ATTENTION:-cublas}
LOSS_REL=1e-4
GRAD_REL_L2=1e-3
VAL_REL=0.01

case "$EQUIV_B" in cpu|cuda|mpi|mpi_cuda) ;; *) echo "equiv.sh: EQUIV_B must be cpu, cuda, mpi or mpi_cuda (got '$EQUIV_B')" >&2; exit 2 ;; esac
MPI_SIDE=0
case "$EQUIV_B" in mpi|mpi_cuda) MPI_SIDE=1 OUT=runs/equiv-$EQUIV_B ;; esac
case "$ATTENTION" in cublas|causal) ;; *) echo "equiv.sh: ATTENTION must be cublas or causal (got '$ATTENTION')" >&2; exit 2 ;; esac
CAUSAL=
if [ "$ATTENTION" = causal ]; then
    case "$EQUIV_B" in cuda|mpi_cuda) ;; *) echo "equiv.sh: ATTENTION=causal needs EQUIV_B=cuda or mpi_cuda (got '$EQUIV_B')" >&2; exit 2 ;; esac
    CAUSAL=causal-
    if [ "$EQUIV_B" = cuda ]; then OUT=runs/equiv-causal; else OUT=$OUT-causal; fi
fi
REPORT=$OUT/report.txt
A_BATCH=() B_BATCH=() B_LAUNCH=()
if [ "$MPI_SIDE" = 1 ]; then
    [[ "$EQUIV_NP" =~ ^[1-9][0-9]*$ ]] || { echo "equiv.sh: EQUIV_NP must be a positive integer (got '$EQUIV_NP')" >&2; exit 2; }
    [[ "$EQUIV_GB" =~ ^[1-9][0-9]*$ ]] || { echo "equiv.sh: EQUIV_GB must be a positive integer (got '$EQUIV_GB')" >&2; exit 2; }
    [ $((EQUIV_GB % EQUIV_NP)) -eq 0 ] || { echo "equiv.sh: EQUIV_GB=$EQUIV_GB is not divisible by EQUIV_NP=$EQUIV_NP" >&2; exit 2; }
    export MPI_TIMEOUT=${MPI_TIMEOUT:-3600}
    A_BATCH=(--batch_size "$EQUIV_GB") B_BATCH=(--batch_size "$((EQUIV_GB / EQUIV_NP))")
    B_LAUNCH=(scripts/mpi_local.sh -np "$EQUIV_NP")
fi
[[ "$EQUIV_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "equiv.sh: EQUIV_STEPS must be a positive integer" >&2; exit 2; }
case "$EQUIV_CKPT" in 0|1) ;; *) echo "equiv.sh: EQUIV_CKPT must be 0 or 1 (got '$EQUIV_CKPT')" >&2; exit 2 ;; esac
RESUME_STEPS=10
if [ "$EQUIV_CKPT" = 1 ]; then
    [ "$EQUIV_STEPS" -gt "$RESUME_STEPS" ] || { echo "equiv.sh: EQUIV_STEPS must exceed $RESUME_STEPS for the resume stage (or EQUIV_CKPT=0)" >&2; exit 2; }
    CKPT_AT=$((EQUIV_STEPS - RESUME_STEPS)) CKPT_EVERY=$((EQUIV_STEPS - RESUME_STEPS))
else
    CKPT_AT=0 CKPT_EVERY=0
fi
NEED_DATA=0
for p in $EQUIV_PRESETS; do
    [ -f "configs/$p.cfg" ] || { echo "equiv.sh: configs/$p.cfg not found" >&2; exit 2; }
    [ "$MPI_SIDE" = 1 ] && [ "$p" = smoke ] || NEED_DATA=1
done
if [ "$NEED_DATA" = 1 ]; then
    for f in data/train.bin data/val.bin; do
        [ -f "$f" ] || { echo "equiv.sh: $f not found (scripts/download_data.sh, then bin/prepare_data)" >&2; exit 2; }
    done
fi

# Per-preset data arguments: the committed smoke fixture on an MPI side, with
# as many validation batches of EQUIV_GB x seq_len as smoke_val.bin holds
# (a token file is a 32-byte header plus 2 bytes per token; a chunk is T + 1
# tokens advancing by T, the loader's rule).
preset_data() {
    DATA_ARGS=()
    [ "$MPI_SIDE" = 1 ] && [ "$1" = smoke ] || return 0
    local train=tests/fixtures/smoke_train.bin val=tests/fixtures/smoke_val.bin t ntok nvb
    t=$(sed -n 's/^seq_len=//p' configs/smoke.cfg)
    ntok=$((($(wc -c < "$val") - 32) / 2))
    nvb=$(((ntok - 1) / t / EQUIV_GB))
    [ "$nvb" -ge 1 ] || { echo "equiv.sh: $val holds no global batch of $EQUIV_GB x $t" >&2; exit 2; }
    DATA_ARGS=(--train_data "$train" --val_data "$val" --val_batches "$nvb")
}

# ---- builds (make's own variables are not inherited from an outer make)
unset MAKEFLAGS MFLAGS MAKELEVEL
CUDA_VARS=()
[ -n "${NVCC:-}" ] && CUDA_VARS+=("NVCC=$NVCC")
[ -n "${NVCC_CCBIN:-}" ] && CUDA_VARS+=("NVCC_CCBIN=$NVCC_CCBIN")
[ -n "${CUDA_ARCH:-}" ] && CUDA_VARS+=("CUDA_ARCH=$CUDA_ARCH")
# ATTENTION is given on every command line: an ATTENTION=causal in the
# environment (from `make equiv ATTENTION=causal`) must not reach the serial build.
make -j"$JOBS" ATTENTION=cublas all
A_DUMP=bin/dump_step A_TRAIN=bin/train_serial
case "$EQUIV_B" in
cuda)
    make -j"$JOBS" BACKEND=cuda ATTENTION="$ATTENTION" ${CUDA_VARS[@]+"${CUDA_VARS[@]}"} all
    B_DUMP=bin/cuda-${CAUSAL}float/dump_step B_TRAIN=bin/cuda-${CAUSAL}float/train_cuda ;;
mpi)
    make -j"$JOBS" COMM=mpi ATTENTION=cublas all
    B_DUMP=bin/mpi-float/dump_step B_TRAIN=bin/mpi-float/train_mpi ;;
mpi_cuda)
    make -j"$JOBS" BACKEND=cuda COMM=mpi ATTENTION="$ATTENTION" ${CUDA_VARS[@]+"${CUDA_VARS[@]}"} all
    B_DUMP=bin/mpi-cuda-${CAUSAL}float/dump_step B_TRAIN=bin/mpi-cuda-${CAUSAL}float/train_mpi_cuda ;;
*)
    B_DUMP=$A_DUMP B_TRAIN=$A_TRAIN ;;
esac
COMPARE=bin/compare_tensors

mkdir -p "$OUT"
: > "$REPORT"
say() { echo "$@" | tee -a "$REPORT"; }
say "equiv.sh: serial (a) vs $EQUIV_B (b), presets: $EQUIV_PRESETS, $EQUIV_STEPS steps"
say "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)  git: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet HEAD -- 2>/dev/null || echo -dirty)"
say "cpu: $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //')"
if [ "$EQUIV_B" = cuda ] || [ "$EQUIV_B" = mpi_cuda ]; then
    say "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"
    say "nvcc: $("${NVCC:-nvcc}" --version 2>/dev/null | tail -n 1 || echo 'nvcc unavailable')"
    say "attention (b): $ATTENTION (D-M17; cublas = full-tile cuBLAS products, causal = causal-tile)"
fi
if [ "$MPI_SIDE" = 1 ]; then
    say "mpi: $("${MPIRUN:-mpirun}" --version 2>/dev/null | head -n 1); host $(hostname -s 2>/dev/null || echo '?'), $(nproc 2>/dev/null || echo '?') cores; launcher: ${B_LAUNCH[*]} (MPIRUN=${MPIRUN:-mpirun}, MPIRUN_FLAGS=${MPIRUN_FLAGS:-}, MPI_TIMEOUT=$MPI_TIMEOUT s)"
    say "global batch $EQUIV_GB: a batch_size $EQUIV_GB x 1 process, b batch_size $((EQUIV_GB / EQUIV_NP)) x $EQUIV_NP ranks"
fi
say "a: $A_DUMP, $A_TRAIN"
say "b: ${B_LAUNCH[*]+${B_LAUNCH[*]} }$B_DUMP, $B_TRAIN"

# Final val_loss (column 4) of the last log.csv row that has one.
final_val() { awk -F, 'NR > 1 && $4 != "" { v = $4 } END { if (v == "") exit 1; print v }' "$1"; }
# |b - a| / a, and "x < t" as an exit status.
rel_diff() { awk -v a="$1" -v b="$2" 'BEGIN { d = b - a; if (d < 0) d = -d; printf "%.3e", d / a }'; }
below() { awk -v r="$1" -v t="$2" 'BEGIN { exit !(r < t) }'; }

# side_cmd <a|b> <dump|train>: CMD = the launcher (side b of an MPI pair), the
# binary and the batch arguments of that side.
side_cmd() {
    if [ "$1" = a ]; then
        CMD=()
        if [ "$2" = dump ]; then CMD+=("$A_DUMP"); else CMD+=("$A_TRAIN"); fi
        CMD+=(${A_BATCH[@]+"${A_BATCH[@]}"})
    else
        CMD=(${B_LAUNCH[@]+"${B_LAUNCH[@]}"})
        if [ "$2" = dump ]; then CMD+=("$B_DUMP"); else CMD+=("$B_TRAIN"); fi
        CMD+=(${B_BATCH[@]+"${B_BATCH[@]}"})
    fi
}

ROWS=()
FAIL=0
for p in $EQUIV_PRESETS; do
    preset_data "$p"
    # 1. step-0 loss and gradients
    for side in a b; do
        side_cmd "$side" dump
        ARGS=(--out "$OUT/${p}_$side.tsgd" --config "configs/$p.cfg" ${DATA_ARGS[@]+"${DATA_ARGS[@]}"})
        say "\$ ${CMD[*]} ${ARGS[*]}"
        "${CMD[@]}" "${ARGS[@]}" 2>&1 | tee -a "$REPORT"
    done
    say "\$ $COMPARE $OUT/${p}_a.tsgd $OUT/${p}_b.tsgd"
    set +e
    CMP=$("$COMPARE" "$OUT/${p}_a.tsgd" "$OUT/${p}_b.tsgd" --loss_rel $LOSS_REL --grad_rel_l2 $GRAD_REL_L2 2>&1)
    CMP_RC=$?
    set -e
    say "$CMP"
    LOSS_ERR=$(echo "$CMP" | awk '$1 == "loss" { print $3 }')
    WORST=$(echo "$CMP" | sed -n 's/.*worst gradient rel-L2 \([^ ;]*\).*/\1/p')
    [ "$CMP_RC" -eq 0 ] && S0=ok || { S0=FAIL; FAIL=1; }
    ROWS+=("$(printf '%-6s step-0  loss rel %-10s (< %s)  worst grad rel-L2 %-10s (< %s)  %s' \
        "$p" "${LOSS_ERR:-?}" "$LOSS_REL" "${WORST:-?}" "$GRAD_REL_L2" "$S0")")

    # 2. EQUIV_STEPS training steps, validation at the end only
    for side in a b; do
        side_cmd "$side" train
        # A checkpoint at CKPT_AT feeds stage 3; writing it does not change the run.
        ARGS=(--config "configs/$p.cfg" ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} --out_dir "$OUT" --run_name "${p}_$side"
              --max_steps "$EQUIV_STEPS" --eval_every "$EQUIV_STEPS" --ckpt_every "$CKPT_EVERY")
        say "\$ ${CMD[*]} ${ARGS[*]}"
        "${CMD[@]}" "${ARGS[@]}" 2>&1 | tee -a "$REPORT" | tail -n 3
    done
    VA=$(final_val "$OUT/${p}_a/log.csv") VB=$(final_val "$OUT/${p}_b/log.csv")
    VREL=$(rel_diff "$VA" "$VB")
    if below "$VREL" "$VAL_REL"; then S1=ok; else S1=FAIL; FAIL=1; fi
    ROWS+=("$(printf '%-6s %d steps  val a %s  b %s  rel %-10s (< %s)  %s' "$p" "$EQUIV_STEPS" "$VA" "$VB" "$VREL" "$VAL_REL" "$S1")")

    # 3. cross-build checkpoint resume (ROADMAP_CUDA §6.2 item 5): each build
    #    resumes the OTHER build's step-CKPT_AT checkpoint and runs the last
    #    RESUME_STEPS steps. Every resumed step's train loss must be finite and
    #    the final val loss within VAL_REL of both uninterrupted runs.
    [ "$EQUIV_CKPT" = 1 ] || continue
    for pair in a2b b2a; do
        src=${pair%2*} dst=${pair#*2}
        side_cmd "$dst" train
        run="${p}_$pair"
        rm -rf "${OUT:?}/$run"  # a stale log.csv would be kept by --resume
        ARGS=(--config "configs/$p.cfg" ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} --out_dir "$OUT" --run_name "$run"
              --max_steps "$EQUIV_STEPS" --eval_every "$EQUIV_STEPS" --ckpt_every 0 --log_every 1
              --resume "$OUT/${p}_$src/ckpt_$CKPT_AT.bin")
        say "\$ ${CMD[*]} ${ARGS[*]}"
        "${CMD[@]}" "${ARGS[@]}" 2>&1 | tee -a "$REPORT" | tail -n 3
        VR=$(final_val "$OUT/$run/log.csv")
        # Rows CKPT_AT+1 .. EQUIV_STEPS, each with a finite train loss (column 3).
        NFIN=$(awk -F, -v s="$CKPT_AT" 'NR > 1 && $1 > s && $3 + 0 == $3 && $3 != "nan" && $3 != "inf" { n++ } END { print n + 0 }' "$OUT/$run/log.csv")
        RA=$(rel_diff "$VA" "$VR") RB=$(rel_diff "$VB" "$VR")
        if [ "$NFIN" -eq "$RESUME_STEPS" ] && below "$RA" "$VAL_REL" && below "$RB" "$VAL_REL"; then S2=ok; else S2=FAIL; FAIL=1; fi
        LABEL="a->b"; [ "$pair" = b2a ] && LABEL="b->a"
        ROWS+=("$(printf '%-6s resume %s at %d  %d/%d finite  val %s  rel vs a %-10s vs b %-10s (< %s)  %s' \
            "$p" "$LABEL" "$CKPT_AT" "$NFIN" "$RESUME_STEPS" "$VR" "$RA" "$RB" "$VAL_REL" "$S2")")
    done
done

say ""
if [ "$MPI_SIDE" = 1 ]; then
    say "== ROADMAP §10 protocol: serial (gB $EQUIV_GB) vs $EQUIV_B ($EQUIV_NP ranks x B $((EQUIV_GB / EQUIV_NP)))"
else
    say "== ROADMAP §10 protocol: serial vs $EQUIV_B"
fi
for r in "${ROWS[@]}"; do say "$r"; done
if [ "$FAIL" -eq 0 ]; then say "RESULT: PASS"; else say "RESULT: FAIL"; fi
say "report: $REPORT"
exit "$FAIL"
