#!/bin/bash
#SBATCH --job-name=tslm-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
# build.sbatch: clean release builds on the cluster (ROADMAP_MPI.md §4.7,
# M5.2). Submit from the repository root (scripts/slurm/README.md):
#   sbatch -p <PARTITION_CPU> [-A <ACCOUNT>] scripts/slurm/build.sbatch
#   sbatch -p <PARTITION_GPU> --gres=<GPU_GRES> --export=ALL,BUILD_SET=cuda scripts/slurm/build.sbatch
# BUILD_SET (default auto):
#   cpu   serial (bin/), COMM=mpi (bin/mpi-float/), COMM=mpi REAL=double
#         (bin/mpi-double/)
#   cuda  BACKEND=cuda (bin/cuda-float/), BACKEND=cuda COMM=mpi
#         (bin/mpi-cuda-float/), BACKEND=cuda COMM=mpi REAL=double
#         (bin/mpi-cuda-double/), and the causal-tile attention builds
#         (D-M17) BACKEND=cuda ATTENTION=causal (bin/cuda-causal-float/),
#         BACKEND=cuda COMM=mpi ATTENTION=causal (bin/mpi-cuda-causal-float/)
#   all   cpu, then cuda
#   auto  cpu, plus cuda when nvcc ($NVCC, else nvcc on PATH) is found
# "Clean" is per configuration: build/<mode>-<backend>-<comm>-<real>/ is
# removed before its make (make clean would also delete every other
# configuration's bin/). Each make's output goes to build/build-<tag>.log; a
# configuration fails on a make error or on any warning line (CLAUDE.md:
# warning-free): g++'s "warning:", nvcc's front end "warning #177-D:", and
# the nvcc/ptxas driver's "warning :". All configurations are attempted; the job fails at the end
# if any failed. JOBS (default SLURM_CPUS_PER_TASK, else nproc) is make -j.
# shellcheck source=scripts/slurm/common.sh
. "${TSLM_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

BUILD_SET=${BUILD_SET:-auto}
JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
CPU_CFGS=("" "COMM=mpi" "COMM=mpi REAL=double")
CUDA_CFGS=("BACKEND=cuda" "BACKEND=cuda COMM=mpi" "BACKEND=cuda COMM=mpi REAL=double"
           "BACKEND=cuda ATTENTION=causal" "BACKEND=cuda COMM=mpi ATTENTION=causal")
case $BUILD_SET in
    cpu) CFGS=("${CPU_CFGS[@]}") ;;
    cuda) CFGS=("${CUDA_CFGS[@]}") ;;
    all) CFGS=("${CPU_CFGS[@]}" "${CUDA_CFGS[@]}") ;;
    auto)
        CFGS=("${CPU_CFGS[@]}")
        if command -v "${NVCC:-nvcc}" >/dev/null 2>&1; then CFGS+=("${CUDA_CFGS[@]}"); fi ;;
    *) die "BUILD_SET must be cpu, cuda, all or auto (got '$BUILD_SET')" ;;
esac

job_header "build.sbatch: BUILD_SET=$BUILD_SET, make -j $JOBS"

# The Makefile's CFG_TAG (release-<BACKEND>-<COMM>-<REAL>[-causal]) of a make argument list.
cfg_tag() {
    local backend=cpu comm=serial real=float attn="" a
    for a in "$@"; do
        case $a in
            BACKEND=*) backend=${a#*=} ;; COMM=*) comm=${a#*=} ;; REAL=*) real=${a#*=} ;;
            ATTENTION=causal) attn=-causal ;;
        esac
    done
    echo "release-$backend-$comm-$real$attn"
}

pass=0 fail=0 failed=""
for cfg in "${CFGS[@]}"; do
    read -r -a args <<< "$cfg"
    tag=$(cfg_tag "${args[@]+"${args[@]}"}")
    log=build/build-$tag.log
    echo "== $tag (make ${cfg:-<serial>})"
    mkdir -p build
    run rm -rf "build/$tag"
    if mk -j "$JOBS" "${args[@]+"${args[@]}"}" all > "$log" 2>&1; then
        if grep -nE '[Ww]arning( #[0-9]+(-D)?)? ?:' "$log"; then
            echo "== $tag: FAILED (compiler warnings above; full output in $log)"
            fail=$((fail + 1)) failed="$failed $tag(warnings)"
        else
            echo "== $tag: ok ($(grep -c . "$log") lines of output in $log)"
            pass=$((pass + 1))
        fi
    else
        tail -n 30 "$log"
        echo "== $tag: FAILED (make error; full output in $log)"
        fail=$((fail + 1)) failed="$failed $tag(make)"
    fi
done
echo "== build.sbatch: $pass built, $fail failed"
if [ "$fail" -ne 0 ]; then echo "FAILED:$failed"; exit 1; fi
