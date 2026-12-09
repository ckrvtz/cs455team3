#!/bin/bash
#SBATCH --job-name=tslm-test
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
# test.sbatch: the test suites on the cluster (ROADMAP_MPI.md §4.7, M5.2).
# Run build.sbatch first; make rebuilds only what changed. Submit from the
# repository root (scripts/slurm/README.md):
#   sbatch -p <PARTITION_CPU> -N 1 -n 4 scripts/slurm/test.sbatch    within one node
#   sbatch -p <PARTITION_CPU> -N 2 -n 4 scripts/slurm/test.sbatch    also across 2 nodes
#   sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,TEST_SET=cuda scripts/slurm/test.sbatch
# Without Slurm (HOSTFILE in cluster.env), run it with bash on a listed node:
#   NODES=1 NP=4 bash scripts/slurm/test.sbatch                    within this node
#   NODES=2 NP=4 bash scripts/slurm/test.sbatch                    also across 2 nodes
# TEST_SET (default auto):
#   cpu   make test; make COMM=mpi test; make COMM=mpi REAL=double test;
#         make COMM=mpi test-mpi at MPI_TEST_NP with the ranks packed on one
#         node, and, when the job has 2 or more nodes, again with consecutive
#         ranks on different nodes (--map-by node)
#   cuda  make BACKEND=cuda test; make BACKEND=cuda COMM=mpi test;
#         make BACKEND=cuda COMM=mpi REAL=double test (the double kernels
#         and the gradient check on the GPU; team decision 2026-12-04, so
#         M5.2's "REAL=double" covers the CUDA builds too);
#         make BACKEND=cuda COMM=mpi test-mpi at CUDA_MPI_TEST_NP (one rank
#         per GPU, D-M13; consecutive ranks on different nodes)
#   all   cpu, then cuda
#   auto  cpu, plus cuda when a GPU is visible
# MPI_TEST_NP     world sizes of the CPU multi-rank suite (default "2 4");
#                 sizes above the job's task count are dropped
# CUDA_MPI_TEST_NP world sizes of the CUDA multi-rank suite (default: the
#                 GPUs visible on this node x the job's nodes). When that
#                 default is 1 (one GPU, one node) the step is reported as
#                 skipped, not run: the suite needs world >= 2 and one rank
#                 per GPU (D-M13), so it runs in a job with 2 or more nodes
#                 (M5.2). A value set by hand is always run.
# TEST_ATTENTION  attention modes of the cuda set, run in turn (D-M17):
#                 default "cublas"; "cublas causal" also runs every cuda
#                 step with ATTENTION=causal (the causal-tile builds)
# make test-mpi launches with mpirun through scripts/mpi_local.sh (timeout
# MPI_TEST_TIMEOUT per program); MPIRUN_FLAGS come from mpirun_flags
# (common.sh). Every step runs; the job fails at the end if any failed.
# shellcheck source=scripts/slurm/common.sh
. "${TSLM_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

TEST_SET=${TEST_SET:-auto}
TEST_ATTENTION=${TEST_ATTENTION:-cublas}
for a in $TEST_ATTENTION; do
    case $a in cublas|causal) ;; *) die "TEST_ATTENTION must list cublas and/or causal (got '$TEST_ATTENTION')" ;; esac
done
NTASKS=$(job_ntasks)
NODES=$(job_nodes)
case $TEST_SET in
    cpu) SETS="cpu" ;; cuda) SETS="cuda" ;; all) SETS="cpu cuda" ;;
    auto) SETS="cpu"; if have_gpu; then SETS="cpu cuda"; fi ;;
    *) die "TEST_SET must be cpu, cuda, all or auto (got '$TEST_SET')" ;;
esac
# World sizes in $1 that fit the job's $NTASKS tasks.
fit() {
    local n out=""
    for n in $1; do if [ "$n" -le "$NTASKS" ]; then out="${out:+$out }$n"; fi; done
    [ -n "$out" ] || die "none of the world sizes '$1' fits the job's $NTASKS tasks"
    echo "$out"
}

job_header "test.sbatch: TEST_SET=$TEST_SET ($SETS), $NTASKS tasks on $NODES node(s)"

pass=0 fail=0 skip=0 failed="" skipped=""
step() {
    local name=$1; shift
    echo "== $name"
    if mk "$@"; then pass=$((pass + 1)); else fail=$((fail + 1)) failed="$failed [$name]"; fi
}
for set in $SETS; do
    if [ "$set" = cpu ]; then
        nps=$(fit "${MPI_TEST_NP:-2 4}")
        step "serial: make test" test
        step "mpi singletons: make COMM=mpi test" COMM=mpi test
        step "mpi double singletons: make COMM=mpi REAL=double test" COMM=mpi REAL=double test
        step "mpi multi-rank, one node: np $nps" COMM=mpi test-mpi MPI_TEST_NP="$nps" \
            MPIRUN_FLAGS="$(mpirun_flags packed)"
        if [ "$NODES" -gt 1 ]; then
            step "mpi multi-rank, across $NODES nodes: np $nps" COMM=mpi test-mpi MPI_TEST_NP="$nps" \
                MPIRUN_FLAGS="$(mpirun_flags spread)"
        fi
    else
        have_gpu || die "TEST_SET=$TEST_SET asks for the CUDA suites but no GPU is visible"
        cuda_world=$(( $(gpu_count) * NODES ))
        if [ -z "${CUDA_MPI_TEST_NP:-}" ] && [ "$cuda_world" -lt 2 ]; then
            nps=""
        else
            nps=$(fit "${CUDA_MPI_TEST_NP:-$cuda_world}")
        fi
        for a in $TEST_ATTENTION; do
            A="ATTENTION=$a"
            step "cuda ($a): make BACKEND=cuda $A test" BACKEND=cuda "$A" test
            step "cuda+mpi singletons ($a): make BACKEND=cuda COMM=mpi $A test" BACKEND=cuda COMM=mpi "$A" test
            step "cuda+mpi double singletons ($a): make BACKEND=cuda COMM=mpi REAL=double $A test" \
                BACKEND=cuda COMM=mpi REAL=double "$A" test
            if [ -z "$nps" ]; then
                echo "== cuda+mpi multi-rank ($a): SKIPPED: $cuda_world GPU rank(s) in this job; the suite needs world >= 2 at one rank per GPU (run with NODES=2)"
                skip=$((skip + 1)) skipped="$skipped [cuda+mpi multi-rank ($a)]"
            else
                step "cuda+mpi multi-rank ($a): np $nps" BACKEND=cuda COMM=mpi "$A" test-mpi MPI_TEST_NP="$nps" \
                    MPIRUN_FLAGS="$(mpirun_flags spread)"
            fi
        done
    fi
done
echo "== test.sbatch: $pass steps passed, $fail failed, $skip skipped"
if [ "$skip" -ne 0 ]; then echo "SKIPPED:$skipped"; fi
if [ "$fail" -ne 0 ]; then echo "FAILED:$failed"; exit 1; fi
