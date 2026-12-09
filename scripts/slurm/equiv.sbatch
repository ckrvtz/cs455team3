#!/bin/bash
#SBATCH --job-name=tslm-equiv
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
# equiv.sbatch: the ROADMAP §10 cross-version protocol on the cluster
# (ROADMAP_MPI.md §4.7, §6.3, M5.3): serial at global batch EQUIV_GB vs MPI
# at each world size, through make equiv (scripts/equiv.sh). Submit from the
# repository root (scripts/slurm/README.md):
#   sbatch -p <PARTITION_CPU> -N 1 -n 8 scripts/slurm/equiv.sbatch       np 2, 4, 8 on one node
#   sbatch -p <PARTITION_CPU> -N 2 -n 8 scripts/slurm/equiv.sbatch       np 2, 4, 8 across 2 nodes
#   sbatch -p <PARTITION_GPU> -N 1 -n <GPUs> --gres=<GPU_GRES> --export=ALL,EQUIV_SET=mpi_cuda scripts/slurm/equiv.sbatch
# Without Slurm (HOSTFILE in cluster.env), run it with bash on a listed node:
#   NODES=2 NP=8 bash scripts/slurm/equiv.sbatch                   np 2, 4, 8 across 2 nodes
#   NODES=2 NP=2 EQUIV_SET=mpi_cuda bash scripts/slurm/equiv.sbatch one rank per node's GPU
# EQUIV_SET (default auto):
#   mpi       make equiv EQUIV_B=mpi EQUIV_NP=<np> for np in EQUIV_NPS
#             (default "2 4 8"; sizes above the job's task count are
#             dropped). On 2 or more nodes consecutive ranks go to different
#             nodes (--map-by node), so every world size crosses nodes.
#   mpi_cuda  make equiv EQUIV_B=mpi_cuda EQUIV_NP=<np> for np in
#             CUDA_EQUIV_NPS (default: the GPUs visible on this node x the
#             job's nodes; one rank per GPU, D-M13)
#   auto      mpi, plus mpi_cuda when a GPU is visible
# EQUIV_ATTENTION attention modes of the mpi_cuda set, run in turn (D-M17):
#             default "cublas"; "cublas causal" also checks the causal-tile
#             build (make equiv ... ATTENTION=causal, reports in
#             runs/equiv-mpi_cuda-causal/)
# EQUIV_PRESETS, EQUIV_STEPS and EQUIV_GB pass through to scripts/equiv.sh
# (defaults "smoke small", 100, 32; 32 must divide by every np). Presets
# other than smoke read data/train.bin and data/val.bin (symlink data to
# DATA_DIR). Each report is copied to
# runs/equiv-<B>/report_np<np>_<nodes>n.txt; every world size runs and the job
# fails at the end if any failed.
# shellcheck source=scripts/slurm/common.sh
. "${TSLM_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

EQUIV_SET=${EQUIV_SET:-auto}
EQUIV_ATTENTION=${EQUIV_ATTENTION:-cublas}
for a in $EQUIV_ATTENTION; do
    case $a in cublas|causal) ;; *) die "EQUIV_ATTENTION must list cublas and/or causal (got '$EQUIV_ATTENTION')" ;; esac
done
NTASKS=$(job_ntasks)
NODES=$(job_nodes)
case $EQUIV_SET in
    mpi) SETS="mpi" ;; mpi_cuda) SETS="mpi_cuda" ;; all) SETS="mpi mpi_cuda" ;;
    auto) SETS="mpi"; if have_gpu; then SETS="mpi mpi_cuda"; fi ;;
    *) die "EQUIV_SET must be mpi, mpi_cuda, all or auto (got '$EQUIV_SET')" ;;
esac
if [ "${EQUIV_PRESETS:-smoke small}" != smoke ]; then require_repo_data; fi
fit() {
    local n out=""
    for n in $1; do if [ "$n" -le "$NTASKS" ]; then out="${out:+$out }$n"; fi; done
    [ -n "$out" ] || die "none of the world sizes '$1' fits the job's $NTASKS tasks"
    echo "$out"
}

job_header "equiv.sbatch: EQUIV_SET=$EQUIV_SET ($SETS), $NTASKS tasks on $NODES node(s), presets ${EQUIV_PRESETS:-smoke small}"

pass=0 fail=0 failed=""
for b in $SETS; do
    if [ "$b" = mpi ]; then nps=$(fit "${EQUIV_NPS:-2 4 8}")
    else
        have_gpu || die "EQUIV_SET=$EQUIV_SET asks for mpi_cuda but no GPU is visible"
        nps=$(fit "${CUDA_EQUIV_NPS:-$(( $(gpu_count) * NODES ))}")
    fi
    modes=cublas
    if [ "$b" = mpi_cuda ]; then modes=$EQUIV_ATTENTION; fi
    for a in $modes; do
      out=runs/equiv-$b
      if [ "$a" = causal ]; then out=$out-causal; fi
      for np in $nps; do
        echo "== EQUIV_B=$b EQUIV_NP=$np ATTENTION=$a ($NODES node(s))"
        rm -f "$out/report.txt"  # never copy an earlier world size's report
        if mk equiv EQUIV_B="$b" EQUIV_NP="$np" ATTENTION="$a" MPIRUN_FLAGS="$(mpirun_flags spread)"; then
            pass=$((pass + 1))
        else
            fail=$((fail + 1)) failed="$failed $b-$a(np $np)"
        fi
        if [ -f "$out/report.txt" ]; then
            run cp "$out/report.txt" "$out/report_np${np}_${NODES}n.txt"
        fi
      done
    done
done
echo "== equiv.sbatch: $pass passed, $fail failed"
if [ "$fail" -ne 0 ]; then echo "FAILED:$failed"; exit 1; fi
