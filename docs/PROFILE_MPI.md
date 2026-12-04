# PROFILE_MPI: communication cost of the MPI builds

Method for measuring where an MPI training step spends its time, and how
the gradient allreduce scales (ROADMAP_MPI.md §7, D-M4, D-M12). This file
is a skeleton (M2.4): it holds the method only. The numbers come from the
cluster session (M5.4). No timing from the development container or from an
oversubscribed run is ever recorded here (CLAUDE.md §2, §7).

## 1. What is measured

| Quantity | Tool | Definition |
|---|---|---|
| Step time and phases | `bin/<mpi build>/bench` through `scripts/bench.sh` with `NP`, `SCALING` | ROADMAP §12 row: median step ms over the measured steps (3 warmup steps discarded), per-step means of `data_ms`, `fwd_ms`, `bwd_ms`, `comm_ms`, `opt_ms` |
| `comm_ms` | the bench row | Rank 0's time in `comm_allreduce_avg(grads)` plus the loss `comm_allreduce_sum_double` per step. It includes any wait for slower ranks (load imbalance) and, in the CUDA + MPI build, the two staging copies (D-M12) |
| Bare collective | `bin/<mpi build>/bench_allreduce` | Per preset, the median over `reps` repetitions of the slowest rank's time for one `comm_allreduce_avg` on `num_params_padded` reals, each repetition after a barrier (`include/tslm/allreduce_bench.h`). `algbw` = message bytes / median time |
| Comm share | derived | `comm_ms / median_step_ms` per world size |
| Imbalance estimate | derived | `comm_ms` − bare collective time at the same preset and world size: time rank 0 spent waiting in the allreduce beyond the collective itself |

## 2. Procedure

1. Clean release builds on the measured machine (`make clean`, then
   `make COMM=mpi` and, for GPUs, `make BACKEND=cuda COMM=mpi`).
2. Record the machine: cluster, geometry (nodes × ranks per node), CPU
   model, GPU and driver, interconnect if known, OpenMPI version
   (`mpirun --version`), rank binding (`--bind-to core`), and whether nodes
   were filled. These go into `MACHINE_ID` and `TAG` (ROADMAP_MPI.md §7
   item 1).
3. Bare collective, for each world size N:
   `bench_allreduce --reps 20 --out bench/allreduce_<tag>.csv`, launched with
   N ranks (`scripts/slurm/`, or `scripts/mpi_local.sh -np N` on a
   workstation).
4. Training steps, for each world size N: `NP=N SCALING=strong
   scripts/bench.sh W-A 3` (and W-B), and `SCALING=weak` for the weak-scaling
   table, giving `bench/<version>_<tag>_<W>_np<N>_<strong|weak>.csv`.
5. Tabulate per world size: median step ms, `comm_ms`, comm share, the bare
   collective time at the matching preset (W-A = `small`, W-B = `base`), and
   their difference.
6. CUDA + MPI only: split `comm_ms` into the staging copies and the MPI
   call. If the copies are a significant share, M3.4 (pinned staging) is
   proposed. If the cluster's OpenMPI is CUDA-aware, M3.3 compares the two
   paths.

## 3. Cost model to compare against

For a ring allreduce of S bytes over N ranks, each rank sends and receives
about 2 (N − 1) / N · S bytes, so the time is roughly
`α · 2 (N − 1) + 2 (N − 1) / N · S / β`, where α is the per-message latency
and β the link bandwidth. Then the division by N on the host (one pass over
`num_params_padded` reals), and in the CUDA + MPI build two copies of S bytes
over PCIe. OpenMPI may choose other algorithms by message size and N; the
measured `bench_allreduce` table is the reference, not this model.

## 4. Results

None yet. Filled from committed CSVs in M5.4 (cluster).
