# PROFILE_MPI: communication cost of the MPI builds

Method for measuring where an MPI training step spends its time, and how
the gradient allreduce scales (ROADMAP_MPI.md §7, D-M4, D-M12). This file
was a skeleton (M2.4); the numbers in §4 come from the cluster session
(M5.4). No timing from the development container or from an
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

Measured 2026-12-05 on the `m2000m-2n` cluster (M5.4). Every number below
comes from a committed CSV row, named in the tables; the tables are the
output of the commands shown, unedited except for the bimodal notes.

### 4.0 Machine and conditions

- **Nodes:** two laptops, each an Intel Core i7-6820HQ (4 cores, 2.70 GHz)
  and an NVIDIA Quadro M2000M (sm_50, 4 GB), driver 580.178.04, nvcc 12.9.
- **Interconnect:** one wired link, 100 Mb/s full duplex (Cat6 crossover;
  CLUSTER_INFO.md). About 11.8 MB/s of TCP payload at line rate.
- **MPI:** Open MPI 5.0.9, `mpirun` over ssh (hostfile mode, no Slurm),
  `--bind-to core`, nodes filled in hostfile order (np 8 = 2n × 4r).
- **Transport:** `--mca pml ob1 --mca btl self,sm,tcp --mca
  btl_tcp_if_include <LAN CIDR>`: shared memory inside a node, TCP over the
  wired link across nodes (§4.8 explains why the PML is pinned).
- **Build:** clean release builds at `dd3fec1`; the rows' `git_hash` is
  `dd3fec1cf066`. Jobs `scripts/slurm/bench.sbatch` (NODES=2, NP=8,
  versions mpi, mpi_cuda, mpi_cuda_causal; 36 passed, 0 failed) and the
  spread-placement job (NP=2, `BENCH_PLACEMENT=spread`, TAG
  `m2000m-2n-spread`; 3 passed, 0 failed), 11:20–15:40.
- **Workloads** (ROADMAP §12): W-A = `small` (50 steps), W-B = `base`
  (20 steps), T = 256. Strong scaling: global batch 32, B per rank 32/N.
  Weak scaling: B 32 per rank (T-M3).
- **Attention:** serial and `mpi` compute the causal triangle; `cuda` and
  `mpi_cuda` run full-tile cuBLAS GEMMs (`ATTENTION=cublas`); `cuda_causal`
  and `mpi_cuda_causal` run the B6.3 causal-tile products
  (`ATTENTION=causal`). Each table names its mode.

### 4.1 Bare allreduce (`bench_allreduce`)

Median of 20 repetitions of the slowest rank's `comm_allreduce_avg` time
(`algbw` = message bytes / median). Rows: `bench/allreduce_mpi_m2000m-2n.csv`
lines 20-37, `bench/allreduce_mpi_cuda_m2000m-2n.csv` lines 8-13,
`bench/allreduce_mpi_m2000m-2n-spread.csv` lines 8-13.

| Preset | MB | mpi np 2 (1n × 2r) | mpi np 4 (1n × 4r) | mpi np 8 (2n × 4r) | mpi np 2 (2n × 1r, spread) | mpi_cuda np 2 (2n × 1r) |
|---|---|---|---|---|---|---|
| smoke | 1.3 | 0.22 ms | 0.61 ms | 190.6 ms | 230.3 ms (min 118.9) † | 119.5 ms |
| small | 6.8 | 4.19 ms | 12.62 ms | 959.1 ms | 892.2 ms (min 601.5) † | 603.6 ms |
| base | 23.1 | 17.44 ms | 46.93 ms | 3233.8 ms | 3958.1 ms (min 3013.9) † | 2038.4 ms |
| large | 58.3 | 49.30 ms | 121.76 ms | 8158.6 ms | 9978.1 ms (min 7691.8) † | 7648.4 ms (min 5132.9) † |
| huge | 121.9 | 103.65 ms | 257.87 ms | 17045.8 ms | 20842.8 ms (min 10694.5) † | 15835.0 ms (min 10697.9) † |
| full | 223.2 | 190.89 ms | 466.10 ms | 31230.8 ms | 38166.5 ms (min 28875.6) † | 28989.5 ms (min 19643.8) † |
| algbw (base) | | 1.33 GB/s | 0.49 GB/s | 0.007 GB/s | 0.006 GB/s | 0.011 GB/s |

† Bimodal: the repetitions fall into discrete speed levels (§4.6); the
median is the slower level, the min the faster.

### 4.2 Strong scaling (global batch 32)

```bash
scripts/scaling.sh bench/mpi_m2000m-2n strong W-A W-B
```

CPU, causal-triangle attention, exit 0:

W-A (small, T=256, 50 steps), strong scaling, version mpi; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Speedup vs np 1 | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 3779.3 (±0.6%) | 2168 | **1.00×** | 100% | 0.0 | 0% | `bench/mpi_m2000m-2n_W-A_np1_strong.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 1n x 2r | 32 | 16 | 2067.2 (±0.2%) | 3963 | **1.83×** | 91% | 6.3 | 0% | `bench/mpi_m2000m-2n_W-A_np2_strong.csv` lines 5-7 (dd3fec1cf066) |
| 4 | 1n x 4r | 32 | 8 | 1222.8 (±0.1%) | 6699 | **3.09×** | 77% | 11.2 | 1% | `bench/mpi_m2000m-2n_W-A_np4_strong.csv` lines 5-7 (dd3fec1cf066) |
| 8 | 2n x 4r | 32 | 4 | 1565.9 (±0.1%) | 5232 | **2.41×** | 30% | 956.3 | 61% | `bench/mpi_m2000m-2n_W-A_np8_strong.csv` lines 5-7 (dd3fec1cf066) |

W-B (base, T=256, 20 steps), strong scaling, version mpi; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Speedup vs np 1 | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 11005.1 (±0.2%) | 744 | **1.00×** | 100% | 0.0 | 0% | `bench/mpi_m2000m-2n_W-B_np1_strong.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 1n x 2r | 32 | 16 | 5940.4 (±0.4%) | 1379 | **1.85×** | 93% | 16.2 | 0% | `bench/mpi_m2000m-2n_W-B_np2_strong.csv` lines 5-7 (dd3fec1cf066) |
| 4 | 1n x 4r | 32 | 8 | 3481.2 (±0.1%) | 2353 | **3.16×** | 79% | 43.6 | 1% | `bench/mpi_m2000m-2n_W-B_np4_strong.csv` lines 5-7 (dd3fec1cf066) |
| 8 | 2n x 4r | 32 | 4 | 4985.1 (±0.1%) | 1643 | **2.21×** | 28% | 3231.1 | 65% | `bench/mpi_m2000m-2n_W-B_np8_strong.csv` lines 5-7 (dd3fec1cf066) |


```bash
scripts/scaling.sh bench/mpi_cuda_m2000m-2n strong W-A W-B
scripts/scaling.sh bench/mpi_cuda_causal_m2000m-2n strong W-A W-B
```

GPU, full-tile cuBLAS attention (`ATTENTION=cublas`), exit 2 (W-B np 2 bimodal, ±22.3%: runs 2268.9, 3244.9, 3244.6 ms):

W-A (small, T=256, 50 steps), strong scaling, version mpi_cuda; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Speedup vs np 1 | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 170.5 (±0.0%) | 48037 | **1.00×** | 100% | 0.0 | 0% | `bench/mpi_cuda_m2000m-2n_W-A_np1_strong.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 32 | 16 | 691.9 (±0.0%) | 11841 | **0.25×** | 12% | 716.1 | 104% | `bench/mpi_cuda_m2000m-2n_W-A_np2_strong.csv` lines 5-7 (dd3fec1cf066) |

W-B (base, T=256, 20 steps), strong scaling, version mpi_cuda; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Speedup vs np 1 | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 448.8 (±0.1%) | 18253 | **1.00×** | 100% | 0.0 | 0% | `bench/mpi_cuda_m2000m-2n_W-B_np1_strong.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 32 | 16 | 3244.6 (±22.3%) | 2525 | **0.14×** | 7% | 3014.3 | 93% | `bench/mpi_cuda_m2000m-2n_W-B_np2_strong.csv` lines 5-7 (dd3fec1cf066) |


GPU, causal-tile attention (`ATTENTION=causal`), exit 0:

W-A (small, T=256, 50 steps), strong scaling, version mpi_cuda_causal; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Speedup vs np 1 | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 155.9 (±0.0%) | 52548 | **1.00×** | 100% | 0.0 | 0% | `bench/mpi_cuda_causal_m2000m-2n_W-A_np1_strong.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 32 | 16 | 684.2 (±0.0%) | 11973 | **0.23×** | 11% | 628.6 | 92% | `bench/mpi_cuda_causal_m2000m-2n_W-A_np2_strong.csv` lines 5-7 (dd3fec1cf066) |

W-B (base, T=256, 20 steps), strong scaling, version mpi_cuda_causal; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Speedup vs np 1 | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 402.8 (±0.0%) | 20337 | **1.00×** | 100% | 0.0 | 0% | `bench/mpi_cuda_causal_m2000m-2n_W-B_np1_strong.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 32 | 16 | 3221.6 (±0.0%) | 2543 | **0.13×** | 6% | 3014.0 | 94% | `bench/mpi_cuda_causal_m2000m-2n_W-B_np2_strong.csv` lines 8-10 (dd3fec1cf066) |


### 4.3 Weak scaling (B 32 per rank)

```bash
scripts/scaling.sh bench/mpi_m2000m-2n weak W-A W-B
scripts/scaling.sh bench/mpi_cuda_m2000m-2n weak W-A W-B
scripts/scaling.sh bench/mpi_cuda_causal_m2000m-2n weak W-A W-B
```

CPU, causal-triangle attention, exit 0:

W-A (small, T=256, 50 steps), weak scaling, version mpi; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 3748.8 (±0.4%) | 2185 | 100% | 0.0 | 0% | `bench/mpi_m2000m-2n_W-A_np1_weak.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 1n x 2r | 64 | 32 | 4120.9 (±0.2%) | 3976 | 91% | 4.0 | 0% | `bench/mpi_m2000m-2n_W-A_np2_weak.csv` lines 5-7 (dd3fec1cf066) |
| 4 | 1n x 4r | 128 | 32 | 4829.7 (±0.1%) | 6785 | 78% | 15.9 | 0% | `bench/mpi_m2000m-2n_W-A_np4_weak.csv` lines 5-7 (dd3fec1cf066) |
| 8 | 2n x 4r | 256 | 32 | 5769.6 (±0.1%) | 11359 | 65% | 958.8 | 17% | `bench/mpi_m2000m-2n_W-A_np8_weak.csv` lines 5-7 (dd3fec1cf066) |

W-B (base, T=256, 20 steps), weak scaling, version mpi; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 11058.6 (±1.3%) | 741 | 100% | 0.0 | 0% | `bench/mpi_m2000m-2n_W-B_np1_weak.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 1n x 2r | 64 | 32 | 11810.4 (±0.3%) | 1387 | 94% | 21.9 | 0% | `bench/mpi_m2000m-2n_W-B_np2_weak.csv` lines 5-7 (dd3fec1cf066) |
| 4 | 1n x 4r | 128 | 32 | 13633.1 (±0.3%) | 2404 | 81% | 54.9 | 0% | `bench/mpi_m2000m-2n_W-B_np4_weak.csv` lines 5-7 (dd3fec1cf066) |
| 8 | 2n x 4r | 256 | 32 | 16848.3 (±0.3%) | 3890 | 66% | 3228.2 | 19% | `bench/mpi_m2000m-2n_W-B_np8_weak.csv` lines 5-7 (dd3fec1cf066) |


GPU, full-tile cuBLAS attention, exit 2 (np 2 bimodal: W-A runs 1063.9, 774.7, 1063.7 ms; W-B runs 2488.3, 3456.1, 2488.6 ms):

W-A (small, T=256, 50 steps), weak scaling, version mpi_cuda; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 170.7 (±0.0%) | 47981 | 100% | 0.0 | 0% | `bench/mpi_cuda_m2000m-2n_W-A_np1_weak.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 64 | 32 | 1063.7 (±19.9%) | 15403 | 16% | 751.7 | 71% | `bench/mpi_cuda_m2000m-2n_W-A_np2_weak.csv` lines 5-7 (dd3fec1cf066) |

W-B (base, T=256, 20 steps), weak scaling, version mpi_cuda; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 449.1 (±0.0%) | 18242 | 100% | 0.0 | 0% | `bench/mpi_cuda_m2000m-2n_W-B_np1_weak.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 64 | 32 | 2488.6 (±22.9%) | 6584 | 18% | 2267.2 | 91% | `bench/mpi_cuda_m2000m-2n_W-B_np2_weak.csv` lines 5-7 (dd3fec1cf066) |


GPU, causal-tile attention, exit 2 (np 2 bimodal: W-A runs 1049.3, 1049.2, 759.8 ms; W-B runs 3403.9, 2441.3, 3410.2 ms):

W-A (small, T=256, 50 steps), weak scaling, version mpi_cuda_causal; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 156.0 (±0.0%) | 52526 | 100% | 0.0 | 0% | `bench/mpi_cuda_causal_m2000m-2n_W-A_np1_weak.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 64 | 32 | 1049.2 (±20.2%) | 15615 | 15% | 893.2 | 85% | `bench/mpi_cuda_causal_m2000m-2n_W-A_np2_weak.csv` lines 5-7 (dd3fec1cf066) |

W-B (base, T=256, 20 steps), weak scaling, version mpi_cuda_causal; cluster m2000m-2n, CPU Intel(R) Core(TM) i7-6820HQ CPU @ 2.70GHz

| Ranks | Geometry | Global batch | B per rank | Median step ms (spread) | tok/s | Efficiency | comm ms | Comm share | Rows |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1n x 1r | 32 | 32 | 402.9 (±0.1%) | 20334 | 100% | 0.0 | 0% | `bench/mpi_cuda_causal_m2000m-2n_W-B_np1_weak.csv` lines 5-7 (dd3fec1cf066) |
| 2 | 2n x 1r | 64 | 32 | 3403.9 (±20.9%) | 4813 | 12% | 2561.8 | 75% | `bench/mpi_cuda_causal_m2000m-2n_W-B_np2_weak.csv` lines 5-7 (dd3fec1cf066) |


### 4.4 Four-version ablation (speedup over serial, same cluster)

Serial on one core of node a, CUDA on its M2000M, every MPI row from §4.2
(strong scaling, global batch 32). Serial rows:
`bench/serial_m2000m-2n_W-{A,B}.csv` lines 2-4; CUDA rows:
`bench/cuda[_causal]_m2000m-2n_W-{A,B}.csv` lines 2-4; MPI rows: the
`_np<N>_strong` files, lines 5-7 (lines 8-10 of
`mpi_cuda_causal_m2000m-2n_W-B_np2_strong.csv`).

```bash
scripts/speedup.sh bench/serial_m2000m-2n bench/cuda_m2000m-2n W-A W-B
ATTENTION=causal scripts/speedup.sh bench/serial_m2000m-2n bench/cuda_causal_m2000m-2n W-A W-B
VERSION=mpi SUFFIX=_np8_strong scripts/speedup.sh bench/serial_m2000m-2n bench/mpi_m2000m-2n W-A W-B        # also _np2, _np4
VERSION=mpi_cuda SUFFIX=_np2_strong scripts/speedup.sh bench/serial_m2000m-2n bench/mpi_cuda_m2000m-2n W-A W-B   # also _np1
VERSION=mpi_cuda_causal SUFFIX=_np2_strong scripts/speedup.sh bench/serial_m2000m-2n bench/mpi_cuda_causal_m2000m-2n W-A W-B
VERSION=mpi SUFFIX=_np2_strong scripts/speedup.sh bench/serial_m2000m-2n bench/mpi_m2000m-2n-spread W-A W-B
```

Every command exits 0 except `mpi_cuda` np 2 (exit 2: its W-B file is
bimodal, ±22.3%). With T-M5 (decided after M5.4: causal) the `cuda_causal`
and `mpi_cuda_causal` rows are the main GPU rows; the cuBLAS rows are
supplementary.

| Version | Attention | Ranks (geometry) | W-A median ms | W-A speedup | W-B median ms | W-B speedup |
|---|---|---|---|---|---|---|
| serial | causal triangle | 1 | 3786.6 (±0.4%) | 1.0× | 11088.1 (±0.3%) | 1.0× |
| mpi | causal triangle | 2 (1n × 2r) | 2067.2 | **1.8×** | 5940.4 | **1.9×** |
| mpi | causal triangle | 4 (1n × 4r) | 1222.8 | **3.1×** | 3481.2 | **3.2×** |
| mpi | causal triangle | 8 (2n × 4r) | 1565.9 | **2.4×** | 4985.1 | **2.2×** |
| mpi | causal triangle | 2 (2n × 1r, spread) | 2495.9 | **1.5×** | 7581.5 | **1.5×** |
| cuda | full-tile (cuBLAS) | 1 | 170.5 | **22.2×** | 449.0 | **24.7×** |
| cuda_causal | causal-tile | 1 | 155.9 | **24.3×** | 402.8 | **27.5×** |
| mpi_cuda | full-tile (cuBLAS) | 1 | 170.5 | **22.2×** | 448.8 | **24.7×** |
| mpi_cuda | full-tile (cuBLAS) | 2 (2n × 1r) | 691.9 | **5.5×** | 3244.6 (±22.3%) † | **3.4×** † |
| mpi_cuda_causal | causal-tile | 1 | 155.9 | **24.3×** | 402.8 | **27.5×** |
| mpi_cuda_causal | causal-tile | 2 (2n × 1r) | 684.2 | **5.5×** | 3221.6 | **3.4×** |

† Bimodal (§4.6): the fast run (2268.9 ms) would give 4.9×.

The singleton MPI builds match the non-MPI builds within 0.8% (CPU: 3779.3 vs
3786.6 ms, 11005.1 vs 11088.1 ms) and 0.1% (GPU): the size-1 collectives are
no-ops, so MPI adds no measurable overhead at world 1.

### 4.5 Communication analysis

**Inside one node the allreduce is cheap.** At np 2 and 4 (shared memory)
`comm_ms` is 0–1% of the step; strong-scaling efficiency is 91–93% at np 2
and 77–79% at np 4. The loss there is compute, not communication: the
per-rank `fwd_ms + bwd_ms` at np 4 (W-A 1194 ms) is 1.26× the ideal
quarter of np 1 (3792/4 = 948 ms), as four ranks share one laptop's memory
bandwidth, caches and turbo budget. The per-rank optimizer is not sharded,
so `opt_ms` does not shrink either (it grows from 7.7 to 18 ms).

**Across nodes the 100 Mb/s link dominates.** At np 8 the bare `base`
allreduce takes 3.23 s and `comm_ms` is 61% (W-A) and 65% (W-B) of the
step, so np 8 is *slower* than np 4 (2.41× vs 3.09× for W-A). Weak scaling
hides part of it (65–66% efficiency at np 8) because compute per rank stays
at B = 32.

**The collective runs at the link's speed.** Cross-node, every preset
moves at the same rate regardless of size (smoke to full), so the latency
term α of §3 is negligible and the bandwidth term rules. For two ranks one
per node, an allreduce of S bytes must move S across the link in each
direction (reduce-scatter S/2 + allgather S/2): the best `mpi_cuda` level,
2038 ms for `base` (23.1 MB), is 11.4 MB/s, 96% of the 11.8 MB/s TCP
payload rate. At np 8 (2n × 4r) the same bytes take 1.59× longer (3234 ms): between
the 1 S per direction of a node-aware scheme and the 1.75 S of a flat ring
over 8 ranks with two node crossings, so OpenMPI's default algorithm is not
node-aware here. A hierarchical (reduce in node, exchange, broadcast in
node) allreduce would cost at most the np 2 time; it is not proposed,
because it would still leave np 8 at about 2 s of comm per W-B step.

**Load imbalance is negligible.** `comm_ms` minus the bare collective at the
matching preset (W-A = `small`, W-B = `base`):

| Geometry | W-A comm_ms − bare | W-B comm_ms − bare |
|---|---|---|
| np 2 (1n × 2r) | 6.3 − 4.2 = 2.1 ms | 16.2 − 17.4 = −1.2 ms |
| np 4 (1n × 4r) | 11.2 − 12.6 = −1.4 ms | 43.6 − 46.9 = −3.3 ms |
| np 8 (2n × 4r) | 956.3 − 959.1 = −2.8 ms | 3231.1 − 3233.8 = −2.7 ms |

All within the run-to-run variation of the bare collective: the ranks reach
the allreduce together (equal shards, one rank per core).

**CUDA + MPI staging (procedure item 6).** The host-staged `mpi_cuda`
allreduce (two copies of S over PCIe, D-M12) and the CPU `mpi` allreduce at
the same geometry (2n × 1r, spread) reach the same fast level: `small` 603.6
vs 601.5 ms (min of the spread run), `smoke` 119.5 vs 118.9 ms. The staging
copies are therefore below the resolution of these measurements (under
about 1% of the wire time), and M3.4 (pinned staging) is **not proposed** on
this cluster. Whether this OpenMPI is CUDA-aware was not tested; the build
stages through the host (D-M12), and M3.3 was not run.

**Placement (packed vs spread at np 2).** Two ranks on one node (shared
memory) vs one rank on each node (TCP):

| Workload | 1n × 2r step ms (comm) | 2n × 1r step ms (comm) | fwd+bwd per rank, packed / spread |
|---|---|---|---|
| W-A | 2067.2 (6.3) | 2495.9 (689.5) | 2053 / 1884 ms |
| W-B | 5940.4 (16.2) | 7581.5 (2031.5) | 5889 / 5523 ms |

Spread computes 7–9% faster (each rank has a laptop to itself), but the
link costs 0.7 s (W-A) and 2.0 s (W-B) per step, so packed wins by
1.2–1.3×. Fill a node before crossing the link.

**GPUs across nodes.** One M2000M computes a W-A step in 170 ms; the
cross-node allreduce of the `small` gradients alone takes 600 ms. At np 2
the GPUs halve their compute (86.5 ms fwd+bwd) but every step waits for the
link, so `mpi_cuda` np 2 runs at 0.25× (W-A) and 0.14–0.20× (W-B) of one
GPU, and weak-scaling efficiency is 12–18%. On this interconnect CUDA + MPI
is only useful for models whose step is long compared with S / 11 MB/s.

### 4.6 Deviation: bimodal cross-node TCP timings (±3% not met)

Five of the eight GPU np 2 files (`mpi_cuda` strong W-B; `mpi_cuda` and
`mpi_cuda_causal` weak W-A and W-B) and the 2n × 1r allreduce rows of §4.1
do not meet ROADMAP §12's ±3% spread. Cross-node with one rank per node, the
allreduce time takes one of a few discrete levels: for `base` about 2.04 s
(96% of line rate), 3.01 s (1.48×) or 3.96 s (1.94×). The level can change
between launches and within one (the spread `small` sweep: min 601.5,
median 892.2, max 1171.5 ms). The other three GPU np 2 files happened to
hold one level (±0.0%), and the 2n × 4r rows (np 8) were stable (±0.1%). The rows are recorded as measured, with the per-run values in the
table captions, by team decision (2026-12-05, DECISIONS). No conclusion
above depends on the level: even the fastest level leaves CUDA + MPI at np 2
slower than one GPU. TCP tuning of the BTL (socket buffers, eager and
rendezvous limits) is a possible follow-up.

### 4.7 Facts for T-M5 (default attention mode)

- **Speed:** causal-tile is faster than full-tile cuBLAS at one GPU:
  W-A 155.9 vs 170.5 ms (8.6% less), W-B 402.8 vs 449.0 ms (10.3% less),
  `cuda[_causal]` and `mpi_cuda[_causal]` np 1 alike. Over serial: 24.3× /
  27.5× vs 22.2× / 24.7×.
- **Across nodes** the difference disappears in the link time (684.2 vs
  691.9 ms at W-A np 2).
- **Correctness on the cluster** (run after M5.4, at `a36c4b1`): both
  `make equiv ATTENTION=causal` and `make equiv EQUIV_B=mpi_cuda EQUIV_NP=2
  ATTENTION=causal` pass; the causal suites pass except the M3.6 golden
  case `tiny_untied_x10` (1.08e-4 against 1e-4, float only).
- **T-M5 decided (2026-12-05): causal**, with that one case held to 2e-4
  in the float causal builds (DECISIONS).

### 4.8 Transport pinning and superseded rows

The first M5.4 run (02:51–07:47) used OpenMPI's default PML `cm`, which
hands traffic to libfabric (`ofi`). libfabric ignored `btl_tcp_if_include`
and routed cross-node traffic over **Wi-Fi** (interface byte counters:
170 MB over Wi-Fi, 0 over the cable for one `small` sweep); from about 07:00
the Wi-Fi slowed about 5×. Those rows are superseded and kept in the CSVs
(ROADMAP §12: rows are never edited): lines 2-4 of each `_np<N>_` file
(lines 2-7 of `mpi_cuda_causal_m2000m-2n_W-B_np2_strong.csv`), lines 2-19 of
`bench/allreduce_mpi_m2000m-2n.csv`, lines 2-7 of the other two allreduce
files. Serial and `cuda[_causal]` rows (no MPI) are from that run and
stand. The re-run pinned `--mca pml ob1 --mca btl self,sm,tcp`, with
Wi-Fi off on node b; a probe confirmed 168 MB each way over the cable and 0
over Wi-Fi (CLUSTER_INFO.md §2 item 6).
