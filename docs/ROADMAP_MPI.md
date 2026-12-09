# ROADMAP_MPI: data-parallel training on the cluster (Phase M = Phases C + D)

This is the technical plan for the last implementation phase: data-parallel
training with OpenMPI, in two builds from one code base:
- **serial + MPI** (`make COMM=mpi`, formerly "Phase C"): one CPU process per
  rank, the serial kernels;
- **CUDA + MPI** (`make BACKEND=cuda COMM=mpi`, formerly "Phase D"): one rank
  per GPU, the CUDA kernels.

The two former phases are merged into **one MPI phase, Phase M**. Both builds
share every MPI line of code (`src/comm/comm_mpi.cpp`); the CUDA build adds
only the host staging of device buffers decided in B7.1.

It builds on:
- `ROADMAP.md`, the base specification. Its contracts (§2, §4, §6, §8, §9,
  §10, §12) still apply unless this document says otherwise. §4.5 already
  defines the data-parallel semantics this phase implements.
- `ROADMAP_CUDA.md`, especially §9 (Phase D readiness) and B7.
- `docs/HANDOFF.md`, "Phase D notes: collectives on device buffers (B7.1)".
- `docs/DECISIONS.md` (B7.1, B6.5 `max_minutes`, cluster presets).
- `CLAUDE.md`, the working agreement, updated for this phase on
  2026-12-04 (§11).

Sources: `project-proposal.pdf` (MPI plan: broadcast the initial weights,
distribute the training data, average gradients with `MPI_Allreduce` each
step; MPI+CUDA with one rank per GPU; the four-version ablation),
`TinyStories.pdf` (model scale), the roadmaps above, and the code as of
commit `e20ad74`.

**Team decisions of 2026-12-04 are incorporated** (§3):
- `comm_local_rank()` added to `comm.h` (T-M1, D-M5);
- one GPU per rank on the cluster (D-M13; §3.1 explains why more ranks
  per GPU are not expected to help);
- OpenMPI installed in the dev container and its environment setup script
  (T-M2, M0.1);
- two CUDA speedups from the B6.2 review are implemented in this phase,
  before the cluster runs: a faster bit-exact `embedding_backward` (D-M16,
  M3.5) and the B6.3 causal-tile attention as a compile-time build option
  (D-M17, M3.6);
- **decided 2026-12-05:** the official scaling grid (T-M3);
- **decided 2026-12-05:** the cluster's GPU runs use causal-tile attention
  (T-M5);
- **decided 2026-12-06:** the large-dataset runs (T-M4): `large` and
  `huge` on one GPU each.

**The cluster is not available while this phase is written.** The phase is
therefore split in two (§0, §8):
1. **Write now:** every line of code, every test, every script and every
   run procedure, verified as far as the development container (and the
   M2000M GPU machine) allows. The container can run real multi-process MPI
   jobs on its own CPU cores, so the serial+MPI build can be verified for
   correctness before the cluster exists (§2.3, M0.1).
2. **On the cluster, in a later session:** survey the machine, adjust the
   parameterised build and scripts, run the suites, the equivalence protocol,
   the benchmarks and the long runs, and fix what breaks.

---

## 0. How to use this document (humans and LLMs)

- **Task IDs:** every task has an ID (`M2.1`). Prompt with: "Implement task
  M2.1 from ROADMAP_MPI.md, following CLAUDE.md." One task per prompt. Tasks
  in §8 are ordered; do not start a task whose prerequisites are open,
  except where the table says so.
- **Status labels:**
  - **(DECISION):** a default chosen here. It can be overridden with a
    `docs/DECISIONS.md` entry.
  - **(TEAM DECISION):** decided by the team (§3); changing it needs the
    team and a DECISIONS entry. A "pending" team decision may not be
    settled by any task.
  - **(PROPOSED, NEEDS APPROVAL):** a contract or rule change. Implement it
    only after the user approves it; record the approval in DECISIONS first.
  - **(SURVEY):** a value that depends on the cluster and is unknown until
    M5.1. Code must take it as a parameter (Makefile variable, environment
    variable in `scripts/slurm/cluster.env`, or command-line option), never
    as a hard-coded constant.
- **Contracts:** `include/tslm/ops.h`, `backend.h`, `comm.h`, `layout.h`,
  the checkpoint and `log.csv` formats, and the bench CSV columns are
  frozen. The only change in this phase is `comm_local_rank()` in `comm.h`
  (§4.4, D-M5), approved by the team on 2026-12-04 and made in M0.2. Any
  other contract change needs approval and a DECISIONS entry first.
- **Verification levels.** Every task report states the highest level it
  reached, with the real output:

  | Level | Where | What it proves |
  |---|---|---|
  | V0 compile | dev container | `make COMM=mpi` (and `BACKEND=cuda COMM=mpi` with the container's nvcc) builds warning-free |
  | V1 singleton | dev container | `make COMM=mpi test`: the whole suite with one process per test (MPI world of size 1) |
  | V2 local multi-rank | dev container | `make COMM=mpi test-mpi`: the multi-rank tests under `mpirun -np 2` and `-np 4` on the container's cores (oversubscribed if needed) |
  | V3 local GPU | M2000M machine | `BACKEND=cuda COMM=mpi`: V1 and V2 with ranks sharing the one GPU |
  | V4 cluster | the cluster | everything again across nodes, real interconnect, real GPUs |

  The labels **"NOT RUN UNDER MPIRUN"** (stopped below V2), **"NOT RUN ON A
  GPU"** (CUDA code below V3) and **"NOT RUN ON THE CLUSTER"** (below V4)
  are written in the report whenever they apply.
- **Definition of Done (DoD):** each task's table row says which level
  closes it. A task whose DoD needs V3 or V4 stays open until that output
  is back, as Phase B did for GPU runs.
- **Numbers:** every number quoted here is either measured (with its
  source) or labelled an estimate. No timing, speedup or scaling figure may
  be written anywhere unless it is in a committed CSV (CLAUDE.md §1.7, §7).

---

## 1. Goals and non-goals

### Goals

1. **Two working MPI builds** from one code base: `make COMM=mpi`
   (`bin/mpi-float/train_mpi`) and `make BACKEND=cuda COMM=mpi`
   (`bin/mpi-cuda-float/train_mpi_cuda`), with every app the serial build
   has.
2. **Synchronous data parallelism exactly as ROADMAP §4.5 defines it:**
   - one `comm_broadcast(params)` after initialization (or resume);
   - each rank reads its own rows of the global batch;
   - one `comm_allreduce_avg(grads)` per step, before the clip and AdamW;
   - the step order `zero → forward → backward → allreduce → clip → AdamW`
     is unchanged.
3. **Equivalence:** `world × B` ranks reproduce the single-process run with
   global batch `world·B` within the ROADMAP §10 tolerances (serial B=32 ≡
   4 ranks × B=8), for both builds.
4. **The same test suite in every build** (CLAUDE.md §4.15), plus a
   multi-rank suite that runs under `mpirun`.
5. **Cluster tooling** in `scripts/slurm/` only: build, test, equivalence,
   benchmark and training job scripts, written now, parameterised by one
   `cluster.env` file filled in at M5.1.
6. **The proposal's evaluation:**
   - strong and weak scaling of both MPI builds;
   - the four-version ablation (serial, CUDA, MPI, MPI+CUDA) on identical
     workloads;
   - data processed in a fixed wall-clock budget;
   - large-dataset runs with the cluster presets (`large`, `huge`, `full`),
     with train/val loss, perplexity, tokens/s and scored prompt samples.

### Non-goals (Phase M)

- Overlapping communication with backward (bucketed or per-layer
  allreduce). It breaks "one allreduce per step" (ROADMAP §4.3) and is a
  contract change. It may be proposed as an optional experiment after the
  gate, with approval.
- NCCL, Horovod, or any collective library other than OpenMPI (CLAUDE.md
  §1.4, §1.6: needs approval).
- More than one rank per GPU in the official runs (D-M13, §3.1).
- Model or pipeline parallelism, ZeRO-style optimizer sharding, gradient
  compression, mixed precision, asynchronous SGD.
- Multi-threading inside a rank (OpenMP, `MPI_THREAD_MULTIPLE`). Each rank
  stays single-threaded; MPI is initialised with plain `MPI_Init`.
- Fault tolerance beyond "a failed rank ends the job; resume from the last
  checkpoint".
- `MPI_Scatter` of the token data (D-M3 explains why the sharded loader is
  used instead).
- Changing the locked presets, the tokenizer, the data format, or any op's
  semantics. The two CUDA kernel speedups of D-M16/D-M17 change how ops are
  computed on the GPU, not what they compute; the other B6.2 candidates
  (LayerNorm, the `d_logits` memset) are not pursued.

---

## 2. Starting point (what Phases A and B deliver)

### 2.1 The seams already in place (verified by reading the code at `e20ad74`)

| Seam | State | Where |
|---|---|---|
| `comm.h` API | `comm_init(int*, char***)`, `comm_rank`, `comm_size`, `comm_broadcast(real_t*, size_t, int root)`, `comm_allreduce_avg(real_t*, size_t)`, `comm_allreduce_sum_double(double*, int)`, `comm_barrier`, `comm_finalize` | `include/tslm/comm.h` |
| Serial comm | rank 0, size 1, no-op collectives, init/active/finalized lifecycle CHECKs | `src/comm/comm_serial.cpp` |
| MPI comm | **`#error` stub.** Its header comment already maps each call (MPI_Init, MPI_Bcast, one MPI_Allreduce(MPI_SUM) then 1/size, MPI_Allreduce on doubles) | `src/comm/comm_mpi.cpp` |
| Build guards | `#error` for `COMM=mpi` and for `BACKEND=cuda COMM=mpi` | `include/tslm/build_config.h` |
| Makefile | `COMM=mpi` sets `CXX := $(MPICXX)` (stops with a message if missing); `%_$(COMM).cpp` variant selection; `TRAIN_SUFFIX` gives `train_mpi` / `train_mpi_cuda`; `CFG_TAG = $(MODE)-$(BACKEND)-$(COMM)-$(REAL)` | `Makefile` |
| Loader | `open(path, B, T, seed, rank, world, &err)`; global permutation; rank r takes rows `[r·B, (r+1)·B)` of step s's global slice; `LoaderState{epoch, step}` is global; the token file is `mmap`ped read-only | `include/tslm/dataset.h` |
| Training loop | one `comm_allreduce_avg(model->grads, num_params_padded)` per step, then `comm_allreduce_sum_double(&loss, 1)` and `loss /= world`; `comm_broadcast(params)` after init or resume; rank 0 (`lead`) writes `log.csv`, `manifest.txt`, checkpoints and samples; `comm_barrier()` after a checkpoint; every rank reads the same checkpoint on resume | `src/train/train.cpp` |
| Wall-clock budget | `max_minutes` exists but `train_run` CHECK-fails if `max_minutes > 0` and `world > 1` ("single-process only until Phase C") | `src/train/train.cpp`, DECISIONS 2026-12-04 |
| Validation | `evaluate` sums per-rank losses with `comm_allreduce_sum_double` and divides by `n_batches · comm_size()`; each rank evaluates its rows of the fixed val batches | `src/train/eval.cpp` |
| Bench | broadcasts params; `ranks = world`; `global_batch = B·world`; tok/s counts all ranks; rank 0 writes the CSV row | `src/train/bench.cpp` |
| Apps | `train`, `bench`, `eval_loss` call `comm_init`, then `dev_init(0)` with the comment "Phase D: the node-local rank", then `comm_finalize`. `generate`, `eval`, `gradcheck`, `dump_init`, `dump_step` never call comm | `apps/*.cpp` |
| Device mapping | `dev_init(local_rank)` selects CUDA device `local_rank % device_count` | `backend.h`, `backend_cuda.cu` |
| Device-pointer readiness | `test_comm_device` (a recording fake that defines every `comm_*` symbol) checks that grads and params reach comm as device pointers in the CUDA build, and host pointers in the CPU build | `tests/test_comm_device.cpp`, B7.1 |
| Equivalence tooling | `bin/dump_step` (hard-coded "rank 0 of 1"), `bin/compare_tensors`, `scripts/equiv.sh` (`EQUIV_B=cpu|cuda`), cross-build resume | B0.5, B5 |
| Bench tooling | `scripts/bench.sh` (`BIN`, `VERSION`, `TAG`, `MACHINE_ID`), `scripts/speedup.sh` | B6.4 |
| Test harness | `tests/test.h`: `run_in_child` forks and execs `/proc/self/exe` with `TSLM_TEST_CHILD_CASE`/`INDEX` (death tests); 22 test files use it; 8 test files call `comm_init` via `ensure_comm()` | `tests/` |
| Cluster scripts | `scripts/slurm/` holds only `.gitkeep` | |
| Presets | locked `smoke`, `small`, `base`; cluster presets `large` (14.6 M tied params), `huge` (30.5 M), `full` (55.8 M); `batch_size` is the **per-rank** micro-batch in every config | `configs/`, DECISIONS 2026-12-03 |

### 2.2 Known defects to fix in this phase

1. **`BIN_DIR` collision.** The Makefile computes `BIN_DIR = bin` for every
   release-float CPU build, so `make COMM=mpi` would overwrite the serial
   apps in `bin/`. MPI builds need their own directories (§4.2).
2. **`dump_step` is single-rank** ("rank 0 of 1"); the §10 protocol at
   world > 1 needs a multi-rank variant (M2.3).
3. **`max_minutes` is refused at world > 1** (D-M7 replaces the CHECK).
4. **`run_in_child` under `mpirun`** would hand OpenMPI's environment
   (`OMPI_*`, `PMIX_*`) to the exec'd child, which would then try to join
   the parent's job. Death tests must never run under `mpirun`, and the
   child's environment must be scrubbed as a safety net (M0.4).

### 2.3 The development container and MPI (checked 2026-12-04)

- OpenMPI is **not installed**. `apt-cache policy` lists `openmpi-bin` and
  `libopenmpi-dev` **4.1.6-7ubuntu2** (Ubuntu noble) as installable. Not yet
  installed or tried.
- The container has **4 cores** (`nproc`) and `/usr/bin/nvcc`, but no GPU.
- So V0, V1 and V2 (§0) are reachable in the container for the CPU build
  once M0.1 installs OpenMPI; V0 for the CUDA+MPI build if nvcc and
  `mpicxx` cooperate.
- The container runs as root: OpenMPI refuses that unless
  `OMPI_ALLOW_RUN_AS_ROOT=1` and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` are set
  (or `--allow-run-as-root`). That setting belongs in the test launcher
  variables (§4.2), never in code, and never on the cluster.
- A fresh container does not keep packages: M0.1 also proposes adding the
  install to the environment's setup script (the user approves that).

### 2.4 Phase B items still open that interact with this phase

Status 2026-12-04, all on the M2000M machine:
- **Done:** B6.1 (nvprof profile, `bb217f6`), B6.2 (`08b71fe`), B6.3
  (`7675d40`), B6.4 (`f9914ea`; post-B6.2 re-run `9682972`).
- **B7.1: done.** `test_comm_device` passed on the GPU (float, double,
  memcheck) in a full `scripts/b5_check.sh` PASS at `3f588c8` (DECISIONS
  "B7.1 closed").
- **B6.5: runs recorded** (`3f588c8`: budget runs, `small` and `base`
  epochs). Only the two-rater scoring of the samples is open.
- **CUDA Complete gate: signed off** 2026-12-04 at `30aed7a`.

Phase M does not depend on their timing results, but:
- M3.x (CUDA+MPI) builds on the B7.1 staging decision (D-M12), which is
  now GPU-verified; its own GPU run (V3) needs a separate session.
- The four-version ablation (M5.4) needs single-GPU CUDA numbers on the
  **cluster's** GPU, not the M2000M ones; B6.4's M2000M CSVs are not reused
  for cluster speedups.

---

## 3. Decisions

### Settled here (DECISION unless marked)

| ID | Decision |
|---|---|
| D-M1 | **One phase, task prefix `M`.** Phases C and D are developed together; the CPU build leads (it can be verified in the container), the CUDA build follows the same file with a compile-time staging branch. |
| D-M2 | **Everything cluster-specific is a parameter (SURVEY).** Scheduler, module names, `MPICXX`, `MPIRUN`, launcher flags, `CUDA_ARCH`, `NVCC`, `NVCC_CCBIN`, partition, account, data paths: Makefile variables or `scripts/slurm/cluster.env`. No hostname, path, user name or partition appears in code or in any file outside `scripts/slurm/` (CLAUDE.md §9). |
| D-M3 | **Data distribution = the sharded loader, not `MPI_Scatter`.** Every rank opens the same token file (mmapped, read-only, page cache shared by the ranks on a node) and copies only its rows of each global batch (ROADMAP §4.5). This is what the proposal's "scatter the training data" means in effect, with no token traffic on the network and no change to the loader. It needs the token files on a filesystem every node can read (SURVEY), or copied to node-local storage by the job script before launch. |
| D-M4 | **Collectives:** `comm_broadcast` = one `MPI_Bcast`; `comm_allreduce_avg` = one `MPI_Allreduce(MPI_IN_PLACE, ..., MPI_SUM)` then `p[i] = p[i] / real_t(world)` on the host; `comm_allreduce_sum_double` = `MPI_Allreduce(MPI_IN_PLACE, ..., MPI_DOUBLE, MPI_SUM)`. Datatype follows `real_t` (`MPI_FLOAT` / `MPI_DOUBLE`). With `world == 1` every collective returns immediately without calling MPI (no division, no copy), so a singleton run is bit-identical to the serial build. Counts are `int` in MPI: `CHECK(n <= INT_MAX)` (the largest preset, `full`, has about 55.8 M parameters, far below 2³¹; chunking is not implemented and must fail loudly if ever needed). |
| D-M5 | **(TEAM DECISION, approved 2026-12-04, T-M1) `int comm_local_rank();` in `comm.h`:** this process's rank among the ranks on its node, computed once in `comm_init` with `MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, ...)`; 0 in the serial comm. Apps then call `dev_init(comm_local_rank())`, as CLAUDE.md §4.13 and B7.2 anticipate. §4.4 gives the change and its impact. |
| D-M6 | **Separate binary directories:** `bin/mpi-<real>/` (CPU MPI release), `bin/mpi-cuda-<real>/` (CUDA MPI release), `bin/mpi-<mode>-<real>/`, `bin/mpi-cuda-<mode>-<real>/` otherwise. The serial `bin/` and CUDA `bin/cuda-*/` are untouched. |
| D-M7 | **Wall-clock budget across ranks:** rank 0's clock decides. With `max_minutes > 0`, after each step every rank contributes a stop flag to one `comm_allreduce_sum_double` call (rank 0: 1.0 if its budget is spent, others 0.0); all ranks stop on the same step when the sum is ≥ 1. No contract change; the extra 8-byte allreduce happens only when a budget is set. The world > 1 CHECK is removed. |
| D-M8 | **Error handling:** `comm_init` sets `MPI_ERRORS_RETURN` on `MPI_COMM_WORLD`; every MPI call goes through an `MPI_CHECK(call)` macro local to `comm_mpi.cpp` that CHECK-fails with `MPI_Error_string`, the call text and the rank. A CHECK failure on any rank calls `abort()`; the job must then end (OpenMPI's `mpirun` and Slurm's `srun` kill the remaining ranks when one exits abnormally; M2.2 tests this). No code calls `MPI_Abort` outside `comm_mpi.cpp`. |
| D-M9 | **Output discipline:** only rank 0 writes run files (log, manifest, checkpoints, samples, bench rows) and progress output. Other ranks print only CHECK failures and warnings. Launch scripts use `--tag-output` (OpenMPI) or `--label` (srun) so stderr lines name their rank. |
| D-M10 | **Determinism:** same seed, same build, same world size and same job geometry (nodes × ranks per node) ⇒ bit-identical runs (tested in M2.2 locally and M5.3 on the cluster). No bit-identity is promised across world sizes or geometries; the §10 tolerances apply there. If a determinism test fails on the cluster, pin OpenMPI's allreduce algorithm in `cluster.env` (`OMPI_MCA_coll_tuned_use_dynamic_rules=1`, `OMPI_MCA_coll_tuned_allreduce_algorithm=<n>`) and record it in DECISIONS. |
| D-M11 | **Rank-agreement check:** all ranks must hold bit-identical params after every step (the allreduce gives every rank the same bits in practice, but MPI does not guarantee it). A new training config key `sync_check_every` (default 0 = off; tests and the first cluster runs use it) makes every rank hash its params and compare via `comm_allreduce_sum_double` (§4.5). A mismatch is a CHECK failure. Fallback if it ever fires: replace the allreduce by `MPI_Reduce` to rank 0 plus `MPI_Bcast` (identical bits by construction, slower), with a DECISIONS entry. |
| D-M12 | **Device buffers: host staging, as decided in B7.1** (HANDOFF "Phase D notes"): one host buffer of `num_params_padded` reals, allocated on first use, reused; `copy_d2h → MPI → copy_h2d`; a larger request is a CHECK failure. CUDA-aware MPI is an optional later switch (M3.3) only if the cluster's OpenMPI reports it and a benchmark shows it faster. Pinned staging needs a `backend.h` proposal (M3.4) and is only proposed if staging copies are measured as significant. |
| D-M13 | **(TEAM DECISION, 2026-12-04) Rank-to-GPU mapping: one rank per GPU on the cluster.** `dev_init(local_rank)` already maps to `local_rank % device_count`; when `local_size > device_count` (more ranks than GPUs on a node), `comm_init`/the app prints one rank-0 warning. Sharing a GPU is allowed only for the V3 local tests on the M2000M, never in the scaling tables. If the scheduler restricts each rank to one visible GPU (`CUDA_VISIBLE_DEVICES` per task), `device_count` is 1 and the mapping still works. §3.1 explains why more ranks per GPU are not expected to help. |
| D-M14 | **Cluster CUDA toolkit (SURVEY):** D-B1 pins nvcc 12.9 for the M2000M (sm_50). On the cluster, use the toolkit it provides if it can target the cluster GPU's architecture, with `CUDA_ARCH` set to it; record both in DECISIONS. The CUDA rules (FP32, no fast math, no TF32, deterministic reductions, cuBLAS only for matrix products) are unchanged. On Ampere or newer GPUs, M5.2 must check that cuBLAS does not use TF32 (handle math mode and `NVIDIA_TF32_OVERRIDE`), because the §10 tolerances and D-B4 assume full FP32. |
| D-M15 | **Two test suites:** (a) the existing suite, run by `make COMM=mpi test` exactly as today: one process per test binary, an MPI world of size 1 (singleton `MPI_Init`, no `mpirun`); (b) a new multi-rank suite `tests/mpi/*.cpp`, run by `make COMM=mpi test-mpi` under `$(MPIRUN) -np N` for each N in `MPI_TEST_NP` (default `2 4`). Multi-rank tests never use `run_in_child`, never call `exit` on one rank only, and must finish in under a minute each. |

### Decided by the team, 2026-12-04 (TEAM DECISION)

| ID | Question | Decision |
|---|---|---|
| T-M1 | Approve the `comm_local_rank()` contract addition (D-M5)? | **Approved.** M0.2 makes the change and records it in DECISIONS (date, change, reason, impact on all four builds). For the cluster runs the team expects **one GPU per rank** (D-M13); more ranks per GPU only if gains are expected (§3.1: none are). |
| T-M2 | May the dev container install OpenMPI 4.1.6 from apt, and may the environment's setup script do so for future sessions (M0.1)? | **Approved**, for both the container and the environment setup script. OpenMPI is already in the expected library set (CLAUDE.md §1.4). |

### Decided by the team, 2026-12-05 (TEAM DECISION)

| ID | Question | Decision |
|---|---|---|
| T-M3 | Which strong-scaling global batch and which world sizes form the official scaling table (M5.4)? | **Adopted as proposed**, stated for the two-laptop cluster (M5.1). **Strong scaling:** gB = 32 for W-A and W-B, B = 32/world, CPU (`mpi`) world ∈ {1, 2, 4, 8} and GPU (`mpi_cuda`) world ∈ {1, 2}. **Weak scaling:** B = 32 per rank up to the largest world the cluster holds, 8 CPU ranks (2 nodes × 4 cores, no oversubscription) or 2 GPU ranks (one per node, D-M13). World 8 always spans both nodes (100 Mb/s link). DECISIONS, 2026-12-05. |
| T-M5 | Which attention mode (D-M17: `ATTENTION=cublas` or `causal`) do the cluster CUDA runs use by default (M5.5, M5.6, and the main ablation table)? | **`causal`.** It is 8.6% (W-A) and 10.3% (W-B) faster on one cluster GPU (M5.4), and on the cluster both `make equiv ATTENTION=causal` and `make equiv EQUIV_B=mpi_cuda EQUIV_NP=2 ATTENTION=causal` pass. The cluster's GPU runs use `cuda_causal` / `mpi_cuda_causal`; the cuBLAS rows are supplementary. The build default stays `ATTENTION=cublas` (D-B2). With it, the float causal builds hold the golden case `tiny_untied_x10` to 2e-4 instead of 1e-4 (gradients and AdamW grad norm; every other case and build keeps 1e-4). DECISIONS, 2026-12-05. |
| T-M4 | Which cluster preset and token budget for the large-dataset run (M5.6)? | **Two single-GPU `cuda_causal` runs, one per node, at the same time** (decided 2026-12-06 after the measured step times; the cluster is two laptops, so "the allocation" is the team's time). Node a: **`large`, one epoch** of the full train set at gB 32 (56,620 steps, about 14.3 h), preset lr 5e-4. Node b: **`huge` at gB 24** (it does not fit at 32 in 4 GB), one epoch (75,493 steps, about 27.4 h), with the lr chosen by a short sweep on node b first (the preset's 4e-4, the square-root rule 3.46e-4, the linear rule 3e-4; warmup 667 steps, the preset's 500 in tokens). The two runs' global batches differ; the record states each run's lr and gB (§7 item 9). DECISIONS, 2026-12-06. |

### CUDA speedups carried into Phase M (TEAM DECISION, 2026-12-04)

The B6.2 review (`docs/PROFILE_CUDA.md`, "Estimated gains of the open
candidates") estimated the remaining CUDA kernel speedups. The team chose
to implement two of them in Phase M, before the cluster runs, so the
cluster measures the faster CUDA build. LayerNorm (an estimated 1–3 ms of a
182 ms W-A step under the double-statistics rule) and removing the
`d_logits` memset (an `ops.h` change) are not pursued. The Phase B results
(B6.1–B6.5) stay as recorded, on the kernels they measured.

| ID | Decision |
|---|---|
| D-M16 | **Bit-exact `embedding_backward` by token groups (M3.5).** Replaces the column-owner `dwte` kernel (C threads walking all N rows in order; 4.48 ms per W-A step, latency-bound) in every CUDA build. Estimate: ≈ 4 ms per step saved in both `small` and `base`, ≈ 3.7 min per one-epoch run (ESTIMATE, not measured). **Rules:** (1) the result stays **bit-exact** vs serial (HANDOFF): each `dwte[v, c]` receives its `dout[n, c]` terms in increasing n, exactly serial's order; (2) the grouping of positions by token is integer-only and **stable** (positions of a token in increasing n). No floating-point atomics; integer atomics only where the result cannot depend on scheduling (e.g. histogram counts), never to choose an element's position; (3) no allocation in the op: the integer scratch (about N + V + 1 int32) is created once by `backend_cuda` in `dev_init` with fixed caps, reached through `cuda_internal.h` (not a contract header), and a larger N or V is a CHECK failure naming the cap; (4) `dwpe` keeps its current kernel unless the profile shows otherwise. |
| D-M17 | **Causal-tile attention as a compile-time option (M3.6).** A new Makefile variable `ATTENTION=cublas|causal` (default `cublas`; CUDA builds only, `BACKEND=cpu` with `causal` is a `$(error)`, since serial attention is already triangular). With `causal`, `ops::attention_forward/backward` in `src/ops/attention_cuda.cu` call the B6.3 `causal::` implementation, selected by a preprocessor define, never at run time (CLAUDE.md §4.10). Estimate from `bench/attention_cuda.csv` (pre-B6.2 kernels): ≈ 14.7 ms per W-A step (≈ 13.8 min per `small` epoch) and ≈ 45.4 ms per W-B step (≈ 43 min per `base` epoch), ESTIMATES, not measured in the model. **Rules:** (1) cuBLAS stays the default (D-B2); bespoke attention products are allowed by CLAUDE.md §1.6 because they are written for this project, but switching the default is T-M5; (2) the option changes the binary, so it is part of the configuration tag, the stamp and the binary directory (`bin/cuda-causal-<real>/`, `bin/mpi-cuda-causal-<real>/`, and the same with a mode); (3) bench rows use `version` `cuda_causal` / `mpi_cuda_causal` (as `bench/attention_cuda.csv` already does), manifests record `attention=causal|cublas`, and every speedup table states the mode; (4) the whole CUDA suite, the double build, `sanitize` and `make equiv` must pass in **both** modes (one suite for every build, D-B7); (5) the 64×64 tiles were tuned on sm_50; retuning for the cluster GPU is optional and measured. |

### 3.1 More than one rank per GPU? (supports D-M13)

Not expected to help, so it is not planned:
- With synchronous data parallelism, k ranks on one GPU split the same
  work into k smaller batches that **time-share** the GPU. Kernels from
  different processes do not run concurrently without NVIDIA MPS (an extra
  daemon this project does not use); the GPU time-slices between contexts.
- Each rank holds its own params, grads, `m`, `v`, CUDA context and cuBLAS
  handle, so the fixed memory grows k-fold and leaves less room for the
  activation arena (which is what limits `huge` and `full`, HANDOFF memory
  table).
- The allreduce gets more participants, and each rank adds its own two
  staging copies per step.
- Smaller per-rank batches give smaller GEMMs, which use the GPU less
  efficiently.

The only case where it could help is a GPU left idle by one rank (host-side
data loading, staging copies, launch overheads at small presets). If the
cluster profile (M5.4, or the B6.1 nvprof method) shows substantial idle GPU
time, one 2-ranks-per-GPU measurement may be added as a labelled
experiment in `docs/PROFILE_MPI.md`, never in the scaling tables.

---

## 4. Architecture of the MPI builds

### 4.1 Files

| File | Status | Contents |
|---|---|---|
| `src/comm/comm_mpi.cpp` | rewrite (M1.1, M1.2, M3.1) | The only file that includes `<mpi.h>`. Init, rank, size, local rank, collectives, lifecycle CHECKs, `MPI_CHECK`, the CUDA staging branch (`#if defined(TSLM_BACKEND_CUDA)`). Header comment: semantics of each call, the reduction (in-place SUM, then division by world on the host), datatype mapping, the size-1 short-circuit, staging buffer rules. |
| `include/tslm/build_config.h` | edit (M0.3) | Remove the two `#error` guards; keep `BUILD_COMM`. |
| `include/tslm/comm.h` | edit after approval (M0.2) | Add `int comm_local_rank();` and its semantics line. |
| `src/comm/comm_serial.cpp` | edit after approval | `comm_local_rank()` returns 0, with the same lifecycle CHECKs. |
| `tests/test_comm_device.cpp` | edit after approval | Its fake comm defines `comm_local_rank()` too. |
| `apps/train.cpp`, `apps/bench.cpp`, `apps/eval_loss.cpp` | edit (M1.3) | `dev_init(comm_local_rank())`. |
| `src/train/train.cpp` | edit (M1.3, M1.4) | D-M7 budget agreement; D-M11 `sync_check_every`; `world_size` line in `manifest.txt`. |
| `src/train/config*` | edit (M1.4) | `sync_check_every` key (int ≥ 0, default 0), validated; listed in README's config table. |
| `src/train/dump_step.cpp`, `apps/dump_step.cpp` | edit (M2.3) | Multi-rank: run under `mpirun`; rank 0 writes the allreduced grads and the averaged loss. |
| `tests/mpi/` | new (M0.4 onward) | Multi-rank test programs (`test_mpi_comm.cpp`, `test_mpi_shard.cpp`, `test_mpi_train.cpp`, `test_mpi_resume.cpp`, `test_mpi_device.cpp`, ...), and `tests/mpi/mpi_test.h` (rank-aware assertions, §6.2). |
| `tests/test.h` | edit (M0.4) | `run_in_child` scrubs `OMPI_*`, `PMIX_*`, `PMI_*`, `SLURM_STEP_*` from the child's environment and refuses (CHECK) to fork when `comm_size() > 1`. |
| `apps/bench_allreduce.cpp` | new (M2.4) | Dev tool: times `comm_allreduce_avg` on a `num_params_padded`-sized buffer of each preset, prints a table (median of N, after warmup). |
| `Makefile` | edit (M0.3, M0.4) | §4.2. |
| `scripts/equiv.sh` | edit (M2.3) | `EQUIV_B=mpi|mpi_cuda`, `EQUIV_NP`, `MPIRUN`. |
| `scripts/bench.sh` | edit (M2.4) | `NP`, `LAUNCH`, `SCALING=strong|weak` (§7). |
| `scripts/mpi_local.sh` | new (M0.4) | The container/workstation launcher: sets the root-allow variables only when run as root, `--oversubscribe`, `--tag-output`, `timeout`. |
| `scripts/slurm/` | new (M4.1) | `cluster.env.example`, `survey.sh`, `common.sh`, `build.sbatch`, `test.sbatch`, `equiv.sbatch`, `bench.sbatch`, `train.sbatch`, `README.md` (§4.7). |
| `src/ops/embedding_cuda.cu`, `src/backend/backend_cuda.cu`, `src/backend/cuda_internal.h` | edit (M3.5) | D-M16: token-grouped `dwte` kernel and its integer scratch, created once in `dev_init` with fixed caps. |
| `src/ops/attention_cuda.cu`, `include/tslm/attention_causal.h`, `Makefile` | edit (M3.6) | D-M17: `ATTENTION=cublas|causal`, the compile-time switch to the B6.3 `causal::` products, tag/stamp/bin directory, bench `version`, manifest line. |
| `docs/PROFILE_MPI.md` | new (M2.4, M5.4) | Allreduce cost model, comm share of step time per world size, staging cost (CUDA). |
| `docs/RUNS.md` | edit (M4.2, M5.x) | Cluster run procedures and results. |
| `THIRD_PARTY.md` | edit (M0.1, M5.1) | OpenMPI versions (container and cluster), license (BSD-3-Clause-style "New BSD"), use. |
| `README.md` | edit per task | MPI build, test, run and bench commands, only once each was run. |

### 4.2 Build system (Makefile)

- **Guards:** `build_config.h` no longer rejects `COMM=mpi`. Unsupported
  combinations still fail at build time (for example `MODE=profile
  COMM=mpi` if gprof under MPI is not supported: `$(error ...)`).
- **Compilers:** `COMM=mpi` sets `CXX := $(MPICXX)` (default `mpicxx`).
  For CUDA+MPI, `.cu` files are still compiled by `$(NVCC)`; they never
  include `<mpi.h>` and need no MPI flags. The link is done by `$(CXX)`
  (`mpicxx`) with `-lcublas -lcudart`, as today.
- **`BIN_DIR` (D-M6):** compute a prefix from `BACKEND` and `COMM`:
  `cpu/serial → bin`, `cuda/serial → bin/cuda-`, `cpu/mpi → bin/mpi-`,
  `cuda/mpi → bin/mpi-cuda-`; then append `$(MODE)-` unless release, then
  `$(REAL)`. Release serial float stays exactly `bin/` (unchanged). Add a
  test (`test_build` or a Makefile check) that two different `CFG_TAG`s
  never share a `BIN_DIR`.
- **Stamp:** the configuration stamp (already used for nvcc) also includes
  `$(MPICXX) --showme` (or `-show`) and `ompi_info --version` (first line)
  when `COMM=mpi`, so a different MPI rebuilds everything.
- **New variables:**

  | Variable | Default | Use |
  |---|---|---|
  | `MPICXX` | `mpicxx` | the MPI C++ wrapper |
  | `MPIRUN` | `mpirun` | the launcher for `test-mpi`, `equiv`, local bench |
  | `MPIRUN_FLAGS` | empty | extra flags (`--oversubscribe`, `--bind-to core`, `--mca ...`) |
  | `MPI_TEST_NP` | `2 4` | world sizes for `test-mpi` |
  | `MPI_TEST_TIMEOUT` | `300` | seconds per multi-rank test program (`timeout`), so a deadlock fails instead of hanging |
  | `ATTENTION` | `cublas` | CUDA builds: `causal` selects the B6.3 causal-tile attention products (D-M17); part of the configuration tag and binary directory |

  `scripts/mpi_local.sh` supplies `--oversubscribe` and the root-allow
  environment in the container; the cluster uses `scripts/slurm/`.
- **Targets:**
  - `make COMM=mpi` builds every app into `bin/mpi-float/`.
  - `make COMM=mpi test` runs the existing suite as singletons (unchanged
    recipe).
  - `make COMM=mpi test-mpi` builds `tests/mpi/*.cpp` and runs each under
    `$(MPIRUN) $(MPIRUN_FLAGS) -np N` for each `N` in `MPI_TEST_NP`, each
    wrapped in `timeout $(MPI_TEST_TIMEOUT)`. In a `COMM=serial` build the
    target stops with one message ("test-mpi needs COMM=mpi").
  - `make BACKEND=cuda COMM=mpi test` / `test-mpi`: the same with the CUDA
    kernels. `tests/mpi/*_cuda*` programs are built only when
    `BACKEND=cuda`.
  - `make COMM=mpi debug`: ASan/UBSan under MPI. OpenMPI's own allocations
    cause leak reports; a committed suppression file
    `tests/mpi/lsan.supp` (MPI-internal frames only, reviewed in M0.4) is passed via
    `LSAN_OPTIONS`. Never suppress our own frames.
  - `make equiv EQUIV_B=mpi EQUIV_NP=4` (M2.3).
  - `make dist` unchanged; it must still reject Python.

### 4.3 `comm_mpi.cpp` specification

State (file-static): `g_state` (uninitialised / active / finalized), `g_rank`,
`g_size`, `g_local_rank`, `g_local_size`, and in CUDA builds the staging
buffer pointer and its capacity.

| Function | Behaviour |
|---|---|
| `comm_init(&argc, &argv)` | CHECK uninitialised. `MPI_Init(argc, argv)`. Set `MPI_ERRORS_RETURN` on `MPI_COMM_WORLD`. Cache `g_rank`, `g_size`. Split `MPI_COMM_TYPE_SHARED` to get `g_local_rank`, `g_local_size`, then free that communicator. Set active. No output. |
| `comm_rank()`, `comm_size()`, `comm_local_rank()` | CHECK active; return the cached values (never call MPI per step). |
| `comm_broadcast(p, n, root)` | CHECK active, `0 <= root < size`, `n <= INT_MAX`, `p != nullptr || n == 0`. `size == 1`: return. CPU: `MPI_Bcast(p, n, MPI_REAL_T, root, MPI_COMM_WORLD)`. CUDA: root `copy_d2h` into the staging buffer, `MPI_Bcast` the buffer, non-roots `copy_h2d`. |
| `comm_allreduce_avg(p, n)` | Same CHECKs. `size == 1`: return. CPU: `MPI_Allreduce(MPI_IN_PLACE, p, n, MPI_REAL_T, MPI_SUM, MPI_COMM_WORLD)`, then `p[i] /= real_t(size)` in index order. CUDA: `copy_d2h` into the staging buffer, the same allreduce and division on the buffer, `copy_h2d`. |
| `comm_allreduce_sum_double(p, n)` | CHECK active, `n >= 0`. `size == 1`: return. `MPI_Allreduce(MPI_IN_PLACE, p, n, MPI_DOUBLE, MPI_SUM, ...)`. Always host memory (B7.1); never staged. |
| `comm_barrier()` | CHECK active. `size == 1`: return. `MPI_Barrier`. |
| `comm_finalize()` | CHECK active. Free the staging buffer. `MPI_Finalize`. Set finalized. |

Rules:
- `MPI_REAL_T` is a `constexpr`-selected `MPI_Datatype` (`MPI_FLOAT` for
  `float`, `MPI_DOUBLE` for `double`), chosen with `std::is_same` on
  `real_t`, with a `static_assert` that `real_t` is one of the two.
- The staging buffer is allocated with `std::vector<real_t>` or `malloc`
  on the first device collective, sized to the first request (which is
  `num_params_padded`, the broadcast). Any later request larger than it is a
  CHECK failure that names both sizes. It is never reallocated and never
  allocated per step.
- Synchronisation: `copy_d2h`/`copy_h2d` are synchronous `cudaMemcpy` on the
  default stream (HANDOFF), so no extra `dev_sync()` is needed.
- The division happens on the host in both builds, so CPU and CUDA MPI
  builds average identically for the same summed values.
- No allocation, no output, no MPI call in `comm_rank`/`comm_size`.
- Header comment documents all of the above, and that `comm_init` must come
  before `dev_init` in every app.

### 4.4 Contract addition: `comm_local_rank()` (TEAM DECISION, approved 2026-12-04; T-M1)

- **Change:** `comm.h` gains `int comm_local_rank();` ("this process's rank
  among the ranks on its node, in [0, ranks on node); 0 in the serial
  comm; valid between comm_init and comm_finalize").
- **Why:** CLAUDE.md §4.13 and ROADMAP_CUDA B7.2 require apps to call
  `dev_init(local_rank)` with the node-local rank from `comm_init`. The
  apps cannot compute it themselves without including `<mpi.h>` (forbidden
  outside `comm_mpi.cpp`) or reading launcher-specific environment
  variables (cluster-specific code).
- **Impact on other builds:** serial comm returns 0 (behaviour unchanged);
  `test_comm_device`'s fake comm must define it; every app that calls
  `dev_init` changes `0` to `comm_local_rank()`. No change to checkpoints,
  logs, layouts or ops.
- **Tests:** `test_runtime` checks the serial lifecycle (call before init or
  after finalize aborts; returns 0); `tests/mpi/test_mpi_comm.cpp` checks
  `0 <= local_rank < local_size`, that ranks on one host have distinct local
  ranks, and that in a single-node local run `local_rank == rank`.
- **Approved** (T-M1). The alternative considered, binding GPUs in the job
  scripts with `CUDA_VISIBLE_DEVICES`, is not used: it is untestable in the
  container and puts correctness in a shell script. If the scheduler also
  binds one GPU per task, both agree (`device_count` = 1, D-M13).

### 4.5 Training-loop additions

1. **Budget agreement (D-M7):** as specified in §3. The log line "time
   budget of m min reached at step k of N" is printed by rank 0 only;
   `TrainSummary::stopped_by_time` is true on every rank.
2. **Rank-agreement check (D-M11):** every `sync_check_every` steps (and
   after the initial broadcast when the key is non-zero), each rank:
   - copies params to a host scratch with `copy_d2h` (allocated once at
     startup, not per check: it is a setup-time host buffer, not a tensor
     op), and hashes the bytes with the existing `fnv1a64`
     (`include/tslm/token_file.h`, already used for checkpoint payloads and
     the sign-off test; reuse it, do not write a new hash);
   - places the checksum's two 32-bit halves, exactly representable as
     doubles, in slots `2·rank` and `2·rank+1` of a host `double` vector of
     length `2·world` (zeros elsewhere), and calls
     `comm_allreduce_sum_double` on it;
   - CHECK-fails, naming both ranks and the step, if any rank's pair differs
     from rank 0's.
   Cost: one params copy and one tiny allreduce per check; off by default.
3. **Manifest:** add `world_size=<n>` (`local_size` is not recorded: the
   approved contract adds only `comm_local_rank()`; the job scripts record
   the geometry). `manifest.txt` is not a
   frozen format; `log.csv` and checkpoints are unchanged.
4. **Nothing else changes in the step.** In particular the clip, AdamW,
   schedule and loss averaging already follow §4.5 of ROADMAP.md.

### 4.6 Host ↔ device ↔ network data flow per step

```
rank r (CPU build)                      rank r (CUDA build)
loader rows [r·B,(r+1)·B) -> host x,y   same, then copy_h2d(x,y)
forward/backward on host buffers        forward/backward on device buffers
                                        copy_d2h(grads) -> staging (host)
MPI_Allreduce(IN_PLACE, grads, SUM)     MPI_Allreduce(IN_PLACE, staging, SUM)
grads /= world                          staging /= world; copy_h2d(staging)
loss: allreduce_sum_double, /= world    same (host double)
clip (sumsq_reduce) + AdamW             same, on device
```
Per step and rank, the gradient traffic is `num_params_padded ·
sizeof(real_t)` bytes into the allreduce (estimate: ≈ 6.8 MB `small`,
≈ 23 MB `base`, ≈ 223 MB `full`, float, from the tied parameter counts;
the exact padded counts come from `test_layout`). The tokens cross no
network.

### 4.7 Cluster scripts (`scripts/slurm/`, M4.1)

All cluster specifics live here (CLAUDE.md §9). Written now, run at M5.

| File | Purpose |
|---|---|
| `cluster.env.example` | Every SURVEY parameter with a comment and an obviously invalid placeholder: `CLUSTER_NAME`, `MODULES` (list to `module load`), `PARTITION_CPU`, `PARTITION_GPU`, `ACCOUNT`, `QOS`, `CORES_PER_NODE`, `GPUS_PER_NODE`, `GPU_GRES` (e.g. the `--gres` string), `CUDA_ARCH`, `NVCC`, `NVCC_CCBIN`, `MPICXX`, `LAUNCHER` (`srun` or `mpirun`), `LAUNCHER_FLAGS`, `DATA_DIR`, `RUNS_DIR`, `SCRATCH_LOCAL` (node-local dir or empty), `OMPI_MCA_*` overrides. The real `cluster.env` is created at M5.1 from it. Commit it only if it holds no account names, user names or private hostnames; otherwise add it to `.gitignore` and keep `.example` current. |
| `common.sh` | Sourced by every job: `set -euo pipefail`; load `cluster.env` (error if missing or still holding placeholders); `module load`; print a job header (date, `git rev-parse HEAD`, hostnames, `SLURM_*` geometry, `ompi_info --version`, `nvidia-smi` where GPUs exist, compiler versions); a `launch` function that wraps `srun`/`mpirun` with `--tag-output`/`--label` and a `timeout`. |
| `survey.sh` | M5.1: one-node job that records everything in §5's survey table to stdout (pasted into DECISIONS). Read-only; installs nothing. |
| `build.sbatch` | Clean builds of all four configurations (plus `REAL=double` for CPU MPI and CUDA MPI), each to its own `bin/` directory. |
| `test.sbatch` | `make test`, `make COMM=mpi test`, `make COMM=mpi test-mpi` within one node and across 2 nodes; CUDA variants on the GPU partition, including `make BACKEND=cuda COMM=mpi REAL=double test` (team decision 2026-12-04). |
| `equiv.sbatch` | `make equiv` for `EQUIV_B=mpi` (np 2, 4, 8; 1 and 2 nodes) and `EQUIV_B=mpi_cuda` (np = GPUs). |
| `bench.sbatch` | The §7 grid: for each version and world size, `scripts/bench.sh` with the right `BIN`, `VERSION`, `NP`, `SCALING`, `MACHINE_ID`, `TAG`. Exclusive nodes. |
| `train.sbatch` | A resumable training job: computes `max_minutes` from the job's time limit minus a margin, resumes from `ckpt_latest.bin` if present, `--requeue` friendly; one rank per core (CPU) or per GPU (CUDA). |
| `README.md` | How to fill `cluster.env`, submit each job, where output lands, and what to copy back into the repo (CSVs, logs, DECISIONS paste). |

Every script must pass `bash -n` and `shellcheck` (if installed) in the
container, and must also run locally with `LAUNCHER=mpirun` and a
`cluster.env.local` pointing at the container (a dry run of the same code
path at np 2 with smoke data), so its logic is exercised before the cluster
exists.

If the M5.1 survey finds no Slurm (another scheduler, or plain `mpirun`
with a hostfile), only `common.sh`'s `launch` function and the job headers
change; the job bodies stay.

---

## 5. Cluster survey (M5.1, run first in the cluster session)

Unknown until the cluster is available. `survey.sh` collects them; the
results go into a DECISIONS entry and `cluster.env`. The table also lists
what each answer changes.

| Item | How | Affects |
|---|---|---|
| Scheduler and version | `sinfo --version`, `squeue`, or absence | `common.sh` launch; job script headers |
| Partitions, limits, accounts | `sinfo -s`, `scontrol show partition` | `cluster.env`; max job time → `max_minutes` margin |
| Nodes: CPU model, cores, sockets, RAM | `lscpu`, `free -g` on a compute node | ranks per node; CPU bench `machine_id` |
| GPUs per node, model, memory, compute capability, driver | `nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv` | `CUDA_ARCH`; which presets/batches fit (HANDOFF memory table); D-M14 |
| CUDA toolkit(s) | `module avail cuda`, `nvcc --version` | D-M14; whether it can target the GPU; `NVCC_CCBIN` |
| Host compiler(s) | `g++ --version`; `mpicxx --showme` | nvcc host-compiler compatibility; `-march=native` on the login vs compute node (build on a compute node) |
| OpenMPI version, build options, CUDA support | `ompi_info --version`, `ompi_info --parsable --all \| grep mpi_built_with_cuda_support:value` | D-M12 / M3.3; THIRD_PARTY |
| PMI/launcher integration | `srun --mpi=list`; test `srun -n 2` of a hello program vs `mpirun` | `LAUNCHER`, `LAUNCHER_FLAGS` |
| Interconnect | `ibv_devinfo`/`ucx_info -v` if present; `ompi_info \| grep -i -e btl -e pml` | interpreting comm cost; MCA overrides |
| Shared filesystem and node-local scratch | `df -h` on login and compute node; write test across nodes | D-M3 data placement; checkpoint paths |
| Outbound network from nodes | `curl -I` to the dataset host (login node only if allowed) | whether `scripts/download_data.sh` runs on the cluster or data is copied in |
| Singleton `MPI_Init` on compute nodes | run `bin/mpi-float/test_runtime` directly in a job | whether `make COMM=mpi test` works as is |
| Time zone / clock | `date`, `timedatectl` | log timestamps only |

---

## 6. Testing strategy

### 6.1 Suite (a): the existing suite in the MPI builds (V1)

- `make COMM=mpi test` and `make BACKEND=cuda COMM=mpi test` run the same
  binaries as every other build, each as one process (singleton MPI). They
  exercise `comm_mpi.cpp` at `world == 1`: init, lifecycle, the size-1
  short-circuit, and through the training tests, bit-identity with the
  serial results (smoke val 5.7445 and checksum `0d80323551e3bb51` are
  recorded on the serial reference machine; the MPI build on that machine
  must reproduce them exactly, since D-M4 makes size-1 collectives no-ops).
- Death tests (`run_in_child`) keep working: each child is a fresh process
  that calls `MPI_Init` as its own singleton. If singleton init in a child
  is slow or fails in some environment, the fix goes in the launcher
  variables or in `test.h`, never by skipping the test (D-B7 rule; a
  DECISIONS entry is needed for any exception).
- `test_runtime`'s comm lifecycle cases (init twice, call before init,
  call after finalize) must hold for `comm_mpi.cpp` too: these are the same
  CHECK texts.
- `REAL=double`: `make COMM=mpi REAL=double test` (gradcheck through the MPI
  build, singleton).

### 6.2 Suite (b): the multi-rank suite (V2, V3, V4)

`tests/mpi/mpi_test.h` provides:
- `MPI_TEST_CASE(name)` registration like `test.h`, but each case runs on
  every rank in the same order.
- `MPI_EXPECT(cond, fmt, ...)`: evaluated on each rank; failures are
  recorded locally with the rank in the message.
- At the end of each case, the failure counts are summed with
  `comm_allreduce_sum_double`, so **every rank agrees** on pass/fail (no
  rank exits early, no deadlock). Rank 0 prints one line per case and the
  summary (`N cases, M failed` in the same style as `test.h`). Exit status
  is the same on every rank.
- It uses only `comm.h` (never `<mpi.h>`), so it tests the contract, not
  MPI directly.
- Each test program states the world sizes it supports (`MPI_TEST_REQUIRE
  (size divides 8)` etc.) and fails loudly, never silently passes, when run
  with an unsupported size.

Required programs and cases (each with a mutation check, CLAUDE.md §2):

| Program | Cases (run at np 2 and 4 unless noted) |
|---|---|
| `test_mpi_comm` | rank/size/local_rank sanity; broadcast from root 0 and from the last rank of rank-dependent data (bit-exact); `allreduce_avg` of rank-dependent values with a hand-computed expectation, exact at np 2 and 4 (choose values whose sums are exact in float); `allreduce_sum_double` of `n = 1, 3`; `n = 0` is a no-op; a large buffer (`num_params_padded` of `base`) round-trips; every rank ends with bit-identical buffers (hash agreement as in §4.5); `float` and `double` builds |
| `test_mpi_shard` | Sharding equivalence: rank 0 builds a single-process reference (the same `smoke`-sized model on a committed fixture, global batch gB, **no comm calls**), every rank builds the same model with B = gB/world, runs one forward/backward plus `comm_allreduce_avg`, and the averaged loss and every gradient tensor are compared with the reference: loss rel < 1e-4, per-tensor rel-L2 < 1e-3 (ROADMAP §10). In practice the CPU differences should be rounding-level; record the worst values in the test output. Also: the loader rows of all ranks, gathered via a hash per row, equal the single-process batch rows. |
| `test_mpi_train` | 20 smoke steps at world np: (1) two runs bit-identical (log rows and final checksum) (D-M10); (2) params agree across ranks after every step (`sync_check_every=1`); (3) only rank 0 created `log.csv`, `manifest.txt`, checkpoints (other ranks' files absent; use per-test temp dirs, removed at the end); (4) `max_minutes` tiny budget: every rank stops at the same step and `stopped_by_time` holds on all; (5) validation loss identical on all ranks; (6) the final params match a single-process run with the same gB within the §10 bounds (step-0 loss rel < 1e-4; after 20 steps val within 1%) |
| `test_mpi_resume` | (1) same world: train 20 = train 10 + checkpoint + resume 10, bit-identical; (2) across world sizes with the same gB (np 2 × B 4 then np 4 × B 2, or a singleton B 8 resumed at np 2 × B 4): the loader resumes at the same global position and the run matches the uninterrupted one within the §10 tolerances; (3) a checkpoint written by the MPI build loads in the serial build and vice versa (portability, ROADMAP §4.3) |
| `test_mpi_abort` | Run by the Makefile through a small script, not as a normal case: a helper binary in which rank 1 CHECK-fails after `comm_init`; the launcher must return non-zero within `MPI_TEST_TIMEOUT` and must not hang (D-M8) |
| `test_mpi_device` (CUDA only) | The staging path on device buffers: broadcast and `allreduce_avg` on `dev_malloc`ed memory give the same bits as on host memory with the same data; a second, larger request CHECK-fails; params/grads pointers seen by comm are device pointers (reuse `test_comm_device`'s `cudaPointerGetAttributes` check) |

The existing `test_comm_device` keeps passing in every build; it never links
`comm_mpi.o` (it defines the comm symbols itself).

### 6.3 Model-level equivalence (`make equiv`, ROADMAP §10 protocol)

- `scripts/equiv.sh` gains `EQUIV_B=mpi` and `EQUIV_B=mpi_cuda`, with
  `EQUIV_NP` (default 4) and `MPIRUN`.
- Side A: serial, global batch gB (default 32). Side B: `EQUIV_NP` ranks
  with `B = gB / EQUIV_NP` (CHECK divisibility).
- Step 0: `dump_step` on both sides; side B's rank 0 writes the allreduced
  gradients and the averaged loss; `compare_tensors` applies loss rel
  < 1e-4 and per-tensor rel-L2 < 1e-3.
- 100 steps: val loss within 1% relative.
- Cross-build resume: a checkpoint from side B resumes on side A and the
  reverse (as B5 did for CUDA).
- `smoke` on the committed fixture in the container (V2); `small` on
  `data/` where available (V2 if the container has the data, else V3/V4).

### 6.4 What can be verified where

| Check | Container | M2000M machine | Cluster |
|---|---|---|---|
| CPU MPI build, suites (a) and (b), equiv smoke | yes (after M0.1) | yes | yes |
| CPU MPI across nodes, real interconnect | no | no | yes |
| CUDA MPI compile | yes (nvcc + mpicxx, V0) | yes | yes |
| CUDA MPI suites, 2 ranks sharing one GPU | no | yes (V3) | yes, 1 rank per GPU |
| CUDA-aware MPI | no | only if its OpenMPI was built with CUDA | yes if supported |
| Scaling numbers | never (oversubscribed, not representative) | single-node CPU MPI only, labelled with that machine | yes: the official tables |

Timings from the container are never recorded as results.

---

## 7. Performance methodology

All rules of ROADMAP §12 hold (3 warmup steps discarded, median of ≥ 3
runs within ±3%, prewarm, clean build on the measured machine, machine
recorded, speedups only from committed CSVs). Additions for MPI:

1. **CSV rows:** `version` is `mpi` or `mpi_cuda`; `ranks` is the world
   size; `global_batch = B × ranks`. `machine_id` names the cluster, the
   geometry and the hardware, set through `MACHINE_ID` by `bench.sbatch`:
   `<cluster>:<nodes>n x <ranks per node>r:<CPU model>[:<GPU model>:<driver>]`.
   The CSV columns are unchanged.
2. **Files:** `bench/<version>_<tag>_<workload>[_np<N>][_<strong|weak>].csv`
   with `TAG` naming the cluster, so cluster rows never mix with the
   M2000M or Xeon rows.
3. **What `comm_ms` contains:** the allreduce including any wait for slower
   ranks (load imbalance) and, in the CUDA build, the two staging copies.
   `bench_allreduce` (M2.4) measures the bare collective for each message
   size and world size; `docs/PROFILE_MPI.md` compares the two.
4. **Strong scaling:** fixed workload and fixed global batch (W-A and W-B,
   gB = 32; T-M3), `B = 32 / world`. Report median step time, speedup over
   world = 1 of the **same build on the same cluster**, efficiency =
   speedup / world, and the comm share `comm_ms / step_ms`. Small per-rank
   batches lower per-rank efficiency; that is part of the result, not a
   defect.
5. **Weak scaling:** B = 32 per rank, `global_batch = 32 × world`. Report
   tokens/s and efficiency = tok/s(world) / (world × tok/s(1)).
6. **CPU rank placement:** one rank per physical core, bound
   (`--bind-to core`); record whether nodes were filled. Also measure one
   rank per node vs packed nodes for one world size, because ranks on one
   node share memory bandwidth (the serial matmul is bandwidth-sensitive).
7. **Four-version ablation (the proposal's main table):** on the cluster,
   with the same workload (W-A, W-B; gB = 32; same steps):
   - serial: `bin/` on one cluster core;
   - CUDA: `bin/cuda-float/` on one cluster GPU;
   - MPI: `bin/mpi-float/` at np ∈ {2, 4, 8, ...};
   - MPI+CUDA: `bin/mpi-cuda-float/` at np = 1 .. GPUs available.
   The CUDA and MPI+CUDA rows are measured in both attention modes
   (`bin/cuda-causal-float/`, `bin/mpi-cuda-causal-float/`; D-M17). The main
   table uses the T-M5 default and the other mode is a supplementary row.
   Serial attention is always the causal triangle.
   Speedups are relative to the serial row of the same cluster.
   `scripts/speedup.sh` is extended (if needed) to read the new files; it
   names the CPU and GPU of both rows, and whether attention ran full-tile
   or causal-tile (CLAUDE.md §7).
8. **Fixed wall-clock budget ("how much more of the dataset"):** each of
   the four versions trains `small` (and `base` if affordable) for the same
   `max_minutes`; record tokens seen, steps, final val loss and val ppl in
   `docs/RUNS.md` with the log CSVs. Use the B6.5 procedure: set each
   version's `max_steps` from its own W-A median so the cosine completes,
   with `max_minutes` as the hard stop.
9. **Global batch and learning rate:** weak scaling and the fixed-budget
   runs change gB, which may need a different lr. Runs that change gB state
   the lr used; the strong-scaling table never changes gB.
10. **Never quote** a scaling figure from the container or from an
    oversubscribed run.

Expectations (estimates to plan with, not results): the allreduce of
`small`'s ≈ 6.8 MB of gradients is small next to a CPU step of seconds
(serial W-A median 3,987.2 ms on the M2000M laptop's i7-6820HQ,
`bench/serial_i7-6820HQ_W-A.csv`), so CPU MPI strong scaling should be
compute-bound for small world sizes; on GPUs, where the W-A median is
182.0 ms on the M2000M after B6.2 (`bench/cuda_post-b62_W-A.csv`),
the allreduce and the two staging copies are a larger share and may limit
scaling. Measure before believing either.

---

## 8. Task breakdown

Weeks follow the proposal's timeline (W11: MPI+CUDA started; W12: MPI+CUDA done and
large-dataset runs).

**Part 1: write now (no cluster).** Every task's DoD is reachable at V2
(CPU) or V3 (CUDA) without the cluster; the cluster re-runs them in M5.

### M0: setup and infrastructure

| ID | Task | DoD |
|---|---|---|
| M0.1 | Container MPI toolchain (approved, T-M2): install `openmpi-bin` and `libopenmpi-dev` (4.1.6) via apt; record `mpicxx --showme`, `ompi_info --version`, `mpirun -np 4 --oversubscribe hostname` (with the root-allow variables) and a singleton run of a two-line MPI hello program compiled in the scratchpad; add the install to the environment's setup script (approved in principle; the user still confirms the exact script in the approval prompt). THIRD_PARTY entry for OpenMPI (version, license, use). | DECISIONS entry with the real output; THIRD_PARTY updated; nothing in the repo depends on the container's paths |
| M0.2 | Decisions entry "Phase M decisions" (D-M1 … D-M15, T-M1/T-M2 approvals of 2026-12-04, T-M3/T-M4 still open); the approved `comm_local_rank()` contract change (T-M1): `comm.h`, `comm_serial.cpp`, the fake in `test_comm_device.cpp`, `test_runtime` lifecycle cases | `make test`, `make BACKEND=cuda` compile, `make test REAL=double` green; DECISIONS entry with impact on all four builds |
| M0.3 | Build plumbing: remove the `build_config.h` guards; `BIN_DIR` per D-M6 plus a check that configurations never share a directory; `MPICXX`/`MPIRUN`/`MPIRUN_FLAGS`/`MPI_TEST_NP`/`MPI_TEST_TIMEOUT`; MPI in the stamp; `comm_mpi.cpp` skeleton with init/rank/size/local_rank/barrier/finalize real and the three data collectives `CHECK(false, "not implemented: ...")` when `size > 1` (size-1 short-circuit already real) | `make COMM=mpi` builds warning-free into `bin/mpi-float/`; `make COMM=mpi test` green (V1); serial `bin/` untouched (`make` then `make COMM=mpi` leaves `bin/train_serial` byte-identical); serial `make test` green with the recorded values |
| M0.4 | Multi-rank test harness: `tests/mpi/mpi_test.h`, the `test-mpi` target, `scripts/mpi_local.sh`, `run_in_child` environment scrub and its `comm_size() > 1` refusal; one trivial program (`test_mpi_comm` with the rank/size cases). **Moved here (team decision, 2026-12-04):** `comm_allreduce_sum_double` for host doubles (D-M4; the harness agrees on pass/fail through it) with its `test_mpi_comm` cases (`n = 1, 3`, `n = 0`), and the reviewed `tests/mpi/lsan.supp` (§4.2) that makes `make COMM=mpi debug` pass | `make COMM=mpi test-mpi` runs at np 2 and 4 in the container (V2) and prints the per-case lines from rank 0 only; a planted failure on rank 1 only makes every rank report failure and the target exit non-zero; a planted deadlock is killed by the timeout and reported; `MPI_MAX` for `MPI_SUM` in `sum_double` caught; `make COMM=mpi debug` green, and a planted leak in our own code is still reported |
| M0.5 | `scripts/slurm/survey.sh` and `cluster.env.example` (§4.7, §5), written and dry-run in the container (it must degrade gracefully where `sinfo`, `nvidia-smi`, `ompi_info` are missing) | `bash -n`/`shellcheck` clean; container dry-run output shown; NOT RUN ON THE CLUSTER |

### M1: `comm_mpi.cpp` and the apps (CPU)

| ID | Task | DoD |
|---|---|---|
| M1.1 | Lifecycle, `MPI_CHECK`, `MPI_ERRORS_RETURN`, local rank via `MPI_Comm_split_type`, `comm_barrier`, `comm_finalize` (§4.3) | `test_mpi_comm` rank/local-rank cases pass at np 2, 4 (V2); suite (a) green (V1) |
| M1.2 | `comm_broadcast`, `comm_allreduce_avg` for host memory (D-M4); `MPI_REAL_T` (`comm_allreduce_sum_double` landed in M0.4) | All `test_mpi_comm` cases (§6.2) pass at np 2, 4, in float and `REAL=double` builds (V2); mutation checks (wrong root, missing division, `MPI_MAX` for `MPI_SUM`) each caught |
| M1.3 | Apps: `dev_init(comm_local_rank())`; rank-0-only console output audited in `train`, `bench`, `eval_loss`; D-M7 budget agreement replacing the world > 1 CHECK | `test_train`/`test_runtime` budget cases unchanged and green (V1); `test_mpi_train` case (4) passes (V2) |
| M1.4 | D-M11 `sync_check_every` key (config, validation, manifest, README config table) and the check in `train_run`; `world_size` in `manifest.txt` | `test_config` covers the key; `test_mpi_train` case (2) passes, and a planted per-rank perturbation of params (test-only hook through the config, not a code path in release) is caught |

### M2: correctness at world > 1 (CPU MPI; container V2)

| ID | Task | DoD |
|---|---|---|
| M2.1 | `test_mpi_shard` (§6.2): sharding equivalence serial gB ≡ world × gB/world | Passes at np 2 and 4; worst loss rel and grad rel-L2 printed and recorded in DECISIONS |
| M2.2 | `test_mpi_train`, `test_mpi_resume`, `test_mpi_abort` (§6.2) | All pass at np 2 and 4 (V2); each has a mutation check (e.g. rank 1 writes a log → caught; loader ignoring rank → caught; resume at wrong global position → caught) |
| M2.3 | Multi-rank `dump_step`; `scripts/equiv.sh` `EQUIV_B=mpi`/`mpi_cuda`, `EQUIV_NP`; `make equiv EQUIV_B=mpi` | `make equiv EQUIV_B=mpi EQUIV_NP=4` passes for `smoke` in the container with the real numbers in DECISIONS; `small` too if the container has `data/`; README entry |
| M2.4 | Bench for MPI: `scripts/bench.sh` gains `NP`, `LAUNCH` (default `scripts/mpi_local.sh`), `SCALING=strong|weak` (strong: `--batch_size $((32/NP))`, divisibility CHECK); `apps/bench_allreduce.cpp`; `docs/PROFILE_MPI.md` skeleton (method only, no numbers) | `bench.sh` and `bench_allreduce` run at np 2 in the container and write a CSV/table to the scratchpad (not committed, not quoted); README entry for the commands |

### M3: CUDA + MPI (code now; V3 on the M2000M machine)

| ID | Task | DoD |
|---|---|---|
| M3.1 | The CUDA staging branch in `comm_mpi.cpp` (D-M12, §4.3) and `test_mpi_device` | `make BACKEND=cuda COMM=mpi` compiles in the container (V0); on the M2000M machine: suite (a) and `test-mpi` at np 2 (two ranks sharing the GPU, `smoke`-sized cases) pass, with `nvidia-smi`, `nvcc --version`, `ompi_info --version` in the report (V3). Until then: "NOT RUN ON A GPU" |
| M3.2 | `make equiv EQUIV_B=mpi_cuda EQUIV_NP=2` on the M2000M machine (`smoke`, `small` at gB 32: B = 16 per rank fits, from the HANDOFF memory table); `make BACKEND=cuda COMM=mpi sanitize` (memcheck on suite (a); `compute-sanitizer mpirun ...` is not required) | §10 protocol met; output in DECISIONS (V3) |
| M3.3 | Optional, after M5.1: CUDA-aware MPI path (`#if` on a Makefile flag `CUDA_AWARE_MPI=1`, plus a run-time `MPIX_Query_cuda_support()` CHECK), only if the cluster's OpenMPI reports CUDA support | `test_mpi_device` passes in both modes on the cluster; bench shows which is faster; DECISIONS chooses the default |
| M3.4 | Optional: pinned staging buffer, only if M5.4 measures the staging copies as a significant share of `comm_ms`. Needs a `backend.h` proposal (`host_malloc_pinned`/`host_free_pinned`) and approval first | Approval recorded; measured before/after in `docs/PROFILE_MPI.md` |
| M3.5 | D-M16: bit-exact token-grouped `embedding_backward` and its integer scratch in `backend_cuda`. Start after the CUDA Complete gate (B6.5 recorded on the current kernels); does not depend on any MPI task. Follow the B6.2 procedure: nvprof W-A profile before and after (`scripts/profile_cuda.sh`), committed bench CSVs under a new `TAG` (the B6.4 and post-B6.2 CSVs stay as they are), a `docs/PROFILE_CUDA.md` entry with measured before/after | Container: CPU `make test` unchanged, `make BACKEND=cuda` (float, double) compiles warning-free (V0). M2000M (V3): `test_equiv_ops` `embedding_backward` rows bit-exact incl. repeated tokens and the tied head, repeat bit-identical; a test that hits the scratch cap CHECK; `make BACKEND=cuda test` and `REAL=double test`, `sanitize`, `make equiv` green; measured W-A/W-B step change in committed CSVs. Until then: "NOT RUN ON A GPU" |
| M3.6 | D-M17: `ATTENTION=cublas|causal` build option wiring the B6.3 `causal::` products into `ops::attention_forward/backward`; tag, stamp and bin directory; bench `version` `cuda_causal`/`mpi_cuda_causal`; manifest `attention=` line; `scripts/speedup.sh` and `scripts/equiv.sh` accept the mode; README entry. After M3.5 (both change the CUDA build; measure one at a time) | Container (V0): both modes compile warning-free, float and double; `ATTENTION=causal` with `BACKEND=cpu` stops with one message; default build byte-identical in behaviour (cuBLAS). M2000M (V3), in `ATTENTION=causal`: the whole CUDA suite in float and double, `sanitize` (racecheck on the causal GEMM as in B6.3), `make equiv` (§10 protocol for `smoke` and `small`), determinism; W-A and W-B bench CSVs for both modes committed; model-level gain recorded in `docs/PROFILE_CUDA.md`. With MPI (after M3.1): `test-mpi` and `make equiv EQUIV_B=mpi_cuda` in `causal` mode at np 2. Until then: "NOT RUN ON A GPU" |

### M4: cluster job scripts and procedures (written now)

| ID | Task | DoD |
|---|---|---|
| M4.1 | `scripts/slurm/` files of §4.7 | `bash -n`/`shellcheck` clean; each job body dry-run locally through `LAUNCHER=mpirun` with a container `cluster.env.local` at np 2 on `smoke` (the build, test and equiv jobs at least); NOT RUN ON THE CLUSTER |
| M4.2 | `docs/RUNS.md` section "Cluster runs (M5)": the exact order of M5 jobs, what to copy back, how to name CSVs and runs, how to choose `max_steps` and `max_minutes` | Reviewed against §7 and §8; every command in it has been dry-run locally or is marked "cluster only" |
| M4.3 | Data on the cluster: procedure (in `scripts/slurm/README.md`) to get `vocab.json`, `merges.txt`, the token files and the vocab map onto the cluster (download there with `scripts/download_data.sh` + `prepare_data`, or copy the prepared `data/*.bin` from the M2000M machine); size check against the survey's quota | Procedure written; the copy/prepare commands dry-run locally |

**Part 2: on the cluster (a later session).** The prompt for that session
is "Implement task M5.x from ROADMAP_MPI.md, following CLAUDE.md", run with
the repo checked out on the cluster (or with the user pasting job output).
Each task may adjust parameters, scripts and documented procedures; any
code change goes back through V1/V2 in the container before it is trusted.

### M5: cluster verification and results

| ID | Task | DoD |
|---|---|---|
| M5.1 | Run `survey.sh`; fill `cluster.env`; decide `CUDA_ARCH`/toolkit (D-M14), launcher, data placement (D-M3); gather the facts for the team's T-M3/T-M4 discussion (the team decides them, not the task); THIRD_PARTY cluster OpenMPI version | DECISIONS entry with the survey output |
| M5.2 | `build.sbatch` + `test.sbatch`: all four builds (and `REAL=double`, CPU MPI and CUDA MPI) from clean, suite (a) and suite (b) within one node and across two nodes; CUDA MPI at one rank per GPU; TF32 check (D-M14) | Real output in DECISIONS; failures fixed (with container re-verification for code changes) |
| M5.3 | `equiv.sbatch`: `EQUIV_B=mpi` at np 2, 4, 8 across 1 and 2 nodes; `EQUIV_B=mpi_cuda` at np = GPUs available; determinism (D-M10) across two identical jobs; `sync_check_every=1` on a 200-step `small` run | §10 protocol met in every configuration; numbers in DECISIONS |
| M5.4 | `bench.sbatch`: strong and weak scaling for both MPI builds; `bench_allreduce`; the four-version ablation on the cluster's own CPU and GPU (§7), with the CUDA and MPI+CUDA rows in both attention modes (D-M17) | CSVs committed; `docs/PROFILE_MPI.md` filled from them; speedup tables generated by `scripts/speedup.sh`, each naming its attention mode; the facts for T-M5 handed to the team before M5.5 |
| M5.5 | Fixed-budget runs of the four versions (§7.8) | `docs/RUNS.md` table with tokens seen and val loss per version; logs referenced |
| M5.6 | Large-dataset runs with the chosen cluster preset (T-M4) on the full train set via `train.sbatch` (resumable); generate samples from the final checkpoint; score the prompts with the P6 tooling | `docs/RUNS.md` entry; `eval/scores.csv` rows; loss curves plotted under `dev_only/` |
| M5.7 | README (MPI commands verified on the cluster and locally), STATUS only on request, and the "MPI Complete" gate (§12) | Gate checklist ticked with evidence |

---

## 9. Implementation order and dependencies

```
M0.1 ─┬─ M0.3 ── M0.4 ── M1.1 ── M1.2 ─┬─ M1.3 ── M1.4 ── M2.2
      │                                 ├─ M2.1
M0.2 ─┘ (comm_local_rank; M1.3 needs it) ├─ M2.3 ── M2.4
                                        └─ M3.1 ── M3.2   (V3 on the M2000M)
CUDA Complete gate ── M3.5 ── M3.6               (V3 on the M2000M; before M5;
                                                  M3.6's MPI checks after M3.1)
M0.5, M4.1 ── M4.2, M4.3                 (any time after M0.3)
──────────────── cluster available ────────────────
M5.1 ── M5.2 ── M5.3 ── M5.4 ── M5.5 ── M5.6 ── M5.7   (M3.3, M3.4 optional after M5.4)
```

**The CUDA Complete gate is signed off (2026-12-04, at `30aed7a`;
`ROADMAP_CUDA.md` §12).** Only the B6.5 two-rater scoring is still open,
and it does not block Phase M.
- **Every Phase M task may now start**, M3.5 and M3.6 included (they change
  the CUDA kernels that Phase B's results measured; those results stay as
  recorded).
- **The M2000M is free** for V3 runs.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Code "looks right" but never ran with more than one rank | V2 in the container (M0.1) for the CPU build; V3 on the M2000M for CUDA; verification labels in every report (§0) |
| Deadlock: one rank skips a collective (early exit, a rank-dependent branch, a CHECK on one rank) | Every collective is called unconditionally by every rank in the same order; multi-rank tests aggregate failures instead of exiting; `timeout` on every launch; D-M8 abort ends the job; `test_mpi_abort` |
| Ranks drift apart silently (MPI does not guarantee identical allreduce bits on every rank) | D-M11 `sync_check_every`; tests run it every step; fallback Reduce+Bcast |
| Non-determinism across runs from MPI algorithm selection | D-M10: fixed geometry; pin the algorithm via `cluster.env` if needed |
| `run_in_child` death tests misbehave under MPI (inherited `OMPI_*` env, fork after `MPI_Init`) | Suite (a) runs without `mpirun`; child env scrub; refusal to fork at world > 1 |
| Singleton `MPI_Init` not supported or slow on the cluster's compute nodes | Found in M5.1; run suite (a) through `LAUNCHER -n 1` instead (a Makefile/launcher variable, not a test change) |
| `mpicxx`'s host compiler differs from nvcc's (`NVCC_CCBIN`) and the link fails (libstdc++ ABI) | Survey records both; `NVCC_CCBIN` set to the same g++ that `mpicxx --showme` uses; build on a compute node |
| Cluster GPU arch or toolkit differs from the M2000M (sm_50, nvcc 12.9) | D-M14; `CUDA_ARCH`/`NVCC` are variables; the stamp rebuilds on change |
| TF32 silently enabled by cuBLAS on Ampere+ GPUs, breaking §10 tolerances | M5.2 check; set the math mode or `NVIDIA_TF32_OVERRIDE=0`; DECISIONS entry |
| Token files not on a shared filesystem, or slow network FS on random reads | D-M3: stage to node-local scratch in `train.sbatch`; prewarm (ROADMAP §12) |
| Strong scaling makes B per rank tiny (B = 4 at np 8), lowering per-rank efficiency | Expected; report it; weak scaling shows throughput separately |
| Changing world size changes gB and the optimisation trajectory | Equivalence always at fixed gB; runs that change gB state their lr (§7.9) |
| A larger preset does not fit the cluster GPU at B = 32 | HANDOFF memory table; `--batch_size`; `dev_peak_bytes` in the bench row |
| Allocation limits or queue times on the cluster limit how much can be run | Priorities in M5 order; resumable `train.sbatch`; the survey records limits first |
| Speedups misreported (mixing machines, oversubscribed or container timings) | §7 rules; machine and geometry in every row; only committed CSVs; container timings never recorded |
| Cluster account names or hostnames leak into the repo | Only `scripts/slurm/cluster.env` holds them, and it is gitignored if it contains anything private (§4.7) |
| Leak reports from OpenMPI internals under ASan | A reviewed LSan suppression file limited to MPI frames |

---

## 11. LLM working protocol for Phase M

These are now part of CLAUDE.md (applied 2026-12-04: §1.6 cluster target,
§1.7 MPI rules, §2 MPI and cluster verification, measurement procedure and
report items, §3 Phase M commands and variables, §4.4, §4.13, §4.15, §4.16,
§5 MPI code, §6 MPI equivalence, §7 MPI benchmarks, §9, §10, §11, §12,
§13). If this list and CLAUDE.md ever disagree, CLAUDE.md wins.

---

## 12. "MPI Complete" gate

**State (M5.7, 2026-12-07): NOT SIGNED OFF.** Ten items are ticked with
evidence; items 8 and 9 are open. The sign-off is the team's, after M5.6
(`docs/DECISIONS.md`, "M5.7: the MPI Complete gate checklist").

- [x] `make COMM=mpi test` and `make BACKEND=cuda COMM=mpi test` green
  (singleton), plus `REAL=double` for both, on the cluster (output recorded)
  — M5.2 (DECISIONS 2026-12-04): 36/36 and 36/36 (`REAL=double`), 39/39 and
  39/39 (`REAL=double`), on both nodes.
- [x] `make COMM=mpi test-mpi` green at np 2, 4 (container) and across two
  nodes (cluster); `make BACKEND=cuda COMM=mpi test-mpi` green with one
  rank per GPU on the cluster — container np 2 4: 18/18 (re-run in M5.7,
  Open MPI 4.1.6); cluster np 2 4 packed and across nodes 18/18 (M5.2),
  np 8 after the fixture fix ("The np 8 fixture fix on the cluster (V4)");
  CUDA np 2, one rank per node's GPU: 11/11 (M5.2), causal mode in T-M5.
- [x] Serial and CUDA builds unchanged: `make test` green with the recorded
  values (smoke 5.7445, checksum `0d80323551e3bb51` on the serial
  reference machine); `make BACKEND=cuda test` green on a GPU — M5.7 fresh
  build in the container: 36/36, smoke val 5.7445, FNV `0d80323551e3bb51`;
  `make BACKEND=cuda test` 39/39 on both cluster M2000Ms (M5.2).
- [x] `make equiv` with `EQUIV_B=mpi` and `EQUIV_B=mpi_cuda`: §10 protocol
  met for `smoke` and `small`; cross-build and cross-world resume work —
  M5.3: PASS at np 2, 4 (one node) and 2, 4, 8 (two nodes), `mpi_cuda` at
  np 2, with serial ↔ MPI resume in every report; causal `mpi_cuda` PASS
  (T-M5); cross-world resume: `test_mpi_resume` case (2) in `test-mpi`.
- [x] Determinism at fixed geometry and rank agreement
  (`sync_check_every`) shown on the cluster — M5.3.
- [x] M3.5 and M3.6 verified on a GPU: token-grouped `embedding_backward`
  bit-exact; both attention modes pass the whole CUDA suite and `make
  equiv`; T-M5 (default attention mode for the cluster runs) decided from
  M5.4 and recorded in DECISIONS — "M3.5 verified on the M2000M (V3)";
  M3.6 (V3) with its one failure resolved by the approved tolerance change
  in T-M5 (causal 39/39 after it); T-M5 decided 2026-12-05.
- [x] Scaling CSVs (strong and weak, both MPI builds) and the four-version
  ablation committed; `docs/PROFILE_MPI.md` written from them — M5.4,
  `bench/*m2000m-2n*`, `docs/PROFILE_MPI.md` §4.
- [ ] Fixed-budget comparison and a large-dataset run with a cluster preset
  recorded in `docs/RUNS.md`; prompt samples scored — fixed budget done
  (M5.5, RUNS.md §5). **Open:** the M5.6 `large` and `huge` runs are in
  progress; their RUNS.md entry and `eval/scores.csv` rows follow.
- [ ] `scripts/slurm/` complete and documented; no cluster specifics
  elsewhere; no private names committed — the scripts ran every M5 job
  (hostfile mode); M5.7 fixed the launch timeout of long hostfile-mode
  `train.sbatch` runs (V2 only). No cluster host names, addresses or
  account are committed. **Open:** seven Phase B bench manifests
  (`bench/cuda_pre-m35*_W-{A,B}`, `bench/serial_i7-6820HQ-performance_W-*`)
  hold paths under the M2000M machine's home directory, which name its
  user; a team decision is needed (committed bench files are never edited,
  ROADMAP §12).
- [x] `THIRD_PARTY.md` (OpenMPI versions), `docs/DECISIONS.md`,
  `docs/HANDOFF.md` (final MPI notes) current — Open MPI 4.1.6 and 5.0.9
  recorded; HANDOFF "Phase M final notes" added in M5.7.
- [x] README: every MPI command verified (locally or on the cluster, as
  stated); Status line updated — M5.7.
- [x] `make dist` passes its purity check — M5.7 (container).
