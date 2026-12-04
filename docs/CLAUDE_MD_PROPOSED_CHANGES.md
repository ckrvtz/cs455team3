# Proposed CLAUDE.md changes for Phase M (MPI)

**Temporary file.** It lists the CLAUDE.md edits proposed for the merged
MPI phase (former Phases C and D), described in `ROADMAP_MPI.md`. None of
them has been applied. After the team approves them (all, or a subset),
apply the approved ones to `CLAUDE.md`, record the approval in
`docs/DECISIONS.md` ("CLAUDE.md updated for Phase M"), and delete this
file.

Each item names the CLAUDE.md section, says what changes, and gives the
proposed text. Section numbers refer to CLAUDE.md as of commit `e20ad74`.

---

## 1. Header (top of the file)

**Change:** the current phase and the roadmap list.

Replace the "Current phase" sentence with:

> Current phase: **Phase M, data-parallel training with OpenMPI**
> (`ROADMAP_MPI.md`), merging the former Phases C (serial + MPI) and D
> (CUDA + MPI). Phase A (serial) is complete (P5.3, 2026-12-03). Phase B
> (CUDA, single GPU) is implemented; its open GPU runs are listed in
> `ROADMAP_CUDA.md` §8 and DECISIONS.

Add to the roadmap list:

> - **Phase M tasks** (`M0.1` ... `M5.7`): `ROADMAP_MPI.md`. Its §3 holds
>   the decisions (D-M1 ... D-M15), the team decisions of 2026-12-04
>   (T-M1, T-M2) and the team questions still open (T-M3, T-M4); §0
>   defines the verification levels V0–V4.

---

## 2. §1 Hard constraints

**Add rule 1.7 (MPI rules)** after the CUDA rules (renumber "Never
fabricate results" and "Never commit or generate large data" to 8 and 9):

> 7. **MPI rules** (Phase M, `ROADMAP_MPI.md` §3):
>    - **OpenMPI only** for inter-process communication. No NCCL, Horovod,
>      Gloo or other collective libraries without approval.
>    - **`<mpi.h>` is included only in `src/comm/comm_mpi.cpp`.** Tests and
>      apps use `comm.h`.
>    - **Synchronous data parallelism only:** one `comm_broadcast(params)`
>      after init or resume, one `comm_allreduce_avg(grads)` per step. No
>      overlap of communication with backward, no gradient bucketing or
>      compression, no model parallelism without approval.
>    - **Device buffers are staged through one host buffer** (B7.1, D-M12).
>      CUDA-aware MPI and pinned staging only after the steps in
>      `ROADMAP_MPI.md` M3.3/M3.4.
>    - **Cluster specifics** (hostnames, partitions, accounts, module names,
>      paths) live only in `scripts/slurm/`. Account or user names are never
>      committed (`scripts/slurm/cluster.env` is gitignored if it holds any).

Also amend rule 1.6's **Target** bullet:

> - **Target:** NVIDIA Quadro M2000M (sm_50, 4 GB), driver 580.178.04,
>   **nvcc 12.9** (D-B1). Do not move the M2000M build to a CUDA 13.x
>   toolkit: it cannot target sm_50. On the cluster, `CUDA_ARCH` and the
>   toolkit follow the M5.1 survey (D-M14); the CUDA rules above apply
>   unchanged, and TF32 must be confirmed off on Ampere or newer GPUs.

---

## 3. §2 Workflow rules

**Replace the "GPU verification (Phase B)" bullet's scope** (keep its
text) and **add an "MPI and cluster verification (Phase M)" bullet** after
it:

> - **MPI and cluster verification (Phase M).** Every task report states
>   the verification level it reached (`ROADMAP_MPI.md` §0):
>   V0 compile, V1 singleton suite, V2 multi-rank suite under `mpirun` in
>   the container, V3 CUDA+MPI on the M2000M machine, V4 the cluster.
>   - The cloud development container can run multi-rank jobs on its own
>     cores once OpenMPI is installed (M0.1). There, run `make COMM=mpi
>     test` and `make COMM=mpi test-mpi`; CUDA+MPI is compile-only.
>   - State plainly **"NOT RUN UNDER MPIRUN"**, **"NOT RUN ON A GPU"** or
>     **"NOT RUN ON THE CLUSTER"** whenever the task's DoD level was not
>     reached, with the exact commands (or the `scripts/slurm/` job) for the
>     user to run, and leave the task open until that output is back.
>   - Timings from the container or from oversubscribed runs are never
>     recorded as results.
>   - In the cluster session: change parameters (`cluster.env`, Makefile
>     variables) before code; re-verify every code change at V1/V2 in the
>     container before trusting it on the cluster.

**Amend "Measurement procedure"** with one bullet:

> - MPI numbers also name the geometry (nodes × ranks per node), the
>   interconnect if known, and the OpenMPI version.

**Amend "Final report format" → "CUDA tasks also report"**, adding:

> - **MPI tasks also report:**
>   - the verification level (V0–V4) and the labels above;
>   - world sizes, launcher (`mpirun`/`srun`) and OpenMPI version;
>   - the worst loss rel error and per-tensor grad rel-L2 vs serial (when
>     the task touches the training path);
>   - for any timing, the machine, geometry, and whether attention ran
>     full-tile or causal-tile.

---

## 4. §3 Build and test commands

**Replace the line** `make COMM=mpi             # Phase C; both BACKEND=cuda COMM=mpi: Phase D (stubs until then)`
with `make COMM=mpi  # Phase M (see below)`, and **add a Phase M block**
after the Phase B block (each command listed only once it exists; mark the
others "(from Mx.y)" as the Phase B block did):

```
make COMM=mpi                           # serial + MPI -> bin/mpi-float/train_mpi, bin/mpi-float/<app>      (M0.3)
make COMM=mpi test                      # the whole suite, one process per test (MPI world of size 1)       (M0.3)
make COMM=mpi test-mpi                  # tests/mpi/* under $(MPIRUN) -np N for N in MPI_TEST_NP            (M0.4)
make COMM=mpi REAL=double test          # gradcheck etc. through the MPI build                              (M1.2)
make BACKEND=cuda COMM=mpi              # CUDA + MPI -> bin/mpi-cuda-float/train_mpi_cuda                   (M3.1)
make BACKEND=cuda COMM=mpi test test-mpi
make equiv EQUIV_B=mpi EQUIV_NP=4       # serial vs 4 ranks at the same global batch (ROADMAP §10)          (M2.3)
make equiv EQUIV_B=mpi_cuda EQUIV_NP=2                                                                     (M3.2)
scripts/mpi_local.sh -np 4 bin/mpi-float/train_mpi --config configs/smoke.cfg ...  # local launcher        (M0.4)
scripts/slurm/*.sbatch                  # cluster jobs; see scripts/slurm/README.md                         (M4.1)
```

**Add to the bullets under it:**

> - MPI apps never share `bin/` with the serial or CUDA apps:
>   `bin/mpi-<real>/`, `bin/mpi-cuda-<real>/` (release),
>   `bin/mpi[-cuda]-<mode>-<real>/` otherwise.
> - Multi-rank tests are run only through `make test-mpi`, `make equiv` or
>   `scripts/mpi_local.sh`/`scripts/slurm/`, which add a `timeout`; never
>   start `mpirun` without one in a task.
> - In the container (root), the launcher sets `OMPI_ALLOW_RUN_AS_ROOT=1`
>   and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` and `--oversubscribe`; these
>   never appear in code or in cluster scripts.

**Add to "Variables":** `MPICXX` (default `mpicxx`), `MPIRUN` (default
`mpirun`), `MPIRUN_FLAGS`, `MPI_TEST_NP` (default `2 4`),
`MPI_TEST_TIMEOUT` (default 300 s), `EQUIV_NP`, and `ATTENTION` (CUDA builds: `cublas`, the default, or `causal` for the B6.3 causal-tile products; D-M17, from M3.6). With `causal`, CUDA timings state the mode and bench rows use `version` `cuda_causal`/`mpi_cuda_causal`.

---

## 5. §4 Architecture invariants

**Rule 4 (collectives):** replace
"The serial implementation is no-ops (rank 0, size 1). Never `#include
<mpi.h>` outside `src/comm/comm_mpi.cpp`." with:

> The serial implementation is no-ops (rank 0, size 1). The MPI
> implementation caches rank, size and local rank at `comm_init`, returns
> without calling MPI when the world size is 1, and stages device buffers
> through one host buffer (B7.1). Never `#include <mpi.h>` outside
> `src/comm/comm_mpi.cpp`.

**Add rule 16 (rank discipline):**

> 16. **Rank discipline (Phase M).**
>     - Every collective is called by every rank, in the same order, with
>       the same count. Never inside a rank-dependent branch; never after an
>       early return on one rank.
>     - Rank 0 alone writes run files (log, manifest, checkpoints, samples,
>       bench rows) and progress output. Every rank reads the same
>       checkpoint on resume.
>     - Data is never sent between ranks: each rank reads its own rows of
>       the global batch from the shared token file (ROADMAP §4.5,
>       D-M3).
>     - Decisions that end the loop (time budget, D-M7) are agreed through a
>       collective, never taken from each rank's own clock.
>     - With the same seed, build, world size and job geometry, runs are
>       bit-identical, and all ranks hold bit-identical params after every
>       step (checked by `sync_check_every`, D-M11).

**Rule 13 (device setup):** replace "(0 until Phase D)" with:

> every app calls `comm_init` and then `dev_init(comm_local_rank())`
> (the node-local rank; `comm_local_rank()` is the Phase M contract
> addition approved on 2026-12-04, T-M1). One rank per GPU on the cluster
> (D-M13).

**Rule 15 (one test suite):** append:

> In MPI builds the suite runs as singletons (`make COMM=mpi test`), and
> the multi-rank programs in `tests/mpi/` run under `make test-mpi`.
> Multi-rank tests never use `run_in_child` and aggregate failures across
> ranks so every rank exits with the same status.

---

## 6. §5 Code style

**Add an "MPI code" bullet** after "CUDA code":

> - **MPI code** (`comm_mpi.cpp` only):
>   - every MPI call goes through `MPI_CHECK(...)`, which CHECK-fails with
>     `MPI_Error_string`, the call and the rank (`MPI_ERRORS_RETURN` is set
>     on `MPI_COMM_WORLD` at init);
>   - MPI counts are `int`: CHECK `n <= INT_MAX` before every call;
>   - the MPI datatype follows `real_t` (`MPI_FLOAT`/`MPI_DOUBLE`);
>   - the file's header comment states each collective's semantics,
>     the reduction (in-place SUM, then division by the world size on the
>     host), and the staging rules.

---

## 7. §6 Numerical and testing requirements

**Add an "MPI equivalence" bullet** after "CUDA equivalence":

> - **MPI equivalence:**
>   - Sharding equivalence: serial global batch gB ≡ `world` ranks × gB /
>     world, under the ROADMAP §10 tolerances (step-0 loss rel < 1e-4,
>     per-tensor grad rel-L2 < 1e-3, val after 100 steps within 1%).
>   - A singleton MPI run is bit-identical to the serial build (the size-1
>     collectives are no-ops).
>   - Every new comm function or training-loop change comes with singleton
>     and multi-rank tests in the same change, with a mutation check that
>     plants the bug on one rank only where possible.
>   - Resume across world sizes is tested at the same global batch.

---

## 8. §7 Performance and honesty rules

**Add an "MPI benchmarks" bullet** after "CUDA benchmarks":

> - **MPI benchmarks:**
>   - Bench CSVs record `version=mpi` or `mpi_cuda`, `ranks`, and a
>     `machine_id` naming the cluster, geometry (nodes × ranks per node),
>     CPU and, for CUDA, GPU and driver.
>   - Strong scaling keeps the global batch fixed (B per rank = gB /
>     world); weak scaling keeps B per rank fixed. Say which.
>   - Speedups for the four-version ablation are computed only from rows
>     measured on the same cluster (serial on one of its cores, CUDA on one
>     of its GPUs).
>   - Never record timings from the container or from oversubscribed runs.
>   - Communication analysis goes in `docs/PROFILE_MPI.md`.

---

## 9. §9 Config and file conventions

**Amend the last bullet:**

> Do not hard-code absolute paths, usernames, hostnames, or
> cluster-specific settings in code. Cluster/Slurm specifics live only in
> `scripts/slurm/` (parameterised by `scripts/slurm/cluster.env`, created
> from `cluster.env.example` at M5.1; gitignored if it contains account or
> user names).

**Add:**

> - `batch_size` is always the per-rank micro-batch; the global batch is
>   `batch_size × world_size`. Every run's `manifest.txt` records
>   `world_size`.

---

## 10. §10 Things you must not do

**Add:**

> - Do not call `MPI_*` outside `comm_mpi.cpp`, put a collective inside a
>   rank-dependent branch, or let a rank other than 0 write run files.
> - Do not start `mpirun`/`srun` without a timeout, or run death tests
>   (`run_in_child`) under `mpirun`.
> - Do not claim MPI code works across ranks, or quote scaling numbers,
>   without real multi-rank output (and cluster output for cluster claims).
> - Do not commit cluster account names, user names or private hostnames.

---

## 11. §11 Definition of Done checklist

**Add after the CUDA line:**

> - [ ] MPI tasks: `make COMM=mpi test` and `make COMM=mpi test-mpi` pass
>   (and the `BACKEND=cuda` variants where the task touches CUDA), at the
>   verification level the task's DoD requires, with the output, world
>   sizes and OpenMPI version shown; otherwise reported as "NOT RUN UNDER
>   MPIRUN" / "NOT RUN ON A GPU" / "NOT RUN ON THE CLUSTER" and left open

---

## 12. §12 Glossary

**Add:**

> `world` = number of ranks (`comm_size()`), `rank` = `comm_rank()`,
> `local rank` = rank within a node (`comm_local_rank()`), geometry =
> nodes × ranks per node. "Strong scaling" = fixed global batch; "weak
> scaling" = fixed per-rank batch. V0–V4 = verification levels
> (`ROADMAP_MPI.md` §0).

---

## 13. §13 Phases

**Replace the Phase C and Phase D bullets** with:

> - **Phase B (CUDA, single GPU):** implemented; the remaining GPU runs
>   (B6.x, B7.1) are tracked in `ROADMAP_CUDA.md` and DECISIONS.
> - **Phase M (MPI: serial + MPI and CUDA + MPI), current:**
>   `ROADMAP_MPI.md`. One phase replacing the former Phases C and D.
>   - `comm_mpi.cpp`: `MPI_Bcast` of the flat params after init, one
>     in-place `MPI_Allreduce` of the flat grads per step, divided by the
>     world size; host staging of device buffers in the CUDA build.
>   - One rank per CPU core (serial + MPI) or per GPU (CUDA + MPI),
>     `dev_init(comm_local_rank())`.
>   - The rank-sharded loader (no data is sent between ranks).
>   - The singleton suite plus a multi-rank suite (`make test-mpi`), MPI
>     equivalence via `make equiv`.
>   - `scripts/slurm/` job scripts written before the cluster is
>     available; the cluster session (M5) surveys, verifies, benchmarks and
>     runs the large-dataset experiments.

And replace the closing sentence ("Keep Phase B code free of anything that
would block Phases C and D ...") with:

> Phase M code is written to be verified first in the container (V1/V2)
> and then on the cluster (V4); keep everything cluster-specific in
> parameters so the cluster session changes configuration, not code.

---

## 14. Housekeeping (not CLAUDE.md text)

- Once OpenMPI is installed in the development container (M0.1, approved
  2026-12-04, T-M2), the environment's setup script installs it for future
  sessions (`apt-get install -y openmpi-bin libopenmpi-dev`), so V2 is
  available at the start of every session.
- When these changes are applied, `ROADMAP_MPI.md` §11 can be shortened to
  "These are now part of CLAUDE.md (applied <date>)", as
  `ROADMAP_CUDA.md` §11 did for Phase B.
