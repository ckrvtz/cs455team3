# TinyStories small transformer (CS455 Team 3)

A small GPT-style language model trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), written
from scratch in C++17. It is planned in four builds: serial, CUDA, serial+MPI
and CUDA+MPI. The plan is in [`docs/ROADMAP.md`](docs/ROADMAP.md) and the working rules
are in [`docs/CLAUDE.md`](docs/CLAUDE.md).

**Status (Phase A, serial):** Phase A is complete. The Serial Complete gate
(P5.3) was signed off on 2026-12-03 (`docs/DECISIONS.md`).
- **Done:**
  - the data pipeline: download, our own BPE tokenizer, dataset preparation,
    loader;
  - forward and backward passes, verified by a gradient check and PyTorch
    golden files;
  - AdamW;
  - training with validation and checkpoint/resume;
  - generation, prompt evaluation, benchmarks and profiling;
  - the CUDA hand-off notes (P7.4) and build stubs (P7.5);
  - the first full `small` run (P5.2): val loss 2.6455 (ppl 14.1) after
    2,400 steps, plateau accepted (`docs/RUNS.md`).
  - the two-rater scoring pilot (P6.3): 30 of 30 score pairs within ±1.

**Status (Phase B, CUDA on one GPU):** Phase B is complete. The CUDA
Complete gate was signed off on 2026-12-04 (`docs/DECISIONS.md`), verified
on the Quadro M2000M (driver 580.178.04, nvcc 12.9).
- **Done:**
  - every op in CUDA (cuBLAS for the matrix products only), the device
    backend, batched-GEMM attention;
  - the whole suite on the GPU in float and double, the sanitizers, and the
    serial-vs-CUDA protocol with cross-build resume (`make equiv`); last full
    run `scripts/b5_check.sh` PASS at `30aed7a` (gate sign-off);
  - profiling and kernel optimization (B6.1, B6.2; `docs/PROFILE_CUDA.md`),
    and the optional causal-tile attention benchmark (B6.3);
  - benchmarks against serial on the same laptop, both on the `performance`
    CPU governor: CUDA is **20.7×** (W-A), **24.0×** (W-B) and **10.3×**
    (W-C) the serial build (B6.4, `docs/RUNS.md`);
  - B6.5: in 30 minutes CUDA trains on 21.95× the tokens of serial; one-epoch
    full-dataset CUDA runs reach val loss 2.0375 (`small`, 2 h 54 min) and
    1.6451 (`base`, 7 h 16 min);
  - device-pointer readiness of `comm.h` for Phase M (B7.1).
- **Still open (not blocking):** the two-rater scoring of the B6.5 samples
  (`cuda-small-step56620`, `cuda-base-step56620` in `eval/scores.csv`).

**Status (Phase M, MPI):** M0–M5.5 are done (M3.3 does not apply: the
cluster's OpenMPI has no CUDA support; M3.4 was not proposed), and M5.6 is
in progress. The
MPI Complete gate (`ROADMAP_MPI.md` §12) is not signed off yet: its
checklist is filled in with evidence and two items are open.
- **Done:**
  - the serial + MPI and CUDA + MPI builds: one parameter broadcast and one
    gradient allreduce per step, the rank-sharded loader, the singleton and
    multi-rank suites, and `make equiv` against serial;
  - on the team's two-laptop cluster (two i7-6820HQ with a Quadro M2000M
    each, 100 Mb/s link, hostfile mode): the survey, the suites, the
    equivalence, determinism and sync checks, the scaling and ablation
    benchmarks (`docs/PROFILE_MPI.md`) and the 30-minute runs of every
    version (`docs/RUNS.md`).
- **Open:** the M5.6 large-dataset runs (`large` and `huge`, one GPU each)
  and the scoring of their samples.

## Quick start (clean clone to a trained smoke model)

Measured on the reference machine below: 138 s of machine time from
`git clone` to the evaluated model, of which download 31 s, tokenization
35 s and `make test` 47 s (network speed varies).

```bash
git clone https://github.com/ckrvtz/cs455team3.git
cd cs455team3
make
make test
scripts/download_data.sh
bin/prepare_data
bin/train_serial --config configs/smoke.cfg
bin/generate --ckpt runs/smoke/ckpt_latest.bin --prompt "Once upon a time" --temperature 0.8 --top_k 50 --seed 7
bin/eval --ckpt runs/smoke/ckpt_latest.bin
```

- **`make test`** runs all 35 test programs in about a minute (51–73 s on
  an already-built tree, of which `test_equiv_ops` is 34–41 s), including the
  gradient check, the PyTorch golden comparisons, the overfit and smoke
  training tests, and `test_equiv_ops` (every op against the serial
  reference kernels; trivially exact in the CPU build, CUDA vs serial in
  the CUDA build).
- **Training** writes `runs/smoke/` (`manifest.txt`, `log.csv`, checkpoints).
  At step 200 the validation loss is about 5.7.
- **The smoke model is tiny** (333k parameters), so its samples are word
  salad. Readable stories need recipe 2.

## Reproducing the results

### 1. Smoke run (seconds)

The quick start above. On the reference machine,
`bin/train_serial --config configs/smoke.cfg` finishes in about 5 s with a
warm page cache. It ends at train loss 6.1013 and val loss 5.6889
(`docs/DECISIONS.md`).

### 2. `small` run (P5.2: about 2.7 h serial)

```bash
mkdir -p data/p52
bin/prepare_data --max_tokens 20000000 --out_dir data/p52
bin/train_serial --config configs/small.cfg --train_data data/p52/train.bin --val_data data/p52/val.bin --run_name small_p52
bin/train_serial --config configs/small.cfg --train_data data/p52/train.bin --val_data data/p52/val.bin --run_name small_p52 --resume runs/small_p52/ckpt_latest.bin
python3 dev_only/plot_log.py runs/small_p52/curves.svg runs/small_p52/log.csv
bin/eval --ckpt runs/small_p52/ckpt_latest.bin --vocab_map data/p52/vocab_map.txt
```

- **What it is:** 20M training tokens and 2,400 steps (one epoch), with
  validation every 100 steps and checkpoints every 250.
- **Run it unattended** (`nohup`, `tmux`, or a batch job).
- **If it stops:** the second `train_serial` command (with `--resume`)
  continues from the last checkpoint, bit-identically.
- **Afterwards:** `plot_log.py` draws the loss curves and `eval` writes the
  prompt samples.
- **Details:** the expected cost and the plateau criterion are in
  [`docs/RUNS.md`](docs/RUNS.md).
- **How far it was verified:** in the clean-clone check (below), training
  ran to its first checkpoint (step 250, 1006 s) and was stopped, and
  resuming continued to step 260. The full 2,400-step run was done on a
  teammate's machine (P5.2); its log, curves and samples are in
  `docs/runs/small_p52/`.

### 3. Benchmarks (about 12 min)

```bash
make clean && make
scripts/bench.sh W-C
scripts/bench.sh W-A
```

- **Output:** each command appends 3 rows to `bench/serial_<workload>.csv`.
- **Reference results:** the committed CSVs, measured on the reference
  machine:

  | Workload | Median step time | Tokens/s |
  |---|---|---|
  | W-C (smoke) | ≈ 20.1 ms | 6.3k–6.4k |
  | W-A (small, B=32) | ≈ 3.61 s | 2.25k–2.30k |
- **Conditions:** run on an idle machine.

### Verification

Every command in this README was run, in order, from a fresh clone on the
reference machine on 2026-11-18. That is 32 commands in 2,088 s of machine
time: the long `small` training was stopped at its first checkpoint, as
described above. One command failed (`scripts/profile.sh`, a SIGPIPE under
`pipefail`); it was fixed and passed twice on rerun. The log is in
`docs/DECISIONS.md`.

### Reference machine

All recorded timings come from this machine unless a record says otherwise.

| | |
|---|---|
| CPU | Intel Xeon Processor @ 2.30GHz with AVX-512 (cloud container), 4 vCPU; the serial build uses 1 |
| RAM | 16 GB |
| OS | Ubuntu 24.04.5 LTS |
| Compiler | g++ 13.3.0, flags `-std=c++17 -O3 -march=native` |
| Make | GNU Make 4.3 |

Earlier records (up to 2026-11-18 05:30 UTC) came from the same container on
an "Intel Xeon @ 2.10GHz" host (`docs/DECISIONS.md`). `-march=native` makes
objects CPU-specific. The Makefile rebuilds everything when the CPU or
compiler changes, and results are bit-reproducible per build, not across
CPUs.

### GPU machine (Phase B)

The CUDA build targets this machine (ROADMAP_CUDA.md D-B1), verified in B0.1
on 2026-11-23 (`docs/DECISIONS.md`).

| | |
|---|---|
| GPU | NVIDIA Quadro M2000M, compute capability 5.0, 5 SMs, 4 GB (4,035 MiB usable), 48 KiB shared memory per block; also drives the display, no kernel exec timeout reported |
| Driver | 580.178.04 |
| CUDA | Toolkit 12.9 Update 1 (`nvcc` V12.9.86), cuBLAS 12.9.2.10, build `-arch=sm_50` |
| CPU | Intel Core i7-6820HQ @ 2.70GHz, 4 cores / 8 threads |
| RAM | 16 GB |
| OS | Fedora Linux 44 (glibc 2.43), system g++ 16.2.1 |
| nvcc host compiler | GCC 14.3.0 in `/opt/gcc-14` (nvcc 12.9 accepts gcc ≤ 14) |

Check a GPU machine (writes `build/gpu_check/report.txt`; exit 0 on PASS):

```bash
NVCC_CCBIN=/opt/gcc-14/bin/g++-14 scripts/gpu_check.sh   # omit NVCC_CCBIN if the system g++ is <= 14
```

On glibc 2.41 or newer, CUDA 12.9's `crt/math_functions.h` needs a small
patch (`noexcept (true)` on six declarations) before nvcc compiles anything;
the command is in `docs/DECISIONS.md` (2026-11-23).

## Requirements

- Linux or macOS, `g++` with C++17, GNU `make`
- `curl` and `sha256sum` (or `shasum`) for the data download
- About 3 GB of disk for the full dataset
- Optional, for the CUDA build: the CUDA toolkit 12.x (`nvcc`, cuBLAS)
- Optional, for the MPI builds: OpenMPI (`mpicxx`, `mpirun`)
- Optional, only to regenerate golden test files: Python 3 with
  `dev_only/requirements.txt`. Nothing in the build or tests uses Python.

## Build and test

```bash
make                     # release build: -O3 -march=native, apps in bin/
make test                # build and run every test, incl. overfit + smoke training (under a minute)
make debug               # -O0 -g with AddressSanitizer + UBSan, then run all tests
make test REAL=double    # double-precision build (used for gradient checks)
make dist                # submission tarball dist/tslm.tar.gz (fails if any .py remains)
make clean               # remove build/, bin/, dist/
```

- **Where apps go:** release apps are in `bin/`. Other serial builds put
  theirs in `bin/<mode>-<real>/`, for example `bin/debug-float/` or
  `bin/release-double/`; CUDA, MPI and CUDA + MPI builds use
  `bin/cuda-…`, `bin/mpi-…` and `bin/mpi-cuda-…` (no two builds share a
  directory; make checks this).
- **Build directories:** each configuration builds in its own
  `build/<mode>-<backend>-<comm>-<real>/` (plus `-causal` for
  `ATTENTION=causal`), so switching builds never mixes object files.
- **CUDA build (Phase B, complete):** needs the CUDA toolkit 12.x
  (`nvcc`; 13.x cannot target the sm_50 reference GPU).

  ```bash
  make BACKEND=cuda                 # apps in bin/cuda-float/ (trainer: train_cuda)
  make BACKEND=cuda REAL=double     # bin/cuda-double/
  make BACKEND=cuda MODE=debug      # nvcc -G, device sync after every kernel launch; bin/cuda-debug-float/
  make BACKEND=cuda test            # all 38 test programs on the GPU (about 4 min on the M2000M)
  make BACKEND=cuda REAL=double test   # includes the gradient check (about 5 min)
  make BACKEND=cuda sanitize        # memcheck over every test, synccheck and racecheck on
                                    # test_equiv_ops, racecheck on test_matmul_tiled_cuda and
                                    # test_attention_causal_cuda (about 9 min)
  ```

  The CUDA apps take the same options as the serial ones (run on the
  M2000M in B5.5):

  ```bash
  bin/cuda-float/train_cuda --config configs/smoke.cfg     # 200 smoke steps in about 1.5 s
  bin/cuda-float/generate --ckpt runs/smoke/ckpt_latest.bin --prompt "Once upon a time" --greedy 1 --max_new 40
  bin/cuda-float/eval --ckpt runs/smoke/ckpt_latest.bin
  bin/cuda-float/bench --config configs/small.cfg --max_steps 13 --out runs/bench_cuda_small.csv
  bin/cuda-double/gradcheck                                # needs make BACKEND=cuda REAL=double
  ```

  A checkpoint written by one build resumes in the other (`--resume`).
  CUDA timings use full-tile attention (cuBLAS; B4.1) unless stated
  otherwise.

  - **Causal-tile attention build** (M3.6, `ROADMAP_MPI.md` D-M17; run on
    the M2000M, with one known test failure, below): `ATTENTION=causal` makes
    `attention_forward/backward` use the B6.3 causal-tile products, which
    skip the work above the causal diagonal, instead of cuBLAS. It is a
    compile-time option of the CUDA builds with its own directories:

    ```bash
    make BACKEND=cuda ATTENTION=causal              # bin/cuda-causal-float/ (trainer: train_cuda)
    make BACKEND=cuda ATTENTION=causal REAL=double  # bin/cuda-causal-double/
    make BACKEND=cuda COMM=mpi ATTENTION=causal     # bin/mpi-cuda-causal-float/ (trainer: train_mpi_cuda)
    ```

    - The build default stays `ATTENTION=cublas`. The cluster's GPU runs
      use `causal` (team decision T-M5, 2026-12-05). `ATTENTION=causal` with `BACKEND=cpu` stops make with
      one message: serial attention is already triangular.
    - The `test`, `sanitize`, `test-mpi` and `equiv` targets accept the
      same variable. The equiv output of the causal build goes to
      `runs/equiv-causal/`.
    - **Golden tolerance (float causal builds only).** `test_golden` holds
      its ×10 stress case `tiny_untied_x10` to 2e-4 there (gradient rel-L2
      1.08e-4; 1e-4 everywhere else). Float rounding in the causal GEMM
      causes it, not a bug: the double build matches to 7.3e-14
      (`docs/DECISIONS.md`, M3.6 and T-M5).
    - On the M2000M it is 1.09× faster than cuBLAS on W-A and 1.11× on W-B
      (`docs/PROFILE_CUDA.md`, M3.6).
    - Manifests and eval/samples headers record the mode in their build
      line (`... mode=release attention=causal`).
    - Bench rows have version `cuda_causal` / `mpi_cuda_causal`. `bench`
      refuses a `--version` that names the other mode, and
      `ATTENTION=causal scripts/speedup.sh` expects `cuda_causal` rows.

  - Variables: `NVCC=/path/to/nvcc`, `CUDA_ARCH=` (default `sm_50`),
    `NVCC_CCBIN=` (nvcc's host compiler; needed when the system g++ is
    newer than 14, e.g. on the GPU machine:
    `make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14`).
  - **Kernels:** the element-wise ops (GELU, residual,
    `scale_inplace`; B1.1), the reductions (`sum_reduce`, `sumsq_reduce`;
    B1.2), the embedding (B1.3), `adamw_step` (B1.4), the matmul (cuBLAS
    wrappers and matmul ops, B2.1-B2.2), LayerNorm (B3.1), softmax +
    cross-entropy (B3.2) and attention (B4.1-B4.2, full-tile cuBLAS) all
    have CUDA kernels, verified on the M2000M.
  - The whole CUDA test suite passes on the M2000M (release, `REAL=double`,
    `MODE=debug` and memcheck), including the golden files, the gradient
    check and the overfit, smoke, determinism and resume tests, and so does
    the serial-vs-CUDA protocol (`make equiv`, B5.4).
    `test_equiv_ops` prints the worst error of each op against the serial
    kernels. CUDA builds add three programs,
    `test_blas_cuda` (the row-major cuBLAS wrappers, B2.1),
    `test_matmul_tiled_cuda` (the optional tiled GEMM, B2.3) and
    `test_attention_causal_cuda` (the optional causal-tile attention, B6.3;
    not yet run on the GPU), for 38 in all.
- **MPI build (Phase M; `ROADMAP_MPI.md`):** needs OpenMPI
  (`mpicxx`; 4.1.6 in the development container, 5.0.9 on the M2000M
  machine). Host files are compiled
  and linked by `$(MPICXX)`.

  ```bash
  make COMM=mpi                     # apps in bin/mpi-float/ (trainer: train_mpi)
  make COMM=mpi test                # the whole suite as singletons (an MPI world of size 1, no mpirun)
  make COMM=mpi test-mpi            # multi-rank programs (tests/mpi/) at np 2 and 4, each under a timeout
  make COMM=mpi REAL=double test test-mpi   # both suites in the REAL=double build
  make COMM=mpi debug               # ASan/UBSan suite; OpenMPI's own leaks suppressed (tests/mpi/lsan.supp)
  make BACKEND=cuda COMM=mpi        # CUDA + MPI, bin/mpi-cuda-float/ (trainer: train_mpi_cuda)
  make BACKEND=cuda COMM=mpi test   # the whole suite as singletons on the GPU (39 programs, about 5 min on the M2000M)
  make BACKEND=cuda COMM=mpi MPI_TEST_NP=2 test-mpi   # two ranks sharing the one GPU (about 30 s)
  ```

  - Training on several ranks (CPU MPI build; `batch_size` is per rank, so
    the global batch is `batch_size` × ranks):
    `scripts/mpi_local.sh -np 2 bin/mpi-float/train_mpi --config configs/smoke.cfg --run_name smoke_np2 --sync_check_every 10`.
    Only rank 0 prints and writes the run files; `manifest.txt` records
    `# world_size`.
  - **CUDA + MPI** (M3.1): the broadcast and the gradient average copy the
    device buffer through one host buffer (D-M12). Its size is fixed by the
    first multi-rank collective (in the apps, the broadcast of the params),
    and a larger later request aborts. The CUDA-only multi-rank programs
    (`tests/mpi/*_cuda.cpp`) are built only in CUDA builds. Verified on the
    Quadro M2000M with two ranks sharing the GPU (M3.1, V3); not yet run on
    the cluster.
  - **Rank-agreement check:** `--sync_check_every <k>` (default 0, off)
    hashes every rank's params after the initial broadcast and after every
    k-th step, and aborts every rank, naming the step and rank, if any rank
    differs from rank 0 (D-M11). It costs one params copy per check.
  - `make test-mpi` also runs the expected-failure programs
    (`tests/mpi/xfail_mpi_*.cpp`), which must abort with the message their
    `// expect-failure:` line states.
  - `scripts/mpi_local.sh` launches a program on this machine, for example
    `scripts/mpi_local.sh -np 4 build/release-cpu-mpi-float/tests/mpi/test_mpi_comm`.
    It wraps `mpirun` in `timeout` (`MPI_TIMEOUT`, default 300 s), adds
    `--tag-output` and (outside Slurm) `--oversubscribe`, and sets OpenMPI's
    run-as-root variables only when run as root (the container).
    `MPI_LOCAL_CLUSTER=1` (set by `scripts/slurm/common.sh` in hostfile
    mode) drops `--oversubscribe` and forwards the `TSLM_*` variables to
    the ranks with `-x`.
    `make test-mpi` uses it for every program.
  - Variables: `MPICXX=` (default `mpicxx`), `MPIRUN=` (default `mpirun`),
    `MPIRUN_FLAGS=`, `MPI_TEST_NP=` (default `2 4`), `MPI_TEST_TIMEOUT=`
    (default 300 s per program).
  - `MODE=profile` is serial only.
  - **Cluster survey** (run first in the cluster session, M5.1):
    `bash scripts/slurm/survey.sh` prints the scheduler, partitions, CPU,
    GPU, CUDA, compiler, OpenMPI, launcher, interconnect, filesystem and
    network facts as a report for `docs/DECISIONS.md`, with the user name,
    home directory and host names replaced by placeholders; `--private`
    adds the account and node names for `scripts/slurm/cluster.env` (copied
    from `cluster.env.example`, gitignored). Missing tools are reported,
    not fatal. Without Slurm, `--hostfile scripts/slurm/hostfile` also
    probes the other nodes over ssh and launch-tests `mpirun` across them.
    Run on the team's cluster in M5.1.
  - **Cluster jobs** (M4.1): `scripts/slurm/{build,test,equiv,bench,train}.sbatch`
    plus `common.sh`. `scripts/slurm/README.md` covers how to fill
    `cluster.env`, get the data onto the cluster (M4.3), submit each job,
    where output lands and what to copy back. They have been dry-run outside
    Slurm, in the container and on the M2000M machine (with the CUDA jobs),
    with a gitignored
    `scripts/slurm/cluster.env.local` (`LAUNCHER="mpirun"`), for example
    `CLUSTER_ENV=scripts/slurm/cluster.env.local MPI_TEST_NP=2 bash scripts/slurm/test.sbatch`.
    A cluster without Slurm sets `HOSTFILE` in `cluster.env` and runs the
    jobs with `bash`, with `NODES` and `NP` choosing the geometry
    (hostfile mode, `scripts/slurm/README.md` section 6). The team's cluster
    is two laptops on a LAN, so it runs this way (`scripts/slurm/CLUSTER_INFO.md`).
    Every job ran there in M5.2–M5.6; the commands used are listed in
    `scripts/slurm/README.md` section 6.
  - A missing `nvcc` or `mpicxx` stops make with one message naming it.

### Gradient check

```bash
make REAL=double
bin/release-double/gradcheck                       # tied tiny model; prints a per-tensor table, exit 0 on PASS
bin/release-double/gradcheck --tie_embeddings 0    # untied head
```

This compares `model_backward` against finite differences on the ROADMAP
§10 tiny model, about 0.2 s. Options: `--seed N`, `--scale S` (init weight
multiplier, default 3), `--samples K` (default 20 per tensor), `--h H`
(stencil step, default 3e-4), plus model/batch config keys. It runs only in
the double-precision build; `bin/gradcheck` from a float build refuses with
a message. `make test REAL=double` also runs it.

### Cross-version check (ROADMAP §10)

```bash
make equiv EQUIV_B=cpu       # serial vs serial: checks the tooling, every error must be exactly 0
bin/dump_step --out runs/equiv/smoke_a.tsgd --config configs/smoke.cfg      # step-0 loss + every gradient
bin/compare_tensors runs/equiv/smoke_a.tsgd runs/equiv/smoke_b.tsgd          # exit 0 iff within the §10 bounds
```

- **What `make equiv` runs** (`scripts/equiv.sh`), for `smoke` and `small`
  (`EQUIV_PRESETS`), with each preset's config, seed and data:
  - `dump_step` in both builds, compared by `compare_tensors`: loss rel
    < 1e-4, every gradient rel-L2 < 1e-3, same config and batch;
  - 100 training steps in both builds (`EQUIV_STEPS`), with final val
    losses within 1%; both runs also checkpoint at step 90;
  - cross-build resume (B5.4; `EQUIV_CKPT=0` skips it): each build resumes
    the other's step-90 checkpoint for the last 10 steps. Every resumed
    loss must be finite and the final val loss within 1% of both
    uninterrupted runs.
- **Output:** a table on stdout, and `runs/equiv/report.txt` with the
  machine, commit and commands. It needs `data/train.bin` and
  `data/val.bin`. Before the resume stage it took 15–17 minutes (cloud
  Xeon; the i7-6820HQ GPU machine), mostly the two 100-step `small` runs;
  with it, `make equiv EQUIV_B=cpu` took 18 minutes on the cloud Xeon,
  measured while other builds ran in parallel.
- **Serial vs MPI** (M2.3): `make equiv EQUIV_B=mpi EQUIV_NP=4` runs the
  same protocol with side a serial at global batch `EQUIV_GB` (default 32)
  and side b `EQUIV_NP` ranks (default 4) of `bin/mpi-float/` at
  `EQUIV_GB / EQUIV_NP` each, launched by `scripts/mpi_local.sh` (`MPIRUN`,
  `MPIRUN_FLAGS`; `MPI_TIMEOUT` defaults to 3600 s per launch here). `smoke`
  uses the committed fixture (`tests/fixtures/smoke_{train,val}.bin`), so
  `make equiv EQUIV_B=mpi EQUIV_NP=4 EQUIV_PRESETS=smoke` needs no `data/`
  (under a minute in the container). Output goes to `runs/equiv-mpi/`.
  The multi-rank `dump_step` alone:
  `scripts/mpi_local.sh -np 4 bin/mpi-float/dump_step --out runs/equiv-mpi/smoke_b.tsgd --config configs/smoke.cfg --batch_size 8`
  (rank 0 writes the averaged loss and gradients and the whole global
  batch). `EQUIV_B=mpi_cuda` (CUDA + MPI, `bin/mpi-cuda-float/`) works the
  same way; on the M2000M, two ranks share the one GPU (M3.2: PASS for
  `smoke` and `small`, about 10 min; output in `runs/equiv-mpi_cuda/`):

  ```bash
  make equiv EQUIV_B=mpi_cuda EQUIV_NP=2 NVCC_CCBIN=/opt/gcc-14/bin/g++-14
  ```
- **CUDA + MPI sanitizer** (M3.2): `make BACKEND=cuda COMM=mpi sanitize`
  runs memcheck over suite (a), plus the same synccheck and racecheck
  programs as the CUDA build (about 11 min on the M2000M).
- **Serial vs CUDA:** plain `make equiv` (`EQUIV_B=cuda`, plus
  `NVCC_CCBIN=...` on the GPU machine) is the Phase B protocol run (B5.4).
  On the M2000M machine it passes in about 10 minutes, mostly the serial
  `small` runs. The table is in `docs/DECISIONS.md`.

### Phase B sign-off runner (B5)

```bash
NVCC_CCBIN=/opt/gcc-14/bin/g++-14 scripts/b5_check.sh   # on the M2000M machine: all of B5 (about 26 min)
B5_BACKEND=cpu EQUIV_PRESETS=smoke scripts/b5_check.sh   # tooling check without a GPU (3.5 min, cloud Xeon)
```

`scripts/b5_check.sh` runs ROADMAP_CUDA's B5 stages and writes one report,
`runs/b5/report.txt` (machine, GPU, nvcc, compute-sanitizer, commit, then
each stage's command, exit status, wall time and output, and a summary):
- **B5.1** `make test`; **B5.2** `make REAL=double test` (with the gradient
  check); **B5.3** `make sanitize`; **B5.4** `make equiv`;
- **B5.5** the apps: train the `smoke` preset into `runs/b5/smoke/`, then
  `generate` (greedy and sampled), `eval`, `bench` (`small`, 13 steps,
  `runs/b5/bench_<backend>_small.csv`) and the double build's `gradcheck`.

Every selected stage runs even if an earlier one fails, and the exit
status is 0 only if all pass. Variables: `B5_BACKEND` (`cuda`, the
default, or `cpu`: the serial builds, B5.3 skipped, `EQUIV_B=cpu`),
`B5_STAGES` (default `1 2 3 4 5`), and `NVCC`, `NVCC_CCBIN`, `CUDA_ARCH`,
`COMPUTE_SANITIZER`, which are passed to make. In a CUDA build, `bench`'s
default `machine_id` also names the GPU and driver (`dev_name()`). On the
M2000M every stage passes (`docs/DECISIONS.md`).

## Data

```bash
scripts/download_data.sh     # ~1.96 GB into data/; pinned versions, SHA-256 verified
bin/prepare_data             # tokenize and build the vocab: about 1 minute for the full train set
bin/inspect_data --n 3       # print random decoded training sequences ([EOS] = story end)
```

- **`download_data.sh`** fetches the TinyStories train and validation text
  plus the GPT-Neo `vocab.json` and `merges.txt`. Rerunning it skips files
  already verified. Set `DATA_DIR=/path` to download somewhere else.
- **`prepare_data`** writes these files to `data/`:
  - `train.bin` and `val.bin`: token files;
  - `vocab_map.txt`: the 10,000-token vocabulary;
  - `meta.txt`: counts and coverage.

  Options:
  - `--max_stories N` / `--max_tokens N`: truncate the train set (whole stories);
  - `--vocab_size V`;
  - `--out_dir D`;
  - `--train_txt`, `--val_txt`, `--vocab_json`, `--merges_txt`: input paths.

  Reruns produce byte-identical output.
- **`inspect_data`** options: `--data`, `--vocab_map`, `--n`, `--T`, `--seed`.

`data/`, `runs/`, `bin/`, `build/` and `dist/` are git-ignored.

## Configuration

Model and training settings are `key=value` files in `configs/`: `smoke.cfg`
(tiny, for tests), `small.cfg` and `base.cfg`, plus the cluster presets
`large.cfg`, `huge.cfg` and `full.cfg`. Apps take `--config <file>`
plus `--key value` overrides. Unknown keys are errors.

| Preset | Layers | Width | Heads | Context | Parameters (tied head) | Peak lr | Device memory, B=32 (float) |
|---|---|---|---|---|---|---|---|
| `smoke` | 1 | 32 | 2 | 32 | 333,792 | 1e-2 | 20 MB (B=4) |
| `small` | 2 | 128 | 4 | 256 | 1,709,568 | 1e-3 | 1,268 MB |
| `base` | 4 | 256 | 8 | 256 | 5,785,088 | 6e-4 | 2,050 MB |
| `large` | 6 | 384 | 12 | 256 | 14,585,856 | 5e-4 | 3,321 MB |
| `huge` | 8 | 512 | 16 | 256 | 30,471,168 | 4e-4 | 5,116 MB |
| `full` | 10 | 640 | 20 | 256 | 55,800,320 | 3e-4 | 7,470 MB |

- **Cluster presets** (`large`, `huge`, `full`) are for the cluster.
  `large` and `huge` are training in M5.6, one cluster GPU each (`huge` at
  gB 24, which is what fits in 4 GB); `full` has not been trained.
  - Every preset keeps head size 32, an MLP of 4 × width, V = 10,000 and
    T = 256.
  - Their peak lr values and step counts are untuned starting points.
  - `batch_size` is per rank. Lower it (`--batch_size 16`) on a GPU that
    cannot hold the arena: `huge` and `full` do not fit the 4 GB M2000M at
    B = 32.
  - Memory figures are in `docs/HANDOFF.md` ("Memory per preset"). Each
    preset was checked with a 2-step serial run at B = 2:

    ```bash
    bin/train_serial --config configs/full.cfg --train_data data/p52/train.bin --val_data data/p52/val.bin --run_name try_full --max_steps 2 --warmup_steps 1 --batch_size 2 --eval_every 2 --val_batches 1 --ckpt_every 0
    ```

## Training

```bash
bin/train_serial --config configs/smoke.cfg               # 200 steps of the tiny smoke model
bin/train_serial --config configs/smoke.cfg --max_steps 50 --run_name try1
bin/train_serial --config configs/smoke.cfg --ckpt_every 100                                  # also checkpoint at step 100
bin/train_serial --config configs/smoke.cfg --ckpt_every 100 --resume runs/smoke/ckpt_100.bin # continue from step 100
bin/train_serial --config configs/small.cfg --run_name budget_check --max_minutes 0.25 --max_steps 100 --eval_every 100 --ckpt_every 0   # stop after 15 s of training (stopped at step 2 here)
```

- **Outputs** go to `runs/<run_name>/` (`--out_dir` changes `runs`):
  - `manifest.txt`: date, git hash, build, compiler flags, CPU, then the full
    resolved config. `--config runs/<run_name>/manifest.txt` reruns the same config.
  - `log.csv`: one row at step 1, every `log_every` steps, at each
    validation and at the end: training loss, validation loss and perplexity
    (on validation rows), lr, grad norm, tokens/s, and per-step milliseconds
    for data, forward, backward, comm and optimizer.
  - `ckpt_<step>.bin` and `ckpt_latest.bin`: weights plus optimizer and data
    position, every `ckpt_every` steps (0 = none) and always at the last step.

  Rerunning a run name overwrites its files, with a warning.
- **Resume:** `--resume <checkpoint>` continues from the step after it, with
  the same seed, model, `batch_size` and `seq_len` (checked). In the same
  run directory, `log.csv` rows after the checkpoint are replaced. A resumed
  run gives the same results, bit for bit, as one that was never stopped.
  - **Data check:** checkpoints record the content hash of the train and
    val token files: the `train_bin_fnv1a64`/`val_bin_fnv1a64` values of
    `prepare_data`'s `meta.txt`, also written to `manifest.txt`. Because the
    hash is of the content, a copy of the data at another path resumes
    normally.
  - A resume on different data stops with both hashes; add
    `--allow_data_change 1` if that is intended.
  - Checkpoints written before this check (2026-12-04) record no data and
    still resume, with a warning; the checkpoints they write record it.
  - Each start reads both token files once to hash them (rank 0 only).
- **Time budget:** `--max_minutes <m>` (default 0, meaning none) stops the
  run after the first step at which the training loop has run for `m`
  minutes.
  - That step becomes the last: it gets the final validation and
    checkpoint, which run after the budget and are not counted in it.
  - The lr schedule still spans `max_steps`, so set `max_steps` near the
    steps the budget allows.
  - With several MPI ranks, rank 0's clock decides and every rank stops
    at the same step (D-M7).
  - It is used for the fixed-budget serial-vs-CUDA comparison
    (`docs/RUNS.md`, B6.5).
- **Data:** training reads `data/train.bin` (`--train_data` to change it).
- **Validation:** every `eval_every` steps and at the end, on the same first
  `val_batches` batches of `data/val.bin` (`--val_data`), forward only. A
  fresh run also prints the validation loss before step 1 (about
  ln 10000 = 9.21).
- **Timing:** the first run after a reboot can be much slower. The 927 MB
  token file is read at random positions, and those reads are slow until the
  file is in the OS page cache; the extra time shows up in `data_ms`.

### Loss of a checkpoint on fixed batches

```bash
bin/eval_loss --ckpt runs/small_p52/ckpt_latest.bin --data data/p52/val.bin                   # reproduces the run's final val_loss
bin/eval_loss --ckpt runs/small_p52/ckpt_latest.bin --data data/p52/train.bin --batches 100   # final model on fixed training data
```

- **What it computes:** the validation pass of training, forward only, on
  the first `--batches` batches of any token file, in file order.
- **Defaults:** `--batches 20`, `--batch_size 32`, `--seq_len` = the model's
  context.
- **Output:** loss, perplexity and token count.

## Generation

```bash
bin/generate --ckpt runs/smoke/ckpt_latest.bin --prompt "Once upon a time" --greedy 1 --max_new 40
bin/generate --ckpt runs/smoke/ckpt_latest.bin --prompt "Once upon a time" --temperature 0.8 --top_k 50 --seed 7
```

- **Input:** a checkpoint from a training run; the model shape comes from
  it. `--vocab_map` (default `data/vocab_map.txt`) must come from the same
  `prepare_data` run as that training data, for example
  `data/p52/vocab_map.txt` for the P5.2 run. Only its size is checked.
- **Sampling:** `--greedy 1`, or `--temperature T` with optional
  `--top_k K`, and `--seed`. Output stops at end-of-story or after
  `--max_new` tokens. `<unk>` is never generated unless `--allow_unk 1`.
- **Output:** the prompt followed by the continuation. Same options and seed
  give the same text. The tiny smoke model produces word salad; readable
  stories need the `small` run.

## Prompt evaluation

```bash
bin/eval --ckpt runs/smoke/ckpt_latest.bin        # writes runs/smoke/samples_200.txt
```

- **Prompts:** the 10 fixed prompts in `eval/prompts.txt` (story openers,
  factual, reasoning, consistency).
- **Output:** for each prompt, one greedy completion and one at temperature
  0.8 with seed 1337 (at most 120 tokens). They go to
  `samples_<step>.txt` next to the checkpoint (`--out` to change it).
- **Comparability:** the settings are fixed and the file layout is fixed
  (`include/tslm/samples.h`), so files from different runs and builds
  compare line by line. The same binary and checkpoint reproduce the file
  byte for byte.
- **Vocab map:** `--vocab_map` follows the same rule as for `generate`.
- **Scoring:** completions are scored by hand, 0–5 on grammar, consistency
  and sense, following [`eval/RUBRIC.md`](eval/RUBRIC.md). Scores go in
  `eval/scores.csv`.

## Benchmarks

```bash
scripts/bench.sh W-C        # smoke, 200 steps, 3 runs -> bench/serial_W-C.csv
scripts/bench.sh W-A        # small, 50 steps, B=32, 3 runs (about 10 min serial) -> bench/serial_W-A.csv
```

- **What a run does:** `bin/bench` runs one fixed workload (ROADMAP §12)
  with the real training step and appends one CSV row.
  - **Row contents:** median and mean step time, tokens/s, the per-phase
    means, peak memory, machine id and git hash.
  - **Warmup:** the first 3 steps are discarded.
  - **Prewarm:** the training token file is read once first, so a cold
    page cache does not distort the data time.
- **Manifest:** `bench/<version>_<workload>.manifest.txt` records the
  build, flags, machine and config of the latest run.
- **Conditions:** run benchmarks on an idle machine, from a clean release
  build (`make clean && make`).
- **Options** (environment variables of `scripts/bench.sh`):
  - `TAG=<machine>` writes to `bench/<version>_<tag>_<workload>.csv`, so
    one build measured on two machines never shares a CSV. Checked here
    with `TAG=testcpu OUT_DIR=<dir> scripts/bench.sh W-C 3`, which wrote
    `<dir>/serial_testcpu_W-C.csv`.
  - `MACHINE_ID` overrides the recorded machine id.
  - `VERSION=cuda BIN=bin/cuda-float` benchmarks the CUDA build;
    `VERSION=cuda_causal BIN=bin/cuda-causal-float` the causal-tile build
    (M3.6).
  - `OUT_DIR` and `DATA` set the output directory and token file.

### MPI benchmarks (M2.4)

```bash
make COMM=mpi
NP=2 OUT_DIR=runs/bench_mpi scripts/bench.sh W-A 1               # strong scaling: 2 ranks x batch 16, global 32
NP=2 SCALING=weak OUT_DIR=runs/bench_mpi scripts/bench.sh W-C 1  # weak scaling: 2 ranks x batch 4 each
scripts/mpi_local.sh -np 2 bin/mpi-float/bench_allreduce --presets smoke,small,base --out runs/bench_mpi/allreduce.csv
```

- `scripts/bench.sh` with `NP=<n>` launches `bin/mpi-float/bench` on n
  ranks (`VERSION` defaults to `mpi`):
  - `SCALING=strong` (default) keeps the workload's global batch, so each
    rank gets batch / n, and n must divide it. `SCALING=weak` gives every
    rank the workload's batch.
  - Rows go to `<version>[_<tag>]_<workload>_np<n>_<strong|weak>.csv`.
  - `LAUNCH` replaces the default launcher `scripts/mpi_local.sh -np <n>`
    (for example `LAUNCH=srun` inside a Slurm job). A row whose `ranks`
    column is not n is removed again, and the script fails.
  - CUDA + MPI: `BIN=bin/mpi-cuda-float VERSION=mpi_cuda` (from M3.1).
- `bench_allreduce` times the bare gradient collective
  (`comm_allreduce_avg`) on each preset's parameter buffer and prints a
  table (median of `--reps`, default 20, after `--warmup`, default 3; each
  repetition counts the slowest rank). It covers all six presets by default.
  `--out` appends CSV rows. The method is in
  [`docs/PROFILE_MPI.md`](docs/PROFILE_MPI.md).
- Container runs check the tooling only. Their times are never recorded,
  and they go to `runs/`, not `bench/`. Scaling numbers come from the
  cluster (M5.4).

### Speedup table (B6.4)

```bash
scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda W-A W-B W-C   # on the GPU machine
```

- Prints a Markdown serial-vs-CUDA table (median step, spread, speedup,
  tok/s) from the last 3 rows of each CSV.
- It refuses pairs that differ in workload, machine or commit.
- It exits with status 2 if a spread exceeds ±3% or a row comes from a
  dirty build.
- The GPU-machine procedure and the results table are in
  [`docs/RUNS.md`](docs/RUNS.md) (B6.4).
- **Result** (2026-12-03, i7-6820HQ serial vs Quadro M2000M CUDA, same
  laptop, CUDA attention full-tile): W-A **18.9×**, W-B **23.1×**,
  W-C **9.4×**, every spread within ±3%. Rows are in
  `bench/serial_i7-6820HQ_W-*.csv` and `bench/cuda_W-*.csv`.
- **After B6.2** (CUDA side re-run at `08b71fe`, kept separately in
  `bench/cuda_post-b62_W-*.csv`; the serial rows are unchanged): W-A
  **21.9×**, W-B **25.0×**, W-C **11.2×**:

  ```bash
  VERSION=cuda TAG=post-b62 BIN=bin/cuda-float scripts/bench.sh W-A
  scripts/speedup.sh bench/serial_i7-6820HQ bench/cuda_post-b62 W-A W-B W-C
  ```

- **Like-for-like** (serial re-run at `08b71fe` with the CPU governor on
  `performance`, as the post-B6.2 CUDA rows; `bench/serial_i7-6820HQ-performance_W-*.csv`):
  W-A **20.7×**, W-B **24.0×**, W-C **10.3×**:

  ```bash
  TAG=i7-6820HQ-performance scripts/bench.sh W-A
  scripts/speedup.sh bench/serial_i7-6820HQ-performance bench/cuda_post-b62 W-A W-B W-C
  ```

### Scaling and ablation tables (M5.4)

```bash
scripts/scaling.sh bench/mpi_m2000m-2n strong W-A W-B      # or weak; any <version>_<TAG> prefix
VERSION=mpi SUFFIX=_np8_strong scripts/speedup.sh bench/serial_m2000m-2n bench/mpi_m2000m-2n W-A W-B
ATTENTION=causal scripts/speedup.sh bench/serial_m2000m-2n bench/cuda_causal_m2000m-2n W-A W-B
```

- `scaling.sh` prints a strong or weak scaling table (median step,
  speedup or efficiency vs np 1, `comm_ms`, comm share) from
  `<prefix>_<W>_np<N>_<strong|weak>.csv`, last 3 rows per file. Exit 2 on
  a spread above ±3% or a dirty build.
- `speedup.sh` also takes MPI rows: `VERSION` (`cuda`, `cuda_causal`,
  `mpi`, `mpi_cuda`, `mpi_cuda_causal`; default from `ATTENTION`) and
  `SUFFIX` (appended to the second prefix's file names). Cluster rows
  must share the cluster name and CPU model.
- **Result** (2026-12-05, `m2000m-2n`: two i7-6820HQ + Quadro M2000M
  laptops, 100 Mb/s link, Open MPI 5.0.9): one GPU 22.2× (W-A) / 24.7×
  (W-B) over serial, causal-tile 24.3× / 27.5×; CPU MPI 3.1× / 3.2× at
  np 4 on one node, 2.4× / 2.2× at np 8 across both; CUDA + MPI across
  the two nodes is slower than one GPU. Tables and analysis:
  [`docs/PROFILE_MPI.md`](docs/PROFILE_MPI.md) §4.

### Op benchmark: matmul (developers)

```bash
bin/bench_matmul --out runs/matmul_bench.csv   # matmul forward + backward at the W-A head shape (~30 s serial)
bin/cuda-float/bench_matmul --out bench/matmul_cuda.csv   # the same on the GPU (cuBLAS; about 4 s on the M2000M)
bin/cuda-float/bench_matmul --impl tiled --out bench/matmul_tiled_cuda.csv   # the bespoke tiled GEMM (B2.3)
```

- Times `matmul_forward` and `matmul_backward` alone at one shape (default
  N=8192, C=128, OC=10,000, no bias; `--N --C --OC --bias --warmup --reps`)
  and appends one row: median ms and GFLOP/s for each, device, machine and
  git hash. The CUDA build's copy is `bin/cuda-float/bench_matmul`; the
  cuBLAS result (M2000M: forward 1,100 GFLOP/s, backward 888 GFLOP/s) is in
  [`docs/PROFILE_CUDA.md`](docs/PROFILE_CUDA.md) and `bench/matmul_cuda.csv`.
- `--impl tiled` (CUDA build only; optional task B2.3) times the bespoke
  tiled GEMM (`include/tslm/matmul_tiled.h`) instead of cuBLAS; its rows
  have `version=cuda_tiled`. It is a comparison for the report, not used by
  the model. On the M2000M it reaches 722 GFLOP/s forward (0.66× cuBLAS)
  and 920 GFLOP/s backward (1.04×; `docs/PROFILE_CUDA.md`,
  `bench/matmul_tiled_cuda.csv`). Other builds refuse it
  (`bin/bench_matmul --impl tiled` aborts with "exists only in the CUDA
  build").

### Op benchmark: attention (developers)

```bash
bin/bench_attention --B 2 --T 64 --out runs/attention_bench.csv   # serial (triangular) attention at a reduced shape
```

- Times `attention_forward` and `attention_backward` alone at one shape
  (default one W-A layer: `--B 32 --T 256 --C 128 --NH 4`; also `--warmup
  --reps --seed --machine_id`) and appends one row to the CSV: median ms
  of each, device, machine and git hash.
- `--impl causal` (CUDA build only; optional task B6.3) times the
  causal-tile attention (`include/tslm/attention_causal.h`) instead of the
  model's cuBLAS full-tile one; its rows have `version=cuda_causal`. It is a
  comparison for the report, not used by the model. Other builds refuse it
  (`bin/bench_attention --impl causal` aborts with "exists only in the CUDA
  build"). The CUDA commands (`bin/cuda-float/bench_attention`, both
  `--impl` values) are in [`docs/PROFILE_CUDA.md`](docs/PROFILE_CUDA.md)
  (B6.3). On the M2000M, at one W-A layer, the causal-tile version is 1.47×
  cuBLAS forward and 2.16× backward.

### Profiling (developers)

```bash
scripts/profile.sh          # gprof flat profile of the W-A step (13 steps, ~1 min) -> docs/profile/serial_W-A_gprof.txt
```

It builds `make MODE=profile` (the release flags plus `-pg`, in
`bin/profile-float/`; never used by `make test` or `make dist`). The
analysis is in [`docs/PROFILE.md`](docs/PROFILE.md).

```bash
scripts/profile_cuda.sh     # CUDA: nvprof profile of the W-A step (13 steps) -> docs/profile/cuda_W-A_nvprof.txt (about 10 s on the M2000M)
```

- **Tool:** `nvprof`, which works on the M2000M (sm_50). Nsight Systems is
  not installed with its CUDA 12.9.
- **Needs** a built `bin/cuda-float/bench` (`make BACKEND=cuda`).
- **Output:** per-op, per-family and per-kernel GPU time, then nvprof's
  summary. The analysis goes in
  [`docs/PROFILE_CUDA.md`](docs/PROFILE_CUDA.md) (B6.1).
- **Result** (M2000M, B6.1): matmul 44.6% of GPU time (cuBLAS), softmax +
  cross-entropy 28.2%, attention 15.2%. The GPU is busy for the whole step.

## Long runs

Real training runs and their results are recorded in
[`docs/RUNS.md`](docs/RUNS.md). Loss curves are drawn from `log.csv` by an
offline script (standard-library Python, developers only):

```bash
python3 dev_only/plot_log.py curves.svg runs/<run_name>/log.csv
```

Phase B runs on the M2000M laptop (B6.5; full train set, `docs/RUNS.md`).
The 30-minute fixed-budget comparison, `max_steps` sized so each build
finishes its schedule inside the budget (3,987 ms serial and 182 ms CUDA
per W-A step; results: CUDA trains on 21.95× the tokens):

```bash
bin/train_serial --config configs/small.cfg --run_name budget30_serial --max_minutes 30 --max_steps 437 --eval_every 437 --ckpt_every 0
bin/cuda-float/train_cuda --config configs/small.cfg --run_name budget30_cuda --max_minutes 30 --max_steps 9591 --eval_every 9591 --ckpt_every 0
```

One epoch of the full train set with the CUDA build (`small` 2 h 54 min,
`base` 7 h 16 min on the M2000M), then the prompt samples for scoring:

```bash
bin/cuda-float/train_cuda --config configs/small.cfg --run_name cuda_small_full --max_steps 56620 --log_every 50 --eval_every 500 --ckpt_every 2000
bin/cuda-float/eval --ckpt runs/cuda_small_full/ckpt_56620.bin
bin/cuda-float/train_cuda --config configs/base.cfg --run_name cuda_base_full --max_steps 56620 --log_every 50 --eval_every 500 --ckpt_every 2000
bin/cuda-float/eval --ckpt runs/cuda_base_full/ckpt_56620.bin
```

## Golden test data (developers only)

Tests compare against small reference files committed in `tests/golden/`;
see [`tests/golden/README.md`](tests/golden/README.md). They are regenerated
offline only when a model definition legitimately changes:

The exact commands (a Python virtual environment with
`dev_only/requirements.txt`, then `bin/dump_init` and
`dev_only/gen_golden.py`) are in that file. The PyPI `torch` wheel for Linux
also installs about 2.5 GB of CUDA libraries.

## Layout

```
include/tslm/   public headers (ops.h, model.h, layout.h, backend.h, comm.h, ...)
src/            library: common/ backend/ comm/ ops/ model/ optim/ data/ train/
apps/           command-line tools (thin main()s)
tests/          unit tests (test_*.cpp), golden data, and a 208 KB real-data fixture (tests/fixtures/)
configs/        presets       scripts/  data download, bench.sh, speedup.sh, scaling.sh, profile.sh, profile_cuda.sh
eval/           fixed prompts, scoring rubric and scores template       bench/  committed benchmark CSVs
docs/           DECISIONS.md (decision log), PROFILE.md (optimizations + profile), RUNS.md (long runs),
                HANDOFF.md (what CUDA/MPI kernels must preserve, memory per preset), STATUS.md,
                FINAL_REPORT.md (draft final report: the four builds compared; figures in report_figures/),
                CODE_GUIDE.md (every file and function: what it does and where it fits),
                CLAUDE.md (working rules), ROADMAP.md, ROADMAP_CUDA.md, ROADMAP_MPI.md (the plan per phase)
dev_only/       offline Python (golden files, fixture cutting, loss plots); never built or shipped
```
