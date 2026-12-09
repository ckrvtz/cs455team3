# Project status

**Last updated:** 2026-12-03, through ROADMAP_CUDA task **B2.3** (optional),
the B5.3–B5.5 preparation, ROADMAP task **P6.3**, and the cluster presets
(commit `2d9f89b`). This snapshot is updated on request, not after every task.
- The live record of decisions: [`DECISIONS.md`](DECISIONS.md).
- Build and run instructions: [`../README.md`](../README.md).
- The current phase: [`../ROADMAP_CUDA.md`](../ROADMAP_CUDA.md).

**Summary:** the serial build (Phase A) is complete except for the Serial
Complete review (P5.3). Every CUDA kernel (Phase B) is written and verified
on the M2000M. What remains of Phase B is the GPU sign-off runs (B5.3–B5.5),
profiling and benchmarks (B6) and MPI readiness (B7.1).
- **Serial, working:**
  - the data pipeline;
  - forward and backward passes and AdamW;
  - training with validation and checkpoint/resume;
  - generation, prompt evaluation, benchmarking and profiling.
- **CUDA, working on the GPU** (Quadro M2000M, driver 580.178.04, nvcc
  12.9.86):
  - every `ops.h` function, with cuBLAS for the matrix products (D-B2) and
    deterministic bespoke kernels for everything else;
  - the whole test suite passes in release, `REAL=double`, `MODE=debug`
    and under memcheck, with 0 sanitizer errors (34 programs at the time
    of that run);
  - every op agrees with the serial kernels within its HANDOFF tolerance.
- **Tests:**
  - CPU: 33 test programs (176 test cases) in three build modes (release,
    sanitizer debug, double precision), covering every ROADMAP §10 sign-off
    layer.
  - CUDA builds: 35 programs (two of them CUDA-only).
- **First real `small` run (P5.2):** done. Val loss 2.6455 (ppl 14.1)
  after 2,400 steps on 20M tokens; plateau accepted by the team.
- **Scoring pilot (P6.3):** passed. 30/30 score pairs within ±1, maximum
  difference 1.
- **Written but NOT RUN ON A GPU yet:**
  - the B5.3 synccheck/racecheck stages of `make sanitize`;
  - the B5.4 cross-build resume stage of `make equiv`;
  - the B5 runner `scripts/b5_check.sh`;
  - the B2.3 tiled GEMM.
- **Still open:** the Serial Complete review (P5.3). It must be signed off
  before B5.4's result counts (D-B9).

## Build and project docs
- **`Makefile`:** builds the four modes through `BACKEND`/`COMM`/`REAL`.
  - Targets: `make`, `make test`, `make debug` (sanitizers),
    `make test REAL=double`, `make dist`, `make clean`, and the dev-only
    `make MODE=profile` (gprof).
  - **CUDA:**
    - `make BACKEND=cuda` builds the apps into `bin/cuda-<real>/`;
    - `MODE=debug` builds with `nvcc -G` and syncs after every launch;
    - `make BACKEND=cuda sanitize` runs memcheck over every test, then
      synccheck and racecheck on `test_equiv_ops`;
    - `make equiv` runs the serial-vs-CUDA protocol.
  - **Variables:** `NVCC`, `NVCC_CCBIN` (nvcc's host compiler, needed with
    gcc > 14) and `CUDA_ARCH` (default `sm_50`).
  - Objects rebuild when the compiler, flags, CPU target or nvcc version
    change (target stamp).
  - `make COMM=mpi` stops with one clear message (Phase C).
- **`README.md`:** quick start, reproduction recipes (smoke run, `small` run,
  benchmarks), the CUDA build and test commands with their measured GPU
  times, the B5 runner, and the six presets.
- **`docs/DECISIONS.md`:** every design decision with its reason, including
  each Phase B task and its GPU verification entry.
- **`docs/PROFILE.md`:** every serial optimization and the measured profile.
- **`docs/PROFILE_CUDA.md`:**
  - the cuBLAS matmul benchmark at the W-A head shape: forward
    1,099.6 GFLOP/s, 75.6% of the derived peak; backward 888.4 GFLOP/s,
    61.1%;
  - the note that attention runs full-tile;
  - the B2.3 tiled-GEMM method, with its result table empty until the GPU
    run.
- **`docs/RUNS.md`:** the P5.2 run: commands, plateau criterion, results,
  the supplementary gap measurement and the generation check.
- **`docs/HANDOFF.md`:** what each `ops.h` kernel must preserve in CUDA,
  the per-op equivalence tolerances (confirmed on the GPU), and device
  memory per preset.
- **`ROADMAP_CUDA.md`:** the Phase B plan and its team decisions (§3).
- **`THIRD_PARTY.md`:** citations, including the redistributed TinyStories
  test excerpt and cuBLAS 12.9.2.10.
- **`CLAUDE.md` / `ROADMAP.md`:** the working agreement (with the Phase B
  CUDA rules) and the base technical plan.

## Core infrastructure (`include/tslm/`, `src/common/`, `src/backend/`, `src/comm/`)
- **`build_config.h`, `common.h`, `check.h`:** the build mode, the `real_t`
  type (float, or double for gradient checks), and the `CHECK` error macro.
- **`config.h` + `configs/*.cfg`:** reads and validates `key=value`
  settings and `--key value` options (including `resume`).
  - Presets from ROADMAP §2.1: `smoke`, `small` and `base`.
    - `smoke` was tuned to lr 1e-2 in P4.5.
    - `small` has the P5.2 run values (2,400 steps).
  - Cluster presets, not trained yet:
    - `large` (6 layers, 384 wide, 14,585,856 params);
    - `huge` (8 layers, 512 wide, 30,471,168 params);
    - `full` (10 layers, 640 wide, 55,800,320 params).

    All three keep head size 32. Their lr values and step counts are
    untuned starting points.
- **`rng.h`:** our own random number generator.
- **`timer.h`:** times each training-step phase.
- **`logging.h/.cpp`:** console messages and the fixed-column `log.csv`
  writer.
- **`backend.h`:** the memory layer, which all model memory goes through.
  - `backend_cpu.cpp` is the host implementation.
  - `backend_cuda.cu` is the device implementation. `dev_init` creates the
    cuBLAS handle and the reduction scratch once; `dev_peak_bytes` is the
    allocation high-water mark; `dev_name` names the GPU.
  - `cuda_internal.h` gives the CUDA ops access to the handle and scratch.
- **`comm.h` / `comm_serial.cpp`:** the communication layer, which does
  nothing in the serial build. `comm_mpi.cpp` is a stub for Phase C.
- **`tensor_file.h/.cpp`:** a small file format for golden test data.
- **`tensor_compare.h/.cpp`:** rel-L2 and max-error comparison of two tensor
  dumps, used by the equivalence tools.

## Data pipeline (`src/data/`, `apps/`, `scripts/`)
- **`scripts/download_data.sh`:** downloads TinyStories and the GPT-Neo
  tokenizer files at pinned versions, with checksums.
- **`tokenizer.h/.cpp`:** our own GPT-2/GPT-Neo tokenizer. It matches Hugging
  Face exactly on 31M+ real tokens.
- **`prepare_data`** (app + `prepare.cpp`, `token_file.cpp`): turns the text
  into `train.bin`/`val.bin` with a 10,000-token vocabulary. Coverage is
  99.88%, and reruns give byte-identical files.
- **`dataset.h/.cpp`:** the training data loader. It shuffles with a seed,
  can split batches across processes, resumes exactly, and reads fixed
  file-order batches for validation.
- **`text_codec.h/.cpp`:** prompt encoding and decoding, shared by
  generation and evaluation.
- **`inspect_data`** (app + `vocab_map.cpp`): prints decoded training
  samples.

## Model (`src/ops/`, `src/model/`)
- **`ops.h`:** the contract every numeric function follows, shared by the
  CPU and CUDA builds. The CPU implementations, all with forward and
  backward:
  - embedding, LayerNorm, GELU, residual;
  - matmul: cache-blocked and vectorized;
  - attention: causal lower triangle only, three stages;
  - softmax + cross-entropy and the loss sum;
  - optimizer ops.
- **CUDA kernels** (one `.cu` per op family, D-B11):
  - `elementwise_cuda.cu`: GELU, residual, `scale_inplace`, and two-pass
    `sum_reduce`/`sumsq_reduce`.
  - `embedding_cuda.cu`: embedding forward, plus a deterministic backward
    with no atomics.
  - `optim_cuda.cu`: `adamw_step`.
  - `matmul_cuda.cu`: cuBLAS products, with bias kernels and a
    deterministic dbias.
  - `layernorm_cuda.cu`: LayerNorm with deterministic dgamma/dbeta.
  - `softmax_xent_cuda.cu`: softmax + cross-entropy, one block per row.
  - `attention_cuda.cu`: full-tile cuBLAS strided-batched GEMMs, with causal
    softmax and softmax-backward row kernels. The upper triangle is exactly
    0.
  - `blas_cuda.cuh`: the row-major cuBLAS wrappers.
  - `cuda_common.cuh`: shared device helpers and launch checks.

  Every reduction has a fixed order, so repeated runs are bit-identical
  (D-B3).
- **Worst release-float error against the serial kernels** on the GPU
  (rel-L2), all within HANDOFF's tolerances:
  - matmul dinp 2.29e-6;
  - LayerNorm dbeta 2.39e-6;
  - attention dK 4.63e-7;
  - softmax-xent probs 3.90e-8;
  - `adamw_step` v 7.30e-8;
  - GELU backward 1.57e-8;
  - embedding 0.
- **`matmul_tiled_cuda.cu` + `matmul_tiled.h`** (optional B2.3): a bespoke
  tiled SGEMM to compare against cuBLAS. The model does not use it.
- **`layout.h/.cpp`:** places all parameters and activations in single flat
  buffers. Parameter counts match the spec exactly, including those of the
  cluster presets.
- **`model.h/.cpp`:** creates the model, initializes its weights, and runs
  the forward and backward passes. A fresh `base` model on real data has
  initial loss 9.26 vs ln(10000) = 9.21.
- **`dump_init`** (app): writes init weights and a batch for golden tests.
- **`gradcheck`** (app + `src/train/gradcheck.cpp`): finite-difference check
  of the whole backward pass, in the double build only.
  - Serial: worst relative error 3.1e-8 (tied) at the default seed; 10/10
    seeds pass, tied and untied.
  - CUDA double: passes on both models, worst tensor 1.1e-8.

## Optimizer and training (`src/optim/`, `src/train/`, `apps/`)
- **`optim.h/.cpp`:** learning-rate schedule (warmup, then cosine),
  global-norm gradient clipping, and AdamW with weight decay on 2-D weights
  only. Matches a 5-step PyTorch AdamW run (worst parameter error 1.7e-5 in
  float).
- **`train.h/.cpp` + `train_serial`** (`train_cuda` in the CUDA build): the
  training loop.
  - One shared `train_step()` (also used by `bench`), per-phase timing,
    NaN/Inf checks and `log.csv`.
  - The smoke preset runs 200 steps on the full data and ends at val loss
    5.69 (corrected from 5.70; DECISIONS).
- **`eval.h/.cpp`:** validation loss and perplexity on fixed validation
  batches; a fresh model scores ≈ ln(10000).
- **`manifest.cpp`:** each run's `manifest.txt` (git hash, build, machine,
  full config); it can be reloaded with `--config` to rerun.
- **`checkpoint.h/.cpp`:** checkpoint save/load (weights, optimizer state,
  data position) with a checksum; `--resume` continues a run bit-exactly.
- **`eval_loss`** (app): the loss of a checkpoint on fixed batches of any
  token file. It reproduces a run's val loss exactly.

## Generation, evaluation, benchmarking
- **`generate.h/.cpp` + `generate`** (app): greedy or temperature/top-k
  sampling with a sliding context window and its own random stream. Greedy
  output is reproducible.
- **`samples.h/.cpp` + `eval`** (app): the 10 fixed prompts in
  `eval/prompts.txt`, one greedy and one temperature-0.8 completion each,
  written to `samples_<step>.txt` in a fixed, byte-reproducible layout.
- **`eval/RUBRIC.md` + `eval/scores.csv`:** the 0–5 scoring rubric (grammar,
  consistency, sense) and the scores. Two raters scored the serial `small`
  milestone (`serial-small-2400`), which serves as both the P6.3 pilot and
  the serial milestone's prompt evaluation.
- **`bench.h/.cpp` + `bench`** (app) + **`scripts/bench.sh`:** one CSV row per
  fixed-workload run (ROADMAP §12).
  - It reads the token file once first, so the page cache is warm.
  - The first 3 steps are discarded.
  - In CUDA builds the machine column also names the GPU.
  - Serial results (Xeon @ 2.30GHz with AVX-512, 1 core, 3 runs each,
    within ±1.2% of their mean):

    | Workload | Median step | Tokens/s | File |
    |---|---|---|---|
    | W-A (small, B=32) | 3,610 ms | 2.25k–2.30k | `bench/serial_W-A.csv` |
    | W-C (smoke) | 20.1 ms | 6.3k–6.4k | `bench/serial_W-C.csv` |
- **`matmul_bench.h/.cpp` + `bench_matmul`** (app): times the matmul ops
  alone at one shape. `--impl tiled` selects the B2.3 GEMM in CUDA builds.
  M2000M cuBLAS results are in `bench/matmul_cuda.csv`.
- **Equivalence tools:**
  - `dump_step` (app + `dump_step.cpp`): writes the step-0 loss and every
    gradient.
  - `compare_tensors` (app): compares two dumps.
  - `scripts/equiv.sh` (`make equiv`): the ROADMAP §10 protocol, serial vs
    CUDA:
    - step-0 loss and gradients;
    - 100-step val loss for `smoke` and `small`;
    - checkpoint resume across builds, both ways.

    Serial vs serial (`EQUIV_B=cpu`) gives every error 0 on the cloud Xeon
    and on the M2000M machine's CPU.
- **GPU tooling:**
  - `scripts/gpu_check.sh` (+ `gpu_check.cu`): the B0.1 machine
    verification report.
  - `scripts/b5_check.sh`: runs the B5 sign-off stages on the GPU and
    writes `runs/b5/report.txt`.
- **`scripts/profile.sh`:** gprof profile of the W-A step
  (`docs/profile/serial_W-A_gprof.txt`).
  - Matmul is 81.4% of sampled time; backward is 60.9% of step time.
  - Analysis in `docs/PROFILE.md`.

## Runs
- **P5.2 `small` run** (`docs/runs/small_p52/`: `log.csv`, `manifest.txt`,
  `curves.svg`, `samples_2400.txt`):
  - Run on a teammate's i7-6820HQ: 2,400 steps on 20M tokens, val loss
    5.9065 → 2.6455 (ppl 14.1). Its first 260 steps are bit-identical to a
    run on the reference Xeon.
  - Plateau criteria: 1 and 3 met; criterion 2 missed. On 100 batches each,
    train and val agree within 0.015. The plateau was accepted by the team.
  - Generation from its checkpoint is mostly grammatical TinyStories-style
    text.
  - **Scored (P6.3):** 30/30 rater pairs within ±1. Means (grammar /
    consistency / sense): 2.3 / 2.3 / 2.1 and 2.3 / 2.5 / 2.1.
- **No CUDA training run yet.** The full-dataset CUDA runs are B6.5.

## Tests (`tests/`)
- **`test.h`:** our own test harness. Child processes start by fork + exec,
  so CUDA state is never inherited.
- **`devbuf.h`, `host_ops.h`, `test_util.h`:** device buffers through
  `backend.h`, host-array wrappers over the ops for hand-written cases, and
  the shared test helpers, so one suite runs in every build (D-B7).
- **33 test programs (176 test cases)** in the CPU build, covering:
  - build mode, config (all six presets), RNG, memory/communication/timer,
    layout;
  - tokenizer, `prepare_data`, data loader, vocab map;
  - forward ops, matmul, attention, softmax, model, golden tests;
  - backward ops (matmul, attention, softmax, model), gradient check;
  - optimizer, training loop, checkpoints, validation;
  - overfit and smoke training;
  - the sign-off tests (determinism across processes, resume, full-model
    causality);
  - sampling and generation, the samples layout, and the bench libraries;
  - `test_equiv_ops`: every op against the serial reference kernels
    (`ops_ref`) over a shape sweep. In the CPU build every row is 0.
  - `test_equiv_tools`: `dump_step` and `compare_tensors`.
- **CUDA-only programs:** `test_blas_cuda` (the cuBLAS wrappers) and
  `test_matmul_tiled_cuda` (the B2.3 GEMM, not yet run on a GPU), for 35
  in CUDA builds.
- **`tests/fixtures/`:** a 208 KB excerpt of real tokenized TinyStories, so
  the smoke tests need no download.
- **`tests/golden/`:** tokenizer cases and the PyTorch float64 init weights,
  forward results, gradients and 5-step AdamW trajectories. On the GPU the
  float golden rows pass. The tightest is `tiny_untied_x10` at gradient
  rel-L2 4.0e-5, against a tolerance of 1e-4.

## Offline tools (`dev_only/`, never built or shipped)
- **`gen_tokenizer_golden.py`:** generates the tokenizer reference cases.
- **`gen_golden.py`:** the float64 PyTorch reference model (loss, gradients,
  AdamW trajectory).
- **`truncate_tokens.py`:** cuts the validation fixture from `val.bin`.
- **`plot_log.py`:** train/val loss curves from `log.csv` as SVG (standard
  library only).

## Next
1. **P5.3:** the Serial Complete review against ROADMAP §14. It must be
   signed off before B5.4's result counts (D-B9).
2. **B5 sign-off on the M2000M:**
   - Run `scripts/b5_check.sh`, which covers:
     - the suites (B5.1/B5.2);
     - `make sanitize` with synccheck and racecheck (B5.3);
     - `make equiv` serial vs CUDA with cross-build resume (B5.4);
     - the apps (B5.5).
   - Also run the B2.3 tests and its `bench_matmul --impl tiled`
     comparison.
3. **B6:** profile W-A with nsys/ncu (B6.1); optimize the top bespoke
   kernels (B6.2); then:
   - CUDA and same-machine serial benchmarks (B6.4);
   - the fixed-budget comparison and full-dataset CUDA runs (B6.5).
4. **B7.1:** device-pointer readiness of `comm.h`, before Phase C (MPI).
