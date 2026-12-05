# CUDA profile and optimizations (Phase B)

Every CUDA performance number and every optimization, with why and its
measured effect (ROADMAP_CUDA.md §4, B2.2, B2.3, B6.1, B6.2). The rules are
those of `docs/PROFILE.md` and CLAUDE.md §7:
- every number names its machine (CPU, GPU, driver) and comes from a
  committed CSV or profile;
- builds are clean release builds (`make clean`, then `make BACKEND=cuda`);
- `nsys`/`ncu` are dev-time tools only.

Target GPU (D-B1): NVIDIA Quadro M2000M, sm_50, 4 GB, ≈ 1.4 TFLOP/s FP32 peak
(ROADMAP_CUDA.md §1).

## B2.2: cuBLAS matmul at the W-A head shape

**What.** `matmul_forward` and `matmul_backward` alone at the W-A output
head: N = B·T = 8192, C = 128, OC = V = 10,000, no bias.
- Forward is one `cublasSgemm` (2·N·C·OC = 21.0 GFLOP).
- Backward is two (dinp and dW, 42.0 GFLOP).

The mapping is in `src/ops/matmul_cuda.cu` and `src/ops/blas_cuda.cuh`.

**How.** `bench_matmul` (`include/tslm/matmul_bench.h`):
- 3 warmup calls, then the median of 10;
- each call is bracketed by `dev_sync()`, so the time is the whole op;
- the run appends one CSV row.

On the GPU machine, from a clean build:

```bash
make clean && make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14
bin/cuda-float/bench_matmul --out bench/matmul_cuda.csv     # run 3 times
```

Commit `bench/matmul_cuda.csv` and fill in the table from it.

**Result** (2026-12-03, code commit `8697242`, after `make clean`):
- **Machine:** Quadro M2000M (sm_50), driver 580.178.04 (CUDA 13.0), CUDA
  runtime 12.9, cuBLAS 12.9.2.10; host Intel Core i7-6820HQ @ 2.70GHz.
- **GPU state:** idle before the run (0 %, 5 MiB used, P0), with the SM
  clock at its 1,137 MHz maximum before and after. The GPU also drives the
  desktop; no other compute process ran.
- **Runs:** three, each 3 warmup + median of 10, in
  [`bench/matmul_cuda.csv`](../bench/matmul_cuda.csv). The table shows the
  median of the three runs.
  - forward 19.065 / 19.071 / 19.079 ms;
  - backward 47.210 / 47.213 / 47.353 ms.
- **Peak:** % of FP32 peak is relative to the derived 1,455 GFLOP/s
  (5 SMs × 128 FP32 lanes × 2 × 1,137 MHz; B0.1 in `docs/DECISIONS.md`).

| Machine | Op | Median ms | GFLOP/s | % of FP32 peak | CSV |
|---|---|---|---|---|---|
| M2000M, driver 580.178.04 | forward (1 SGEMM, 21.0 GFLOP) | 19.071 | 1,099.6 | 75.6 % | `bench/matmul_cuda.csv` |
| M2000M, driver 580.178.04 | backward (2 SGEMMs, 42.0 GFLOP) | 47.213 | 888.4 | 61.1 % | `bench/matmul_cuda.csv` |

- **Backward is less efficient than forward.** Its dW product,
  `dout^T · inp`, has a [10,000 × 128] output and a K = 8192 reduction
  depth. That shape is unlike the forward's [8192 × 10,000] output with
  K = 128. This is an observation; no per-GEMM profile was taken (that is
  B6.1).
- The forward time agrees with B0.1's informal head-GEMM timing on this GPU
  (19.3–19.5 ms, a different harness).
- Attention is not involved: these are matmul-only timings.

## B2.3 (optional): bespoke tiled SGEMM against cuBLAS

**What.** A tiled GEMM written for this project,
`src/ops/matmul_tiled_cuda.cu` (`include/tslm/matmul_tiled.h`,
namespace `tslm::tiled`). It is a comparison exercise for the report. The
model never calls it: it keeps `ops::matmul_*` on cuBLAS (D-B2).
- **Tiles:** 128 × 128 of C per 256-thread block, K in steps of 8. Both
  operand slabs are stored k-major in shared memory, with rows padded to
  132.
- **Prefetch:** the next step's global loads go into registers before the
  current step's FMAs.
- **Register blocking:** each thread owns 8 × 8 outputs, in two groups of 4
  that are 64 apart, read with 16-byte shared-memory loads.
- **Order:** one FMA per k, in ascending k. No atomics, so the result is
  bit-identical from run to run.
- The kernel's header comment has the full launch configuration and
  tiling.
- `tiled::matmul_forward/backward` run the same products as the cuBLAS ops
  (`matmul_cuda.cu`), so the two are timed on identical work.

**Registers** (`-O3 -arch=sm_50 -Xptxas -v`, over the four transpose
variants of the kernel):

| Build | nvcc 12.0 (cloud dev container) | nvcc 12.9 (M2000M machine) | Shared memory / block | Spills |
|---|---|---|---|---|
| float | 115–116 | 112–116 | 8,448 B | 0 |
| double | 214 | 214–220 | 16,896 B | 0 |

At 256 threads and sm_50's 64 K registers per SM, this allows 2 resident
blocks per SM in float and 1 in double.

**Correctness.** Two tests cover it:
- `tests/test_matmul_tiled_cuda.cu` (CUDA builds only) tests `tiled::gemm_rm`
  against a host double reference over:
  - 9 shapes, including edge tiles and K = 0;
  - all 4 transpose combinations;
  - α/β ∈ {(1, 0) with a NaN-filled C, (1, 1), (0.5, −2)}, with and without
    bias.

  It also checks that the padding is untouched, that a repeat is
  bit-identical, and that a bad leading dimension aborts.
- `test_equiv_ops` adds the row pair `tiled_matmul_fwd` / `tiled_matmul_bwd`:
  the same shape sweep and the same rel-L2 ≤ 1e-5 tolerance as
  `matmul_forward/backward`, against the serial kernels (`ops_ref`).

**How.** On the GPU machine, from a clean build, interleaving the two
implementations so that both see the same clock state:

```bash
make clean && make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14
for i in 1 2 3; do
  bin/cuda-float/bench_matmul --impl tiled --out bench/matmul_tiled_cuda.csv
  bin/cuda-float/bench_matmul --out bench/matmul_tiled_cuda.csv
done
```

- The tiled rows have `version=cuda_tiled`; the cuBLAS rows have
  `version=cuda`.
- Commit `bench/matmul_tiled_cuda.csv` and fill in the table from it.

**Result** (2026-12-03, code at commit `f7bd6e4`; the tiled GEMM is
unchanged since `1907fa8`; after `make clean`):
- **Machine:** Quadro M2000M (sm_50), driver 580.178.04 (CUDA 13.0), CUDA
  runtime 12.9, cuBLAS 12.9.2.10; host Intel Core i7-6820HQ @ 2.70GHz.
- **GPU state:** idle before the run (0 %, 5 MiB, no compute process).
  After the run the SM clock was at its 1,137 MHz maximum, P0, 54 °C, with
  no active throttle reasons.
- **Runs:** three of each, interleaved, each 3 warmup + median of 10, in
  [`bench/matmul_tiled_cuda.csv`](../bench/matmul_tiled_cuda.csv). The
  table shows the median of the three.
  - tiled forward 29.034 / 29.024 / 29.031 ms;
  - tiled backward 45.597 / 45.914 / 45.320 ms;
  - cuBLAS forward 19.061 / 19.055 / 19.061 ms;
  - cuBLAS backward 47.203 / 47.219 / 47.230 ms.
- **Agreement with B2.2:** the cuBLAS rows agree with the B2.2 rows in
  `bench/matmul_cuda.csv` (19.071 / 47.213 ms) to within 0.06 %.
- **Peak:** % of FP32 peak is relative to the derived 1,455 GFLOP/s
  (B2.2).

| Machine | Op | cuBLAS ms | cuBLAS GFLOP/s | Tiled ms | Tiled GFLOP/s | Tiled / cuBLAS | CSV |
|---|---|---|---|---|---|---|---|
| M2000M, driver 580.178.04 | forward (21.0 GFLOP) | 19.061 | 1,100.2 (75.6 %) | 29.031 | 722.4 (49.6 %) | 0.66× | `bench/matmul_tiled_cuda.csv` |
| M2000M, driver 580.178.04 | backward (42.0 GFLOP) | 47.219 | 888.3 (61.0 %) | 45.597 | 919.9 (63.2 %) | 1.04× | `bench/matmul_tiled_cuda.csv` |

- **Forward:** cuBLAS is 1.52× faster. A likely reason, not profiled: the
  shape has K = 128 (only 16 k-steps of 8 per tile), so the tiled kernel's
  prologue and epilogue weigh more. Which kernel cuBLAS picks is not
  visible without a profile.
- **Backward:** the tiled ops are 3.5 % faster than cuBLAS. That is larger
  than the tiled runs' 1.3 % spread, and every tiled run beat every cuBLAS
  run.
  - The tiled ops run the same two GEMMs as the cuBLAS ops: dinp with
    K = 10,000, and dW with K = 8192.
  - Which of the two accounts for the gain was not measured; a per-GEMM
    profile is B6.1.
- **The model stays on cuBLAS (D-B2)**, as decided. The tiled GEMM is a
  comparison for the report. Its whole-backward lead is small, and it loses
  the forward by more than it gains there.

## B4.1: attention forward is full-tile

`attention_forward` (`src/ops/attention_cuda.cu`) runs both products as
cuBLAS strided-batched GEMMs over the NH heads, one call per batch row:
`Q·Kᵀ` (scaled by α = 1/√hs) and `att·V`. cuBLAS computes the whole T×T
tile. A row kernel then masks it: the causal softmax, with exact zeros above
the diagonal. That is about twice the score and att·V arithmetic of the
serial kernel, which visits only the causal lower triangle
(`docs/PROFILE.md`).

Every CUDA timing that includes attention must therefore say
**"full-tile attention"**: the model always uses it (D-B2). The optional
causal-tile version (B6.3, below) is a separate comparison and never
replaces it in a model timing.

## B6.1: profile of the W-A step

**Tool: `nvprof`.** On the M2000M machine:
- `nsys --version` fails: "Nsight Systems 2025.1.3 hasn't been installed
  with CUDA Toolkit 12.9";
- `nvprof --version` works.

Nsight Compute (`ncu`) is not used: as far as we know it does not support
the sm_50 GPU, and that has not been tested. `nvprof` traces every kernel
launch on sm_50. Like gprof, it is a dev-time tool only.

**How.** `scripts/profile_cuda.sh` (with `scripts/nvprof_ops.awk`) runs the
W-A workload (`small`, B=32, T=256), shortened to 13 steps as in the serial
profile, through `bin/cuda-float/bench` three times:
1. **unprofiled,** for the reference median step;
2. **under `nvprof`:** the GPU-activity and API summary, kept verbatim in
   the output;
3. **under `nvprof --print-gpu-trace`:** every launch with its duration and
   grid.

The trace is grouped per op, per op family and per kernel, as ms per step
(total over the 13 steps ÷ 13) and share of total GPU time. The output is
`docs/profile/cuda_W-A_nvprof.txt`.

**Attribution** (details in `scripts/nvprof_ops.awk`):
- **Our kernels** are recognised by name.
- **Phase** comes from launch order on the one stream:
  - `embedding_forward_kernel` starts the forward;
  - `softmax_xent_backward_kernel` starts the backward;
  - a reduction after the backward is the grad norm;
  - in the forward, a reduction is the loss.
- **cuBLAS kernels are split by launch order.**
  - `attention_forward` issues B strided-batched GEMMs, then
    `causal_softmax_kernel`, then B more.
  - `attention_backward` issues 2B GEMMs, then
    `causal_softmax_backward_kernel`, then 2B more.
  - The cuBLAS launches in those windows are attention; every other cuBLAS
    launch is a matmul GEMM.
  - A short or interrupted window is a violation.
  - The script checks the per-step counts: 27 matmul GEMMs (3 × (4L + 1))
    and 384 attention GEMMs (6 × B × L), with no violations. It prints the
    result as `attribution check: PASS/FAIL`. On FAIL, the matmul/attention
    split of the cuBLAS time is not valid, but the per-kernel table still is.
  - **Why not grid z:** the first design, grid z = 1 for matmul and
    z = NH for attention, failed on the GPU. cuBLAS's unbatched GEMM
    kernels also use grid z: z = 3, 4, 16, 32 and 64 for W-A's shapes. Only
    3 of the 27 matmul GEMMs had z = 1, and 2 had z = 4 = NH.
- **Steps are checked with AdamW's launch count:** `adamw_step` launches
  once per parameter tensor, 12L + 4 times per step (+1 untied), and the
  script checks this. The first design expected one launch per step.
- **The 3 warmup steps are included.** Every step launches the same
  kernels, so they don't change the shares. The one-time parameter upload
  is in the HtoD memcpy row, labelled as such.
- **GPU busy time ÷ unprofiled step time** shows how much of the step the
  GPU is idle (host launch overhead, synchronising scalar copies).

**Commands** (on the GPU machine, from a clean committed tree):

```bash
make clean && make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14
scripts/profile_cuda.sh        # about 10 s on the M2000M; writes docs/profile/cuda_W-A_nvprof.txt
```

**Result** (2026-12-03). The text profile is
`docs/profile/cuda_W-A_nvprof.txt`.
- **Machine:**
  - GPU: Quadro M2000M (sm_50), driver 580.178.04, nvprof 12.9.79.
  - CPU: i7-6820HQ.
- **Build:** `bin/cuda-float` built from scratch at `f9914ea`, nvcc 12.9.86.
  The file's `git` line reads `f9914eae805e-dirty` because only the two
  profiling scripts, fixed in this task, were uncommitted. The binary has
  no uncommitted code.
- **Attribution check:** PASS. Per step: 27 matmul GEMMs, 384 attention
  GEMMs, 0 window violations, and AdamW 28 launches (as expected).
- **Step time:**
  - unprofiled median: 210.730 ms;
  - under nvprof: 212.529 ms;
  - under the trace: 212.631 ms;
  - GPU time per step: 213.155 ms.
- **The GPU is busy for the whole step** (101.2% of the unprofiled median;
  the profiled runs are about 1% slower). The 411 cuBLAS calls and about
  120 other launches per step cost no visible host overhead. B6.2 should
  shorten kernels, not cut launches.

### Share by op family

| Family | ms/step | Share of GPU time |
|---|---|---|
| matmul (cuBLAS GEMMs + bias/dbias kernels) | 95.093 | 44.6% |
| softmax_xent | 60.137 | 28.2% |
| attention (batched GEMMs + softmax row kernels) | 32.378 | 15.2% |
| memory (memset, memcpy) | 8.002 | 3.8% |
| layernorm | 7.782 | 3.7% |
| gelu, residual, embedding, loss sum | 8.612 | 4.0% |
| optimizer (grad norm, clip, AdamW) | 1.151 | 0.5% |

### Share by op

| Op | ms/step | Share | Serial share (`docs/PROFILE.md`) |
|---|---|---|---|
| `matmul_backward` (cuBLAS 63.681 + dbias 1.920) | 65.601 | 30.8% | 56.9% |
| `matmul_forward` (cuBLAS 26.576 + bias 2.916) | 29.492 | 13.8% | 24.5% |
| `softmax_xent_forward` | 45.318 | 21.3% | 6.1% |
| `attention_backward` (cuBLAS 16.703 + softmax 2.716) | 19.419 | 9.1% | 4.3% |
| `attention_forward` (cuBLAS 7.123 + softmax 5.835) | 12.958 | 6.1% | 2.3% |
| `softmax_xent_backward` | 14.819 | 7.0% | 1.6% |
| `gelu_forward` + `gelu_backward` | 3.057 | 1.4% | 1.6% |
| `layernorm_forward` + `layernorm_backward` | 7.782 | 3.7% | 1.4% |

- **The shares measure different things:**
  - Serial shares are gprof-sampled CPU time (Xeon, `docs/PROFILE.md`).
  - CUDA shares are GPU kernel time.
  - Both rank where time goes; they are not compared as times.
- **cuBLAS:** 114.083 ms per step (53.5%), 90.257 ms of it in the matmul
  GEMMs. The model keeps cuBLAS (D-B2), so this is not B6.2's to tune
  except for call shapes and batching.
- Our own kernels and the memsets/memcpys take the other 46.5%.

### Findings and B6.2 candidates

In order of time per step. The estimates assume the M2000M's peak memory
bandwidth of about 80 GB/s, derived from `nvidia-smi`'s 2,505 MHz maximum
memory clock on a 128-bit GDDR5 bus. They are not measured bounds.

1. **`softmax_xent_forward_kernel`: 45.3 ms, the largest single kernel**
   (one launch per step, more than the whole matmul forward).
   - It makes three passes over N × V = 8,192 × 10,000 floats (328 MB):
     read logits, read logits and write `probs`, then read and write
     `probs` again. That is about 1.6 GB, roughly 20 ms at 80 GB/s.
   - The rest is likely FP64: pass 2 sums `e[v]` in double, and pass 3
     divides in double per element. sm_50 runs double at 1/32 of the float
     rate. This is a hypothesis for B6.2 to test, not measured.
   - Any change must keep the HANDOFF tolerances and the fixed reduction
     order (D-B3).
2. **`softmax_xent_backward_kernel`: 14.8 ms.**
   - It reads `probs` and reads and writes `dlogits`: about 1 GB, roughly
     12 ms at 80 GB/s, so it is near the bandwidth bound already.
   - Fusing it into the forward (writing `dlogits` while `probs` is in
     hand) would need the op split of `ops.h` to change. That is a contract
     change, not a B6.2 kernel change.
3. **Attention: 32.4 ms.**
   - The 384 strided-batched GEMMs, 32 per product, take 23.8 ms.
   - The softmax row kernels take 8.6 ms, 5.8 of it the forward.
   - Batching all B × NH heads in one call is not possible with one
     stride, because the batch and head strides of `qkv` differ. It would
     need `cublasSgemmBatched` with pointer arrays (a B6.2 candidate). B6.3
     is the causal-tile alternative.
4. **memset: 7.9 ms per step** (18 launches).
   - It covers the grad zeroing (`train.cpp`) and the activation buffers
     zeroed in `model.cpp`.
   - Which buffers dominate is not measured; checking whether every
     zeroed buffer needs it is a B6.2 candidate.
5. **LayerNorm 7.8 ms; `embedding_dwte_kernel` 4.4 ms** (the
   deterministic dwte without atomics, one launch). Bias add and dbias
   kernels take 4.8 ms. GELU, residual and the optimizer are each under
   3.1 ms.

## B6.2: kernel optimizations from the B6.1 profile

**Setup:**
- **Machine:** Quadro M2000M (sm_50), driver 580.178.04, nvcc 12.9.86;
  host CPU i7-6820HQ.
- **Workload:** W-A (`small`, B=32, T=256).
- **Rules:**
  - each candidate is measured on its own with `scripts/profile_cuda.sh`
    (nvprof, per-op ms per step) and kept only if it helps;
  - numerics are re-verified on the final code.

**Before and after.** Both are from-scratch builds and profiles:
- before: clean `7675d40`, `docs/profile/cuda_W-A_nvprof_b62_before.txt`;
- after: `7675d40` plus this change, `docs/profile/cuda_W-A_nvprof_b62_after.txt`.
  That file's `git` line ends in `-dirty` because the profiled code was the
  uncommitted B6.2 diff.

**W-A step** (`bench`, 3 runs of 50 steps each, from committed CSVs):
- before: `bench/cuda_W-A.csv` (B6.4, clean `e20ad74`): 210.520 / 210.514 /
  210.563 ms;
- after: `bench/cuda_post-b62_W-A.csv` (clean `08b71fe`): 182.045 /
  181.790 / 182.076 ms.

The median step drops from 210.520 to **182.045 ms (−13.5%, 1.16×)**.
Tokens/s (median) rise from 38,913 to 45,000.
- Between those two commits only `src/ops/softmax_xent_cuda.cu` and
  `src/ops/attention_cuda.cu` changed (the B6.2 diff).
- The two runs were on different days with different CPU governors
  (`powersave` before, `performance` after; `docs/RUNS.md`). W-A is
  GPU-bound (B6.1), so the governor should matter little, but it was not
  measured.
- The bench runs made during B6.2 itself are not quoted: their CSVs were not
  committed (CLAUDE.md §7, correction of 2026-12-04 in
  `docs/DECISIONS.md`).

| Op (ms per step, nvprof) | Before | After | Change |
|---|---|---|---|
| `softmax_xent_forward` | 45.478 | 19.006 | **2.39× faster** (kept) |
| attention forward softmax row kernel (2 launches) | 5.834 | 2.660 | **2.19× faster** (kept) |
| `softmax_xent_backward` | 14.803 | 14.797 | unchanged (candidate rejected, see below) |
| `bias_add` (8 launches) | 2.905 | 2.909 | unchanged (candidate rejected) |
| GPU time per step | 213.795 | 183.462 | −30.3 ms |

**The candidates one at a time.** Each row was built incrementally on
the previous one and profiled with nvprof, ms per step. These are
diagnostics; the table above holds the recorded figures.

| # | Change | Op time | Unprofiled 13-step median | Kept |
|---|---|---|---|---|
| 0 | baseline | xent fwd 45.478 | 211.850 | |
| 1a | xent fwd: double reciprocal per row, double multiply per element (was a double divide per element) | 23.951 | 190.692 | superseded by 2 |
| 1b | 1a + recompute `exp` in pass 3 instead of storing it in `probs` | 24.728 | 190.809 | no (slower; retried in 3) |
| 2 | xent fwd: `real_t(1/S)` per row and one `real_t` multiply per element (stash kept) | 20.604 | 187.065 | superseded by 3 |
| 3 | 2 + recompute `exp` in pass 3 (one 328 MB write fewer) | **19.066** | 186.141 | **yes** |
| 4 | xent bwd: block per row, no 64-bit `i / V`, `i % V` | 15.035 (was 14.759) | 186.752 | no |
| 5 | `bias_add`: incremental column, no 64-bit `i % OC` per element | 3.000 (was 2.915) | 185.688 | no |
| 6 | attention softmax: `real_t(1/sum)` per row, one multiply per element | **2.668** (was 5.845) | 182.933 | **yes** |

**What the measurements show:**
- **Double-precision arithmetic was the cost, not memory traffic.** The
  M2000M runs double at 1/32 of the float rate.
  - Removing the per-element double divide (1a) saved 21.5 ms by itself.
  - Moving the last double multiply and its conversions to float (2) saved
    another 3.3 ms.
  - Storing or recomputing `e` only mattered once the double work was gone:
    1b lost 0.8 ms, while 3 gained 1.5 ms.
- **The remaining xent forward is near the memory bound.** Four passes
  over the 328 MB logits/probs take about 16 ms at the 80 GB/s peak; the
  kernel runs in 19.0 ms. The row sum S stays a double accumulation (CLAUDE.md §5).
- **64-bit integer division was not the bottleneck** of these two
  elementwise kernels (4, 5), so they were left unchanged.
  - The xent backward (three passes over 328 MB, about 12 ms at peak) runs
    at 14.8 ms.
  - `bias_add` (151 MB read and written, about 1.9 ms at peak) runs at
    2.9 ms over 8 launches. What limits it was not measured further.

**Numerics.** probs and att become `e · real_t(1/S)`: two roundings instead
of serial's one rounding of `e/S`, so they are within about 1 ulp of
serial. The loss still uses the double S exactly as before. All of these
were run on the final code:
- **`test_equiv_ops` (float):**
  - `softmax_xent_forward` probs rel-L2 4.25e-08 (tolerance 1e-6), losses
    max rel 1.19e-07 (1e-6);
  - attention_forward att 1.79e-07 and out 2.03e-07 (1e-5);
  - repeat bit-identical.
- **Double build:** probs 3.25e-15, losses 1.01e-13.
- **Test suites:** `make BACKEND=cuda test` 38/38 (float) and 38/38
  (`REAL=double`), 0 warnings.
- **`make BACKEND=cuda sanitize`:** passed (memcheck 38/38; synccheck and
  racecheck clean).
- **`make equiv` (ROADMAP §10): PASS.**

  | Check | B6.2 | B5 |
  |---|---|---|
  | smoke step-0 loss rel | 8.08e-10 | 8.08e-10 |
  | smoke worst gradient rel-L2 | 2.42e-06 | 2.43e-06 |
  | smoke 100-step val rel | 3.36e-03 | 4.00e-03 |
  | small step-0 loss rel | 1.18e-09 | 8.56e-10 |
  | small worst gradient rel-L2 | 1.80e-06 | 1.79e-06 |
  | small 100-step val rel | 1.69e-09 | 0 (to 9 digits) |

  Both cross-build resumes pass.
- **`make test` (CPU):** 35/35; the serial build is unchanged.

**Not changed (B6.1 candidates still open):**
- **LayerNorm (7.8 ms):** its row statistics are double accumulations by
  design (HANDOFF). Float sums would risk the 1e-6 tolerance on rows whose
  mean is near zero.
- **`embedding_dwte` (4.4 ms):** the bit-exact serial order means one
  thread per column walks all N rows. A faster deterministic version needs
  positions grouped by token, i.e. new scratch in the backend. That is a
  larger change.
- **memsets (7.9 ms):** not investigated.
- **Attention GEMM batching:** unchanged; see B6.3 for the causal-tile
  alternative.

**Estimated gains of the open candidates (2026-12-04; ESTIMATES, not
measured).** Inputs: the post-B6.2 profile
(`docs/profile/cuda_W-A_nvprof_b62_after.txt`, ms per W-A step), the
post-B6.2 W-A median of 182.0 ms (`bench/cuda_post-b62_W-A.csv`), the
derived 80 GB/s memory bandwidth and FP32 peak above, and FP64 at 1/32 of
FP32 on sm_50 (about 23 G double ops/s). W-A: N = 8,192, C = 128, V = 10,000,
L = 2, so one [N, C] float tensor is 4.19 MB and [N, V] is 327.7 MB.

| Candidate | Now | Floor (estimate) | Possible saving | Share of 182 ms | Within the B6.2 rules? |
|---|---|---|---|---|---|
| `embedding_backward` (dwte by token groups) | 4.48 | 0.2–0.5 | **≈ 4 ms** | ≈ 2.2% | Yes, with a small integer scratch |
| LayerNorm fwd + bwd | 7.77 | ≈ 2.1 (bandwidth); ≈ 3.5 of FP64 work kept by design | **≈ 1–3 ms** | 0.5–1.6% | Yes, if row statistics stay double |
| memset of `d_logits` | ≈ 5.6 of the 7.88 | 0 | **≈ 5.6 ms** | ≈ 3.1% | No: needs a contract change |
| other memsets | ≈ 2.3 | ≈ 1.7 | ≤ 0.6 ms | ≤ 0.3% | Yes, but little to gain |
| causal-tile attention (B6.3 kernels in the model) | see note | | **≈ 15 ms** | ≈ 8% | No: team decision (D-B2) |

- **`embedding_backward`.** One block of C = 128 threads (one SM of five)
  walks all 8,192 rows in order. Each step is a dependent global load-add-
  store into `dwte`, about 0.55 µs per row, so the kernel is latency-bound,
  not bandwidth-bound: it moves only about 15 MB (≈ 0.2 ms at 80 GB/s).
  - Fix: a stable, integer-only grouping of positions by token (histogram,
    exclusive scan, stable scatter; no float atomics), then one warp per
    (token, column slice) adds its positions in increasing n.
  - The per-element order is serial's, so the result stays bit-exact
    (HANDOFF requires bit-exact).
  - Scratch: about N + V + 1 int32 (≈ 73 KB), allocated once in
    `backend_cuda`'s persistent scratch (`cuda_internal.h`, not a contract
    header).
  - The grouping kernels cost an estimated 0.1–0.3 ms.
- **LayerNorm.** Traffic is about 42 MB forward and 126 MB backward
  (≈ 2.1 ms at 80 GB/s) against 7.77 ms measured. The rest is mostly the
  double statistics: about 6 double ops per element in the forward, 5 in
  `dinp`, 4 in the dgamma/dbeta partials, ≈ 3.5 ms at the FP64 rate, plus
  the double warp-shuffle trees per row.
  - Float statistics are ruled out (HANDOFF: double by design; rows with a
    mean near zero would risk the 1e-6 tolerance).
  - What remains: fewer conversions (convert each x to double once and keep
    it in registers across both passes), a single fused read of x per row,
    and fusing `dinp` with the dgamma/dbeta partials so x and dout are read
    once in backward. Estimated 1–3 ms.
- **memsets.** The 16 zeroings per step attributable from `train.cpp` and
  `model_backward` clear about 460 MB (grads 6.8 MB; `d_logits` 327.7 MB;
  d_ln and d_x 8.4 MB; 14 [N, C] buffers per layer, 117 MB). The profile
  counts 18.4 launches per step, so the total is at least that, and the
  memsets run at roughly 58 GB/s or more.
  - The `d_logits` zeroing is ≈ 5.6 ms by its byte share. It exists only
    because `softmax_xent_backward` accumulates into a buffer that nothing
    else writes. Removing it needs an overwrite variant or a fused
    forward-backward of that op: an `ops.h` change through the approval
    process. Zero plus a value is exact in IEEE, so results would be
    identical.
  - The other zeroings are needed by the accumulate convention; at the full
    80 GB/s they would take ≈ 1.7 ms, so at most 0.6 ms is left.
- **Causal-tile attention.** From `bench/attention_cuda.csv` (W-A layer,
  medians): forward 6.461 → 4.390 ms, backward 9.828 → 4.545 ms, so
  ≈ 7.4 ms per layer and ≈ 14.7 ms for L = 2.
  - Those rows were measured at `e1e6186`, before B6.2. Both versions share
    the softmax kernels that B6.2 sped up, so the difference should carry
    over, but that was not measured.
  - Adopting it replaces cuBLAS for those products, against D-B2 ("the model
    keeps the cuBLAS attention"): a team decision, not a B6.2 change.

**Totals (estimates).** Within the B6.2 rules (embedding + LayerNorm +
memsets): ≈ 5–7.5 ms, about 3–4% of the W-A step, i.e. roughly 175–177 ms.
With both decisions above as well: ≈ 25–28 ms, roughly 154–157 ms. None of
these numbers may be quoted as results; each needs the B6.2 procedure
(profile before and after, numerics re-verified, committed CSVs).

## B6.3 (optional): causal-tile attention against cuBLAS full-tile

**What.** `causal::attention_forward/backward`
(`src/ops/attention_causal_cuda.cu`, `include/tslm/attention_causal.h`).
These have the `ops.h` attention semantics and the same masked-softmax
kernels as the model's attention (`src/ops/attention_softmax.cuh`). The
difference is that their five products run on a bespoke batched GEMM that
skips the causal zeros:
- **`OUT_LOWER`** (scores `Q·Kᵀ` and `datt = dY·Vᵀ`): output tiles entirely
  above the diagonal are not computed. With 64×64 tiles at T = 256, 10 of
  the 16 tiles run.
- **`K_LE_ROW`** (`att·V`, `dQ = dpre·K`): a 64-row tile's k loop stops
  after its last row.
- **`K_GE_ROW`** (`dV = attᵀ·dY`, `dK = dpreᵀ·Q`): the k loop starts at the
  tile's first row.

Each product is one launch over all B·NH heads (grid z), where the cuBLAS
version makes one strided-batched call per batch row (B = 32 calls per
product). The model keeps the cuBLAS attention (D-B2); this version is a
comparison for the report, like B2.3.

**Expected effect, not measured.**
- At T = 256 the skipped work is 6/16 of the full-tile arithmetic. 64-row
  tiles still do 1.25× the exact triangle (0.502 of T²).
- Against that saving, the bespoke GEMM is simpler than cuBLAS: 4 × 2 or
  4 × 4 outputs per thread, against B2.3's 8 × 8. Its per-flop speed is
  unknown until measured; B2.3's tiled GEMM ran its forward at 0.66× cuBLAS.
- The scores and `att·V` GEMMs have K or N = hs = 32, so they are dominated
  by reading and writing `att`, which both versions do in full. The
  softmax kernels are shared, so their time is identical in both versions.

**Tests** (CUDA builds only, except `test_attention_bench`):
- **`test_equiv_ops`** adds `causal_attention_forward` (out, att, the
  exact-zero upper triangle) and `causal_attention_backward` (dQ, dK, dV).
  It uses the attention sweep and tolerances (rel-L2 ≤ 1e-5) against the
  serial kernels, with NaN-filled out, att and scratch, and a repeat
  bit-identity check.
- **`tests/test_attention_causal_cuda.cu`:**
  - `Mode::NONE` against a double host reference (all transposes, batched
    strides, padding untouched);
  - each causal mode against `NONE`: `K_*` bit-identical; `OUT_LOWER`
    bit-identical in computed tiles, with skipped tiles untouched;
  - op-level causality (memcmp of out and att rows ≤ t0 after perturbing
    positions > t0);
  - repeat bit-identity;
  - argument checks.
- **`make BACKEND=cuda sanitize`:** stage 4 racechecks this test with no
  kernel excluded (the `kns=gemm` exclusion of stage 3 would skip
  `gemm_tiled_batched_kernel` in `test_equiv_ops`).

**How.** On the GPU machine, from a clean build, interleaving the two
versions so that both see the same clock state (`bench_attention`,
`include/tslm/attention_bench.h`; median of 10 after 3 warmup calls):

```bash
make clean && make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14
for i in 1 2 3; do
  bin/cuda-float/bench_attention --impl causal --out bench/attention_cuda.csv
  bin/cuda-float/bench_attention --out bench/attention_cuda.csv
  bin/cuda-float/bench_attention --impl causal --C 256 --NH 8 --out bench/attention_cuda.csv
  bin/cuda-float/bench_attention --C 256 --NH 8 --out bench/attention_cuda.csv
done
```

- The defaults are one W-A attention layer (B = 32, T = 256, C = 128,
  NH = 4). `--C 256 --NH 8` is a base layer.
- The causal rows have `version=cuda_causal`; the cuBLAS (full-tile) rows
  have `version=cuda`.
- Commit `bench/attention_cuda.csv` and fill in the table from it (the
  median of the three runs).

**Result** (2026-12-03, M2000M machine):
- **Hardware:** Quadro M2000M (sm_50), driver 580.178.04, nvcc 12.9.86;
  host CPU i7-6820HQ.
- **Build:** from scratch at `e1e6186`, clean tree, 0 warnings.
- **Rows:** the 12 rows of `bench/attention_cuda.csv` (3 interleaved runs
  of the 4 commands above; each row is the median of 10 calls after 3
  warmup calls). The table gives the median of the three runs. Every
  spread is within ±1.1%.

| Machine | Shape | Op | Full-tile (cuBLAS) ms | Causal-tile ms | Causal / full-tile speedup | CSV |
|---|---|---|---|---|---|---|
| M2000M, driver 580.178.04 | W-A layer (C=128, NH=4) | forward | 6.461 | 4.390 | **1.47×** | `bench/attention_cuda.csv` |
| M2000M, driver 580.178.04 | W-A layer (C=128, NH=4) | backward | 9.828 | 4.545 | **2.16×** | `bench/attention_cuda.csv` |
| M2000M, driver 580.178.04 | base layer (C=256, NH=8) | forward | 12.000 | 8.704 | **1.38×** | `bench/attention_cuda.csv` |
| M2000M, driver 580.178.04 | base layer (C=256, NH=8) | backward | 16.998 | 8.955 | **1.90×** | `bench/attention_cuda.csv` |

- **Both times include the shared softmax row kernels,** so the GEMM-only
  gain is larger than these ratios. The B6.1 profile puts the softmax
  kernels at 2.9 ms (forward) and 1.4 ms (backward) per W-A layer.
- **The cuBLAS rows agree with B6.1.** That profile puts W-A attention at
  6.48 ms forward and 9.71 ms backward per layer, in the model's step.
- **The backward gain exceeds what the skipped arithmetic explains.**
  - With 64-row tiles the causal GEMMs do 10/16 of the full-tile
    arithmetic, at most 1.6× fewer flops.
  - The backward gain is above that. A likely cause, not measured: one
    launch per product over all B·NH heads (4 per layer backward, 2
    forward) replaces cuBLAS's 4 × B = 128 calls (2 × B = 64 forward).
    The skipped tiles may also save memory traffic.
- **The model is unchanged (D-B2).** Switching the model's attention to
  this version would be a team decision, not part of B6.3.

**Correctness on the GPU** (`make BACKEND=cuda test`, float and
`REAL=double`; 38/38 test programs pass in each):

| Check | Float | Double |
|---|---|---|
| `test_equiv_ops` `causal_attention_forward` out / att (rel-L2, tol 1e-5; 16 cases) | 2.02e-07 / 1.78e-07 | 4.35e-16 / 3.85e-16 |
| `causal_attention_forward` att above the diagonal | exactly 0 | exactly 0 |
| `causal_attention_backward` dQ / dK / dV (rel-L2, tol 1e-5) | 2.72e-07 / 4.62e-07 / 2.71e-07 | 5.09e-16 / 8.64e-16 / 5.06e-16 |
| repeat bit-identical (forward; backward dQ) | yes | yes |

- **`test_attention_causal_cuda`:** 5/5 in both builds.
  - `gemm_none_vs_host`: 64 cases, worst rel-L2 1.831e-07 (float).
  - `modes_match_none`: 72 mode comparisons.
  - `forward_is_causal`, `repeat_is_bit_identical` and
    `bad_arguments_abort` also pass.
- **`make BACKEND=cuda sanitize`:** passed in 540 s.
  - memcheck: 38/38.
  - synccheck and racecheck on `test_equiv_ops`: clean.
  - racecheck with no kernel excluded: 0 hazards on both
    `test_matmul_tiled_cuda` and `test_attention_causal_cuda`.
- **`ptxas -v`** (nvcc 12.9, `src/ops/attention_causal_cuda.cu`, all 32
  instantiations of `gemm_tiled_batched_kernel`):

  | Build | Registers | Shared memory (64 / 32 columns) | Spills |
  |---|---|---|---|
  | float | 39–64 | 8,448 / 6,400 B | 0 |
  | double | 60–120 | 16,896 / 12,800 B | 0 |

## M3.5: token-grouped `embedding_backward` (D-M16)

**Change.** The column-owner `dwte` kernel is replaced (`src/ops/embedding_cuda.cu`, M3.5, ROADMAP_MPI.md).

- **Old kernel.** One thread per column walked all N rows. B6.1 measured 4.48 ms per W-A step on the M2000M: latency-bound, one block on one SM.
- **New kernel.** A bitonic sort of the 64-bit keys `(token << 32) | n` (8,192 keys at W-A: 1 tile launch and 5 merge launches), then one block per sorted row. Only the first row of each token's run of rows does work: it walks its token's rows in increasing n.
- **Numerics.** Still bit-exact vs serial, deterministic, no atomics.
- **Estimate (from B6.2's candidate table, not measured):** about 4 ms per step saved.

**Measurement (B6.2 procedure, on the M2000M).**
- **Before:** the parent commit `3cbf3f4`, with
  `docs/profile/cuda_W-A_nvprof_m35_before.txt` and
  `bench/cuda_pre-m35_W-{A,B}.csv`.
- **After:** the M3.5 commit, with
  `docs/profile/cuda_W-A_nvprof_m35_after.txt` and
  `bench/cuda_post-m35_W-{A,B}.csv`.
- **Same conditions:** both run on the same day, from clean builds, with the
  same CPU governor.
- **Why not compare with B6.2's CSVs:** `bench/cuda_post-b62_*.csv` predate
  later edits to `cuda_common.cuh` and `train.cpp`, so they are not a clean
  "before".

**Results** (2026-12-04, Quadro M2000M, driver 580.178.04, nvcc 12.9.86,
i7-6820HQ on `performance`; clean builds of `3cbf3f4` and `e35e46a`, run
back to back; attention full-tile cuBLAS in both).

Per op, from the nvprof W-A traces (13 steps, per step):

| Op | Before | After |
|---|---|---|
| `embedding_backward` | 4.473 ms (2 launches: `embedding_dwte_kernel` 4.407, `embedding_dwpe_kernel` 0.066) | 0.560 ms (8 launches: `dwte_segment_kernel` 0.407, `embedding_dwpe_kernel` 0.065, `sort_tile_kernel` 0.057, 2 × `merge_tile_kernel` 0.023, 3 × `merge_global_kernel` 0.007) |
| Share of GPU time | 2.5% | 0.3% |

- **Saving:** 3.913 ms per step of GPU time (−87.5% for the op).
- **Attribution:** `scripts/nvprof_ops.awk` now attributes the four new
  kernels to `embedding_backward`. The after file's `git:` line says
  `-dirty` only because of that uncommitted edit; the binary was a clean
  build of `e35e46a`.

Model level, from the committed CSVs. Each value is the median of the three
rows' `median_step_ms`; the `pre-m35-repeat` rows re-ran the before binary
after the after rows (A-B-A):

| Workload | `pre-m35` | `post-m35` | `pre-m35-repeat` | Change (vs each before) | tok/s before → after |
|---|---|---|---|---|---|
| W-A | 174.762 ms | 172.035 ms | 175.695 ms | −2.73 / −3.66 ms (−1.6% / −2.1%) | 46,875 → 47,618 |
| W-B | 453.584 ms | 452.314 ms | 456.130 ms | −1.27 / −3.82 ms (−0.3% / −0.8%) | 18,061 → 18,111 |

- **Drift.** The before binary itself was 0.5–0.6% slower on its repeat. The
  SM clock read 1137 MHz (its maximum) before and after the repeat, and the
  temperature rose from 52 to 64 °C.
- **In the traces,** the unchanged kernels were 0.4–1.4% slower in the
  after run: the matmul GEMMs +0.37 ms and `softmax_xent_forward` +0.39 ms.
  This is why W-A's first comparison (−2.73 ms) is smaller than the op's
  3.91 ms.
- **The change** lies between the two "before" rows: about 3 ms per step on
  both workloads. This is close to D-M16's estimate of about 4 ms, which
  counted the op alone.

## M3.6: causal-tile attention in the model (D-M17)

**Change.** `ATTENTION=causal` is a compile-time option of the CUDA builds
(`Makefile`; `-DTSLM_ATTENTION_CAUSAL`). In that build
`ops::attention_forward/backward` (`src/ops/attention_cuda.cu`) call the B6.3
`causal::attention_*` products: the same masked-softmax kernels, with the
four products on the bespoke batched GEMM that skips the tiles above the
diagonal. The default build (`ATTENTION=cublas`) is unchanged. The binaries
go to `bin/cuda-causal-<real>/` and `bin/mpi-cuda-causal-<real>/`, and
the bench rows have versions `cuda_causal` and `mpi_cuda_causal`.

- **Numerics.** The same tolerances as cuBLAS against serial (rel-L2 ≤ 1e-5,
  B6.3). It is deterministic and uses no atomics. The two modes are not
  bit-identical to each other, so a checkpoint resumed in the other mode
  follows the cross-build rules (`make equiv`), not bit-exactness.
- **Estimate (D-M17, from the B6.3 op rows in `bench/attention_cuda.csv`,
  pre-B6.2 kernels; not measured in the model):** about 14.7 ms per W-A
  step and about 45.4 ms per W-B step.

**Measurement plan (on the M2000M; the B6.2/M3.5 procedure).**
- **Builds:** both modes from one clean commit, built from scratch:
  `rm -rf build/release-cuda-serial-float build/release-cuda-serial-float-causal`.
- **Rows:**
  - `bench/cuda_m36_W-{A,B}.csv`: `ATTENTION=cublas` at the M3.6 commit;
  - `bench/cuda_causal_W-{A,B}.csv`: `ATTENTION=causal`;
  - `bench/cuda_m36-repeat_W-{A,B}.csv`: cublas again, after the causal
    rows (A-B-A, for drift).
- **Conditions:** back to back, with the same CPU governor.
- **Speedup tables:** `scripts/speedup.sh` in each mode against the same
  serial rows. Each table states its mode.
- **Per-op profile:** not available for the causal build.
  `scripts/profile_cuda.sh` refuses it, because `nvprof_ops.awk` identifies
  attention by its cuBLAS launches.

**Results** (2026-12-04, M2000M: Quadro M2000M, driver 580.178.04, nvcc
12.9.86, i7-6820HQ on `performance`).
- **Build:** both modes from scratch at `3b4f7bc`, 0 warnings.
- **Order:** benched back to back, A-B-A: cublas, causal, cublas again.
- **Values:** the median of each file's three `median_step_ms` rows.

| Workload | `cuda_m36` (cublas) | `cuda_causal` | `cuda_m36-repeat` (cublas) | Change | tok/s cublas → causal |
|---|---|---|---|---|---|
| W-A | 171.971 ms | 157.240 ms | 171.826 ms | −14.73 / −14.59 ms (1.09×) | 47,636 → 52,099 |
| W-B | 452.784 ms | 406.166 ms | 452.711 ms | −46.62 / −46.55 ms (1.11×) | 18,093 → 20,169 |

- **Drift:** the two cublas series agree within 0.1%.
- **Against the estimate:** D-M17 estimated 14.7 and 45.4 ms. Peak memory
  is unchanged (1,268.0 / 2,050.4 MB).
- **Speedup over serial** (`scripts/speedup.sh` against
  `bench/serial_i7-6820HQ-performance_W-*`, the like-for-like serial rows
  of B6.4 on the same governor):

  | Workload | cublas | causal |
  |---|---|---|
  | W-A | 21.9× | 23.9× |
  | W-B | 24.3× | 27.0× |

  Serial attention is triangular in both.
- **Accuracy:** one known test failure in the float causal build (golden
  `tiny_untied_x10`), recorded in `docs/DECISIONS.md`, M3.6.
