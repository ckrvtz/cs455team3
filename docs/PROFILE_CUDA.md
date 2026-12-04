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
**"full-tile attention"** until B6.3 (an optional bespoke causal-tile GEMM)
is measured against it. No timing is recorded yet (NOT RUN ON A GPU).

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
- **cuBLAS kernels:** grid z = 1 counts as matmul (`gemm_rm`, unbatched);
  grid z = NH counts as attention (strided-batched over heads). This
  assumes cuBLAS puts the batch in grid z, so the script checks it:
  - expected per step: 27 matmul GEMMs (3 × (4L + 1)) and 384 attention
    GEMMs (6 × B × L);
  - the output prints the result as `attribution check: PASS/FAIL`;
  - on FAIL, the matmul/attention split of the cuBLAS time is not valid,
    but the per-kernel table still is.
- **Each step counts once:** `adamw_step` must launch exactly once per
  step, and the script checks this.
- **The 3 warmup steps are included.** Every step launches the same
  kernels, so they don't change the shares. The one-time parameter upload
  is in the HtoD memcpy row, labelled as such.
- **GPU busy time ÷ unprofiled step time** shows how much of the step the
  GPU is idle (host launch overhead, synchronising scalar copies).

**Commands** (on the GPU machine, from a clean committed tree):

```bash
make clean && make BACKEND=cuda NVCC_CCBIN=/opt/gcc-14/bin/g++-14
scripts/profile_cuda.sh        # a few minutes (estimate); writes docs/profile/cuda_W-A_nvprof.txt
```

Commit the text profile. Then fill in the tables below from it, giving the
machine, driver and commit.

**Result:** NOT RUN ON A GPU yet.

### Share by op family

| Family | ms/step | Share of GPU time |
|---|---|---|
| matmul (cuBLAS GEMMs + bias/dbias kernels) | | |
| attention (batched GEMMs + softmax row kernels) | | |
| softmax_xent | | |
| layernorm | | |
| optimizer (grad norm, clip, AdamW) | | |
| gelu, residual, embedding, loss sum | | |
| memory (memset, memcpy) | | |

### Share by op

| Op | ms/step | Share | Serial share (`docs/PROFILE.md`) |
|---|---|---|---|
| `matmul_backward` | | | 56.9% |
| `matmul_forward` | | | 24.5% |
| `softmax_xent_forward` | | | 6.1% |
| `attention_backward` | | | 4.3% |
| `attention_forward` | | | 2.3% |
| `softmax_xent_backward` | | | 1.6% |
| `gelu_forward` + `gelu_backward` | | | 1.6% |
| `layernorm_forward` + `layernorm_backward` | | | 1.4% |

- The serial shares are of gprof-sampled CPU time (Xeon, `docs/PROFILE.md`).
  The CUDA shares are of GPU kernel time. Both rank where time goes; they
  are not compared as times.
- **Findings and B6.2 candidates:** to be written from the profile. The
  ranking chooses which bespoke kernels B6.2 optimizes.
