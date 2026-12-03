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
