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

**Result.** Pending: NOT RUN ON A GPU yet (B2.2 was written in a container
without one).

| Machine | Op | Median ms | GFLOP/s | % of FP32 peak | CSV |
|---|---|---|---|---|---|
| — | forward | — | — | — | — |
| — | backward | — | — | — | — |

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
