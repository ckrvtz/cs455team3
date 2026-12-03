// matmul_tiled.h: the bespoke tiled GEMM of ROADMAP_CUDA.md B2.3, a comparison
// exercise against cuBLAS. NOT used by the model (D-B2: the model's matrix
// products are cuBLAS). Not a contract header.
//
// CUDA BUILD ONLY: the definitions are in src/ops/matmul_tiled_cuda.cu, which
// only BACKEND=cuda compiles. Host code that calls these guards the call with
// #if defined(TSLM_BACKEND_CUDA) (apps/bench_matmul via matmul_bench.cpp,
// tests/test_equiv_ops.cpp); tests/test_matmul_tiled_cuda.cu is CUDA-only.
// Pointers are device pointers.
#pragma once

#include "tslm/common.h"

namespace tslm {
namespace tiled {

// Row-major C[M,N] = alpha * op(A)[M,K] op(B)[K,N] + beta * C (+ bias[n] when
// bias != nullptr), with exactly the argument rules of cuda::gemm_rm in
// src/ops/blas_cuda.cuh (op(X) = X^T when trans_x; lda/ldb/ldc row-major
// leading dimensions; beta = 0 never reads C; K = 0 gives beta * C).
void gemm_rm(bool trans_a, bool trans_b, int M, int N, int K, real_t alpha, const real_t* A, int lda,
             const real_t* B, int ldb, real_t beta, real_t* C, int ldc, const real_t* bias);

// ops::matmul_forward / matmul_backward (include/tslm/ops.h, same arguments
// and overwrite/accumulate semantics) with the three products on gemm_rm
// above instead of cuBLAS. Forward adds the bias in the GEMM epilogue;
// backward's dbias is the same deterministic column sum as ops::matmul_backward.
void matmul_forward(real_t* out, const real_t* inp, const real_t* W, const real_t* bias, int N, int C, int OC);
void matmul_backward(real_t* dinp, real_t* dW, real_t* dbias, const real_t* dout, const real_t* inp, const real_t* W,
                     int N, int C, int OC);

}  // namespace tiled
}  // namespace tslm
