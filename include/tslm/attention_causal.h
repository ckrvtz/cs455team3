// attention_causal.h: causal-tile attention (ROADMAP_CUDA.md B6.3, optional;
// §5.6). A comparison exercise against the cuBLAS full-tile attention of
// src/ops/attention_cuda.cu: the same ops, with the products on a bespoke
// batched GEMM that skips the work above the causal diagonal. The model uses
// it only in ATTENTION=causal builds (ROADMAP_MPI.md D-M17, M3.6), where
// ops::attention_* forward to it (src/ops/attention_cuda.cu); the default
// build's products stay cuBLAS (D-B2). Not a contract header.
//
// CUDA BUILD ONLY: the definitions are in src/ops/attention_causal_cuda.cu,
// which only BACKEND=cuda compiles. Host code that calls these guards the call
// with #if defined(TSLM_BACKEND_CUDA) (src/train/attention_bench.cpp,
// tests/test_equiv_ops.cpp); tests/test_attention_causal_cuda.cu is CUDA-only.
// Pointers are device pointers.
#pragma once

#include <cstddef>

#include "tslm/common.h"

namespace tslm {
namespace causal {

// Which work of a square causal problem the GEMM may skip. The caller
// guarantees the zeros each mode relies on; see gemm_batched.
enum class Mode {
    NONE,       // the full product
    OUT_LOWER,  // M == N: output tiles entirely above the diagonal (c > r for
                // every element) are neither computed nor written
    K_LE_ROW,   // K == M: op(A)[r,k] == 0 for k > r (a lower-triangular left
                // operand, e.g. att or dpre); the k loop of a tile stops after
                // its last row
    K_GE_ROW,   // K == M: op(A)[r,k] == 0 for k < r (an upper-triangular left
                // operand, e.g. att^T); the k loop of a tile starts at its
                // first row (rounded down to the k-step)
};

// Batched row-major C_z[M,N] = alpha * op(A_z)[M,K] op(B_z)[K,N] + beta * C_z
// for z = b * nh + h, b < nb, h < nh, where X_z = X + b * sx_b + h * sx_h
// (strides in elements). Argument rules as cuda::gemm_rm (blas_cuda.cuh):
// op(X) = X^T when trans_x; lda/ldb/ldc are row-major leading dimensions;
// beta = 0 never reads C; K = 0 gives beta * C. Every element computed is
// one accumulator summed by FMA in ascending k (deterministic, D-B3), and the
// terms a mode skips are exact zeros, so K_LE_ROW and K_GE_ROW give exactly
// the bits of NONE; OUT_LOWER leaves the skipped tiles of C untouched.
void gemm_batched(bool trans_a, bool trans_b, Mode mode, int M, int N, int K, real_t alpha, const real_t* A, int lda,
                  size_t sa_b, size_t sa_h, const real_t* B, int ldb, size_t sb_b, size_t sb_h, real_t beta, real_t* C,
                  int ldc, size_t sc_b, size_t sc_h, int nb, int nh);

// ops::attention_forward / attention_backward (include/tslm/ops.h, same
// arguments and overwrite/accumulate semantics, same masked-softmax kernels)
// with the products on gemm_batched: one launch per product over all B * NH
// heads, causal tiles skipped (src/ops/attention_causal_cuda.cu).
void attention_forward(real_t* out, real_t* att, const real_t* qkv, int B, int T, int C, int NH);
void attention_backward(real_t* dqkv, real_t* scratch, const real_t* dout, const real_t* qkv, const real_t* att, int B,
                        int T, int C, int NH);

}  // namespace causal
}  // namespace tslm
