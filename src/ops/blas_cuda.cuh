// blas_cuda.cuh: row-major GEMM wrappers over cuBLAS (ROADMAP_CUDA.md §5.4;
// D-B2: cuBLAS only for the matrix products). Kernel-internal: included only
// by src/ops/*_cuda.cu (matmul, attention) and tests/test_blas_cuda.cu, never
// by ops.h or host .cpp library code. Host-only functions (no device code).
//
//   gemm_rm(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)
//       C[M,N] = alpha * op(A)[M,K] * op(B)[K,N] + beta * C[M,N]
//   gemm_rm_strided_batched(..., stride_a, stride_b, stride_c, batch)
//       the same for batch matrices: A_i = A + i*stride_a, B_i = B + i*stride_b,
//       C_i = C + i*stride_c (element strides), i = 0..batch-1.
//
// Everything is ROW-MAJOR, as in ops.h: element (r, c) of a matrix X with
// leading dimension ldx is X[r*ldx + c]. op(X) = X, or X^T when trans_x.
// Stored shapes: A is [M,K] (lda >= K), or [K,M] when trans_a (lda >= M);
// B is [K,N] (ldb >= N), or [N,K] when trans_b (ldb >= K); C is [M,N]
// (ldc >= N). beta = 0 overwrites C (C is not read, so it may hold garbage
// or NaN); beta = 1 accumulates (the ops.h backward convention).
//
// Row-major -> column-major mapping. cuBLAS is column-major: a row-major
// [r,c] matrix with leading dimension ld is, to cuBLAS, its transpose, a
// column-major [c,r] matrix with the same ld. The row-major product
// C = op(A) op(B) is therefore computed as the column-major product
//   C^T[N,M] = op(B)^T[N,K] * op(A)^T[K,M]
// i.e. the operands are swapped and keep their own transpose flags:
//   cublasXgemm(handle, op_b, op_a, m = N, n = M, k = K,
//               alpha, B, ldb, A, lda, beta, C, ldc)
// (op_x = CUBLAS_OP_T when trans_x, else CUBLAS_OP_N). For the ops.h
// products this gives exactly the §5.4 table, e.g. matmul_forward
// out[N,OC] = inp[N,C] W[OC,C]^T is gemm_rm(false, true, N, OC, C, 1, inp, C,
// W, C, 0, out, OC) -> cublasSgemm(T, N, OC, N, C, W, C, inp, C, out, OC).
//
// Precision and determinism (D-B2, D-B3, D-B4): real_t = float calls
// cublasSgemm[StridedBatched], real_t = double cublasDgemm[...]; the choice is
// made at compile time by overloads. The handle (cuda_internal.h) is created
// once by backend_cuda with CUBLAS_DEFAULT_MATH (no TF32; sm_50 has none
// anyway), the default stream and host pointer mode (alpha/beta are host
// scalars). cuBLAS documents bit-identical results from run to run for the
// same toolkit, GPU architecture and SM count on one stream, which is the
// D-B3 requirement (same GPU => same bits).
// Arguments are checked on the host (CHECK) before the call, so a shape or
// leading-dimension mistake aborts with the values instead of a bare cuBLAS
// status; an empty product (M == 0 or N == 0 or batch == 0) calls nothing,
// and K == 0 gives C = beta * C (cuBLAS semantics).
#pragma once

#include <cublas_v2.h>

#include "../backend/cuda_internal.h"
#include "tslm/common.h"

namespace tslm {
namespace cuda {

// ---- S/D selection (compile time)
inline void cublas_gemm(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, float alpha, const float* A,
                        int lda, const float* B, int ldb, float beta, float* C, int ldc) {
    CUBLAS_CHECK(cublasSgemm(cublas_handle(), ta, tb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc));
}
inline void cublas_gemm(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, double alpha,
                        const double* A, int lda, const double* B, int ldb, double beta, double* C, int ldc) {
    CUBLAS_CHECK(cublasDgemm(cublas_handle(), ta, tb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc));
}
inline void cublas_gemm_strided_batched(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, float alpha,
                                        const float* A, int lda, long long sa, const float* B, int ldb, long long sb,
                                        float beta, float* C, int ldc, long long sc, int batch) {
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle(), ta, tb, m, n, k, &alpha, A, lda, sa, B, ldb, sb, &beta, C,
                                           ldc, sc, batch));
}
inline void cublas_gemm_strided_batched(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                        double alpha, const double* A, int lda, long long sa, const double* B, int ldb,
                                        long long sb, double beta, double* C, int ldc, long long sc, int batch) {
    CUBLAS_CHECK(cublasDgemmStridedBatched(cublas_handle(), ta, tb, m, n, k, &alpha, A, lda, sa, B, ldb, sb, &beta, C,
                                           ldc, sc, batch));
}

inline cublasOperation_t cublas_op(bool trans) { return trans ? CUBLAS_OP_T : CUBLAS_OP_N; }

// Host-side argument check shared by both wrappers (row-major rules above).
inline void check_gemm_rm_args(bool trans_a, bool trans_b, int M, int N, int K, int lda, int ldb, int ldc) {
    CHECK(M >= 0 && N >= 0 && K >= 0, "gemm_rm: negative shape M=%d N=%d K=%d", M, N, K);
    const int min_lda = trans_a ? M : K, min_ldb = trans_b ? K : N;
    CHECK(lda >= (min_lda > 1 ? min_lda : 1), "gemm_rm: lda=%d < %d (trans_a=%d, M=%d, K=%d)", lda, min_lda,
          int(trans_a), M, K);
    CHECK(ldb >= (min_ldb > 1 ? min_ldb : 1), "gemm_rm: ldb=%d < %d (trans_b=%d, K=%d, N=%d)", ldb, min_ldb,
          int(trans_b), K, N);
    CHECK(ldc >= (N > 1 ? N : 1), "gemm_rm: ldc=%d < N=%d", ldc, N);
}

// ---- row-major wrappers
inline void gemm_rm(bool trans_a, bool trans_b, int M, int N, int K, real_t alpha, const real_t* A, int lda,
                    const real_t* B, int ldb, real_t beta, real_t* C, int ldc) {
    check_gemm_rm_args(trans_a, trans_b, M, N, K, lda, ldb, ldc);
    if (M == 0 || N == 0) return;
    cublas_gemm(cublas_op(trans_b), cublas_op(trans_a), N, M, K, alpha, B, ldb, A, lda, beta, C, ldc);
}

inline void gemm_rm_strided_batched(bool trans_a, bool trans_b, int M, int N, int K, real_t alpha, const real_t* A,
                                    int lda, long long stride_a, const real_t* B, int ldb, long long stride_b,
                                    real_t beta, real_t* C, int ldc, long long stride_c, int batch) {
    check_gemm_rm_args(trans_a, trans_b, M, N, K, lda, ldb, ldc);
    CHECK(batch >= 0 && stride_a >= 0 && stride_b >= 0 && stride_c >= 0,
          "gemm_rm_strided_batched: batch=%d strides %lld %lld %lld must be >= 0", batch, stride_a, stride_b,
          stride_c);
    if (M == 0 || N == 0 || batch == 0) return;
    cublas_gemm_strided_batched(cublas_op(trans_b), cublas_op(trans_a), N, M, K, alpha, B, ldb, stride_b, A, lda,
                                stride_a, beta, C, ldc, stride_c, batch);
}

}  // namespace cuda
}  // namespace tslm
