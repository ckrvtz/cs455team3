// matmul_tiled_cuda.cu: a bespoke tiled GEMM and matmul ops on it
// (ROADMAP_CUDA.md B2.3, optional). A comparison exercise against cuBLAS for
// the report; NOT used by the model (D-B2), which calls ops::matmul_* in
// matmul_cuda.cu. Declared in include/tslm/matmul_tiled.h.
//
// gemm_rm: row-major C[M,N] = alpha op(A)[M,K] op(B)[K,N] + beta C (+ bias[n]),
// the argument rules of cuda::gemm_rm (blas_cuda.cuh), checked by the same
// check_gemm_rm_args. No column-major mapping: the kernel indexes the
// row-major operands directly.
//
// gemm_tiled_kernel<A_KFAST, B_KFAST>
//   Launch: grid (ceil(N/128), ceil(M/128)), 256 threads; one block computes
//   one 128 x 128 tile of C.
//   Tiling: the K dimension is walked in steps of BK = 8. Each step stages
//   op(A)[128 x 8] and op(B)[8 x 128] in shared memory, both stored k-major
//   (tile[k][row]) so the inner product reads contiguous rows/columns. Rows
//   are padded by 4 elements (132): the k-fast loads then store without bank
//   conflicts, and 16-byte vector reads stay aligned.
//   Global loads: 1024 elements per operand and step, 4 per thread. An
//   operand is "k-fast" when consecutive k are adjacent in memory (A not
//   transposed, or B transposed): thread t reads 4 consecutive k of row t/2.
//   Otherwise ("m-fast") thread t reads 4 consecutive rows/columns at k = t/32,
//   so a warp reads 128 contiguous elements. Out-of-range elements load as 0
//   (no read). The next step's loads are issued into registers before the
//   current step's arithmetic (register prefetch), hiding global latency
//   without a second shared-memory buffer.
//   Register blocking: thread (ty, tx) = (t/16, t%16) owns an 8 x 8 block of
//   C: rows {ty*4 + i, 64 + ty*4 + i} and columns {tx*4 + j, 64 + tx*4 + j},
//   i, j < 4. Splitting each 8 into two groups of 4, 64 apart, lets a
//   half-warp's 16-byte shared-memory reads cover 64 contiguous elements
//   (conflict-free). Per k: 8 + 8 values from shared memory (4 vector reads),
//   64 FMAs.
//   Reduction order: every C element is one register accumulator, updated by
//   an FMA per k in ascending k (k = 0, 1, ..., K-1). No atomics; the result
//   depends only on the inputs (D-B3), bit-identical from run to run.
//   Epilogue: v = alpha * acc; v += beta * C only when beta != 0 (C is not
//   read otherwise); v += bias[n] when bias != nullptr; bounds-checked
//   stores. A warp writes 64 contiguous elements of a C row per group.
//   Occupancy (sm_50): 2 x 8 x 132 reals of shared memory per block
//   (8.4 KB float, 16.9 KB double); registers are the limit (64 accumulators).
//
// matmul_forward:  gemm_rm(false, true, N, OC, C, 1, inp, C, W, C, 0, out, OC, bias)
// matmul_backward: gemm_rm(false, false, N, C, OC, 1, dout, OC, W, C, 1, dinp, C)
//                  gemm_rm(true, false, OC, C, N, 1, dout, OC, inp, C, 1, dW, C)
//                  dbias: cuda::column_sum_accumulate (as matmul_cuda.cu)
// The same products and beta as the cuBLAS path (matmul_cuda.cu), so the
// semantics are identical; only the summation order inside each dot product
// differs (sequential FMA over k here). HANDOFF tolerance: rel-L2 <= 1e-5.
#include "tslm/matmul_tiled.h"

#include "blas_cuda.cuh"
#include "cuda_common.cuh"

namespace tslm {
namespace tiled {

namespace {

constexpr int BM = 128, BN = 128, BK = 8, PAD = 4;
constexpr int TILE_THREADS = 256;
static_assert(BM == BN && BM * BK == 4 * TILE_THREADS, "each thread loads 4 elements per operand and step");

// One function per helper for this build's real_t (an unused overload for the
// other type would be a "declared but never referenced" warning).
__device__ inline real_t real_fma(real_t a, real_t b, real_t c) {
    if constexpr (REAL_IS_DOUBLE) return fma(a, b, c);
    else return fmaf(a, b, c);
}

// Four consecutive shared-memory elements as one (float4) or two (double2)
// 16-byte reads; p is 16-byte aligned (rows are 132 elements, offsets are
// multiples of 4).
__device__ inline void lds4(const real_t* p, real_t* o) {
    if constexpr (REAL_IS_DOUBLE) {
        const double2 a = *reinterpret_cast<const double2*>(p), b = *reinterpret_cast<const double2*>(p + 2);
        o[0] = a.x, o[1] = a.y, o[2] = b.x, o[3] = b.y;
    } else {
        const float4 v = *reinterpret_cast<const float4*>(p);
        o[0] = v.x, o[1] = v.y, o[2] = v.z, o[3] = v.w;
    }
}

// One operand's 128 x 8 slab for this step into registers: element (r, k)
// with r in [r0, r0 + 128), k in [k0, k0 + 8); rows >= nrows or k >= K are 0.
//   KFAST:  element at src[r * ld + k];   !KFAST: element at src[k * ld + r].
template <bool KFAST>
__device__ inline void load_slab(const real_t* __restrict__ src, int ld, int nrows, int K, int r0, int k0,
                                 real_t (&v)[4]) {
    const int t = threadIdx.x;
    if (KFAST) {
        const int r = r0 + (t >> 1), k = k0 + (t & 1) * 4;
        for (int j = 0; j < 4; ++j)
            v[j] = (r < nrows && k + j < K) ? src[size_t(r) * size_t(ld) + size_t(k + j)] : real_t(0);
    } else {
        const int k = k0 + (t >> 5), r = r0 + (t & 31) * 4;
        for (int j = 0; j < 4; ++j)
            v[j] = (k < K && r + j < nrows) ? src[size_t(k) * size_t(ld) + size_t(r + j)] : real_t(0);
    }
}

// The registers of load_slab into the k-major shared tile[k][r].
template <bool KFAST>
__device__ inline void store_slab(real_t (*tile)[BM + PAD], const real_t (&v)[4]) {
    const int t = threadIdx.x;
    if (KFAST) {
        const int r = t >> 1, k = (t & 1) * 4;
        for (int j = 0; j < 4; ++j) tile[k + j][r] = v[j];
    } else {
        const int k = t >> 5, r = (t & 31) * 4;
        for (int j = 0; j < 4; ++j) tile[k][r + j] = v[j];
    }
}

template <bool A_KFAST, bool B_KFAST>
__global__ void __launch_bounds__(TILE_THREADS)
    gemm_tiled_kernel(int M, int N, int K, real_t alpha, const real_t* __restrict__ A, int lda,
                      const real_t* __restrict__ B, int ldb, real_t beta, real_t* C, int ldc,
                      const real_t* __restrict__ bias) {
    __shared__ __align__(16) real_t As[BK][BM + PAD];
    __shared__ __align__(16) real_t Bs[BK][BN + PAD];
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;

    real_t acc[8][8];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) acc[i][j] = real_t(0);

    real_t ra[4], rb[4];
    load_slab<A_KFAST>(A, lda, M, K, row0, 0, ra);
    load_slab<B_KFAST>(B, ldb, N, K, col0, 0, rb);
    for (int k0 = 0; k0 < K; k0 += BK) {
        store_slab<A_KFAST>(As, ra);
        store_slab<B_KFAST>(Bs, rb);
        __syncthreads();
        if (k0 + BK < K) {  // prefetch the next step while this one computes
            load_slab<A_KFAST>(A, lda, M, K, row0, k0 + BK, ra);
            load_slab<B_KFAST>(B, ldb, N, K, col0, k0 + BK, rb);
        }
        for (int kk = 0; kk < BK; ++kk) {
            real_t a[8], b[8];
            lds4(&As[kk][ty * 4], a);
            lds4(&As[kk][64 + ty * 4], a + 4);
            lds4(&Bs[kk][tx * 4], b);
            lds4(&Bs[kk][64 + tx * 4], b + 4);
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j) acc[i][j] = real_fma(a[i], b[j], acc[i][j]);
        }
        __syncthreads();  // the tiles are overwritten by the next step
    }

    for (int i = 0; i < 8; ++i) {
        const int r = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (r >= M) continue;
        real_t* crow = C + size_t(r) * size_t(ldc);
        for (int j = 0; j < 8; ++j) {
            const int c = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
            if (c >= N) continue;
            real_t v = alpha * acc[i][j];
            if (beta != real_t(0)) v += beta * crow[c];
            if (bias != nullptr) v += bias[c];
            crow[c] = v;
        }
    }
}

}  // namespace

void gemm_rm(bool trans_a, bool trans_b, int M, int N, int K, real_t alpha, const real_t* A, int lda,
             const real_t* B, int ldb, real_t beta, real_t* C, int ldc, const real_t* bias) {
    cuda::check_gemm_rm_args(trans_a, trans_b, M, N, K, lda, ldb, ldc);
    if (M == 0 || N == 0) return;
    const size_t gx = cuda::ceil_div(size_t(N), BN), gy = cuda::ceil_div(size_t(M), BM);
    CHECK(gy <= 65535, "tiled::gemm_rm: M=%d needs %zu row blocks (> 65535)", M, gy);
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    // op(A) is k-fast when A is not transposed; op(B) when B is transposed.
    if (!trans_a && trans_b)
        gemm_tiled_kernel<true, true><<<grid, TILE_THREADS>>>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, bias);
    else if (!trans_a && !trans_b)
        gemm_tiled_kernel<true, false><<<grid, TILE_THREADS>>>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, bias);
    else if (trans_a && !trans_b)
        gemm_tiled_kernel<false, false><<<grid, TILE_THREADS>>>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, bias);
    else
        gemm_tiled_kernel<false, true><<<grid, TILE_THREADS>>>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, bias);
    CUDA_LAUNCH_CHECK();
}

void matmul_forward(real_t* out, const real_t* inp, const real_t* W, const real_t* bias, int N, int C, int OC) {
    gemm_rm(false, true, N, OC, C, real_t(1), inp, C, W, C, real_t(0), out, OC, bias);
}

void matmul_backward(real_t* dinp, real_t* dW, real_t* dbias, const real_t* dout, const real_t* inp, const real_t* W,
                     int N, int C, int OC) {
    gemm_rm(false, false, N, C, OC, real_t(1), dout, OC, W, C, real_t(1), dinp, C, nullptr);
    gemm_rm(true, false, OC, C, N, real_t(1), dout, OC, inp, C, real_t(1), dW, C, nullptr);
    if (dbias != nullptr) cuda::column_sum_accumulate(dbias, dout, size_t(N), size_t(OC));
}

}  // namespace tiled
}  // namespace tslm
