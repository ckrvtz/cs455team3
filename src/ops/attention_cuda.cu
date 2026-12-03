// attention_cuda.cu: causal multi-head attention, CUDA
// (ROADMAP_CUDA.md §5.6, D-B5; D-B11: one .cu per op family, mirroring attention_cpu.cpp;
// D-B2: the two products on cuBLAS, the masked softmax written for this project).
//
// Shapes (row-major, device pointers): qkv [B,T,3C] (Q | K | V thirds; head h
// at [h*hs, (h+1)*hs) inside each third, hs = C/NH), att [B,NH,T,T], out [B,T,C].
// Math as attention_cpu.cpp, for each (b, h) and query position t:
//   s[t2]   = Q_h(t) . K_h(t2) * scale,  scale = real_t(1/sqrt(hs))
//   att[t2] = exp(s[t2] - max_{t2'<=t} s) / sum_{t2'<=t} exp(...)   for t2 <= t
//   att[t2] = 0 exactly                                             for t2 > t
//   out[t, h*hs + i] = sum_{t2} att[t2] * V_h(t2)[i]
// Semantics: attention_forward OVERWRITES out and every element of att.
//
// attention_forward, three stages (§5.6):
//   1. Scores, one cuBLAS strided-batched GEMM per batch row b over the NH
//      heads (head batch stride hs inside a qkv row; att batch stride T*T):
//        gemm_rm_strided_batched(false, true, M=T, N=T, K=hs, alpha=scale,
//            Q_b, lda=3C, hs,  K_b, ldb=3C, hs,  beta=0, att_b, ldc=T, T*T, NH)
//        -> cublasXgemmStridedBatched(T, N, m=T, n=T, k=hs, K_b ld=3C,
//           Q_b ld=3C, att_b ld=T) (blas_cuda.cuh has the mapping).
//      The FULL T x T tile is computed (about 2x serial's triangular work);
//      benchmark notes must say "full-tile attention" (docs/PROFILE.md).
//      beta = 0, so att is never read before it is written.
//   2. causal_softmax_kernel, in place on att (below).
//   3. out = att V, one strided-batched GEMM per b:
//        gemm_rm_strided_batched(false, false, M=T, N=hs, K=T, 1,
//            att_b, lda=T, T*T,  V_b, ldb=3C, hs,  0, out_b, ldc=C, hs, NH)
//      The masked entries are exact zeros, so they add exactly nothing
//      (0 * v = 0 and acc + 0 = acc, FMA or not): out[t] depends on
//      positions <= t only (op-level causality, test_attention memcmp-style).
//   B calls per GEMM stage (B = 32 for the presets) is the §5.6 design; a
//   pointer-array batched call over (b, h) is an optional later optimization.
//
// causal_softmax_kernel: one warp per att row (B*NH*T rows), 8 rows per
//   256-thread block, grid-stride over row groups (at most
//   ELEMENTWISE_MAX_BLOCKS blocks). Row r is query position t = r % T. Lane l
//   handles t2 = l, l+32, ... (coalesced). Arithmetic as serial:
//   1. m = max_{t2<=t} s[t2] in real_t: per-lane max, then a shuffle-xor
//      butterfly (max is exact, so the order does not matter);
//   2. e = exp(s - m) (real_t subtraction, CUDA expf/exp), stored in place;
//      the sum of e in double: per-lane sums in t2 order, then the fixed
//      shuffle tree warp_reduce_sum, broadcast from lane 0;
//   3. att[t2] = real_t(double(e) / sum) for t2 <= t, and 0 for t2 > t. The
//      upper triangle is overwritten whatever stage 1 left there, so no NaN,
//      Inf or stale value can leak (positions < t are unaffected by token t).
//   Only the order of the double sum differs from serial (rel ~1e-16), so att
//   matches serial up to expf's last bit; out differs by the GEMM's
//   summation order (HANDOFF: out, att rel-L2 <= 1e-5).
// Determinism (D-B3): cuBLAS is bit-reproducible on one GPU and stream, and
// every reduction in the row kernel has a fixed order.
#include "tslm/ops.h"

#include <cmath>

#include "blas_cuda.cuh"
#include "cuda_common.cuh"

namespace tslm {
namespace ops {

namespace {

constexpr unsigned ATT_ROWS_PER_BLOCK = cuda::ELEMENTWISE_BLOCK / 32;  // one warp per row

__device__ inline real_t warp_max_all(real_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        const real_t o = __shfl_xor_sync(0xffffffffu, v, off);
        v = o > v ? o : v;
    }
    return v;
}

__device__ inline double warp_sum_all(double v) { return __shfl_sync(0xffffffffu, cuda::warp_reduce_sum(v), 0); }

__global__ void causal_softmax_kernel(real_t* att, size_t rows, size_t T) {
    const unsigned lane = threadIdx.x % 32;
    const size_t row_stride = size_t(gridDim.x) * ATT_ROWS_PER_BLOCK;
    // r is the same for all 32 lanes of a warp, so the whole warp stays in
    // the loop together (the shuffles need every lane).
    for (size_t r = size_t(blockIdx.x) * ATT_ROWS_PER_BLOCK + threadIdx.x / 32; r < rows; r += row_stride) {
        real_t* a = att + r * T;
        const size_t t = r % T;
        real_t m = a[0];  // t2 = 0 is always causal
        for (size_t t2 = lane; t2 <= t; t2 += 32) m = a[t2] > m ? a[t2] : m;
        m = warp_max_all(m);
        double s = 0.0;
        for (size_t t2 = lane; t2 <= t; t2 += 32) {
            const real_t e = cuda::real_exp(a[t2] - m);
            a[t2] = e;
            s += static_cast<double>(e);
        }
        const double S = warp_sum_all(s);
        for (size_t t2 = lane; t2 < T; t2 += 32)
            a[t2] = t2 <= t ? static_cast<real_t>(static_cast<double>(a[t2]) / S) : static_cast<real_t>(0);
    }
}

unsigned att_grid(size_t rows) {
    const size_t blocks = cuda::ceil_div(rows, ATT_ROWS_PER_BLOCK);
    return static_cast<unsigned>(blocks < cuda::ELEMENTWISE_MAX_BLOCKS ? blocks : cuda::ELEMENTWISE_MAX_BLOCKS);
}

}  // namespace

void attention_forward(real_t* out, real_t* att, const real_t* qkv, int B, int T, int C, int NH) {
    if (B <= 0 || T <= 0 || C <= 0) return;
    CHECK(NH > 0 && C % NH == 0, "attention_forward: C=%d not divisible by NH=%d", C, NH);
    const int hs = C / NH, C3 = 3 * C;
    const size_t Ts = size_t(T), Cs = size_t(C);
    const long long TT = static_cast<long long>(Ts * Ts);
    const real_t scale = static_cast<real_t>(1.0 / std::sqrt(static_cast<double>(hs)));
    const real_t one = static_cast<real_t>(1), zero = static_cast<real_t>(0);

    for (int b = 0; b < B; ++b) {
        const real_t* q = qkv + size_t(b) * Ts * 3 * Cs;
        real_t* att_b = att + size_t(b) * size_t(NH) * Ts * Ts;
        cuda::gemm_rm_strided_batched(false, true, T, T, hs, scale, q, C3, hs, q + Cs, C3, hs, zero, att_b, T, TT, NH);
    }

    const size_t rows = size_t(B) * size_t(NH) * Ts;
    causal_softmax_kernel<<<att_grid(rows), cuda::ELEMENTWISE_BLOCK>>>(att, rows, Ts);
    CUDA_LAUNCH_CHECK();

    for (int b = 0; b < B; ++b) {
        const real_t* v = qkv + size_t(b) * Ts * 3 * Cs + 2 * Cs;
        const real_t* att_b = att + size_t(b) * size_t(NH) * Ts * Ts;
        real_t* out_b = out + size_t(b) * Ts * Cs;
        cuda::gemm_rm_strided_batched(false, false, T, hs, T, one, att_b, T, TT, v, C3, hs, zero, out_b, C, hs, NH);
    }
}

void attention_backward(real_t*, real_t*, const real_t*, const real_t*, const real_t*, int, int, int, int) {
    TSLM_CUDA_NOT_IMPLEMENTED("attention_backward", "B4.2");
}

}  // namespace ops
}  // namespace tslm
