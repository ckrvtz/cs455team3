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
// Semantics: attention_forward OVERWRITES out and every element of att;
// attention_backward ACCUMULATES into dqkv.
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
//   3. att[t2] = e * real_t(1/sum) for t2 <= t (the reciprocal once per row
//      in double, then one rounded real_t multiply), and 0 for t2 > t. The
//      upper triangle is overwritten whatever stage 1 left there, so no NaN,
//      Inf or stale value can leak (positions < t are unaffected by token t).
//      Serial divides per element, real_t(double(e) / sum); on the M2000M
//      that double divide made this kernel 2.2x slower (B6.2,
//      docs/PROFILE_CUDA.md).
//   att is within about 1 ulp of serial's (two roundings instead of one, and
//   the order of the double sum); out differs by the GEMM's summation order
//   (HANDOFF: out, att rel-L2 <= 1e-5).
//
// attention_backward (ACCUMULATES into dqkv, same layout as qkv; scratch is
// B*NH*T*T reals of workspace at att's offsets, undefined on return). With
// dY = dout's head slice (leading dimension C, head stride hs), per batch row
// b, each GEMM one strided-batched call over the NH heads:
//   1. datt = dY V^T -> scratch (beta = 0, so scratch is never read first:
//        NaN-filled scratch changes nothing):
//        gemm_rm_strided_batched(false, true, T, T, hs, 1, dY_b, C, hs,
//            V_b, 3C, hs, 0, scr_b, T, T*T, NH)
//      dV += att^T dY:
//        gemm_rm_strided_batched(true, false, T, hs, T, 1, att_b, T, T*T,
//            dY_b, C, hs, 1, dV_b, 3C, hs, NH)
//      (att's upper triangle is exactly 0, so dV(t2) gets only t >= t2.)
//   2. causal_softmax_backward_kernel, in place in scratch, the launch shape
//      of causal_softmax_kernel (one warp per row, 8 rows per block):
//        ds   = real_t(sum_{t2<=t} double(att) * double(datt))   (per-lane
//               sums in t2 order, then the warp_reduce_sum tree, as forward)
//        dpre = att * (datt - ds)  for t2 <= t (real_t, as serial),
//               exactly 0          for t2 > t
//      so the full-tile GEMMs below see exact zeros above the diagonal and
//      the datt values there (computed but meaningless) never propagate.
//   3. dQ += scale dpre K:
//        gemm_rm_strided_batched(false, false, T, hs, T, scale, scr_b, T,
//            T*T, K_b, 3C, hs, 1, dQ_b, 3C, hs, NH)
//      dK += scale dpre^T Q:
//        gemm_rm_strided_batched(true, false, T, hs, T, scale, scr_b, T,
//            T*T, Q_b, 3C, hs, 1, dK_b, 3C, hs, NH)
//   The scale is the GEMMs' alpha (§5.6); serial rounds g = dpre*scale
//   first, one rounding apart. All four GEMMs are full-tile (2x serial's
//   triangular arithmetic).
// Tolerance (HANDOFF): dqkv rel-L2 <= 1e-5 on the Q and V slices (and dK in
// test_equiv_ops). The key-bias gradient (sum over t of dK) is a structural
// zero; model-level tests bound it, they do not compare it relatively.
// Determinism (D-B3): cuBLAS is bit-reproducible on one GPU and stream, and
// every reduction in the row kernels has a fixed order.
//
// ATTENTION=causal (ROADMAP_MPI.md D-M17, M3.6): the build defines
// TSLM_ATTENTION_CAUSAL and ops::attention_forward/backward forward to the
// B6.3 causal-tile implementation (causal::attention_*, attention_causal_cuda.cu:
// the same masked-softmax kernels, the four products on the bespoke batched
// GEMM that skips the tiles above the diagonal). Same arguments, shapes and
// overwrite/accumulate semantics; selected at compile time only (CLAUDE.md
// §4.10). The cuBLAS bodies below are compiled only in the default build.
#include "tslm/ops.h"

#include <cmath>

#include "blas_cuda.cuh"
#include "cuda_common.cuh"
#include "attention_softmax.cuh"

#if defined(TSLM_ATTENTION_CAUSAL)
#include "tslm/attention_causal.h"
#endif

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
        const real_t invS = static_cast<real_t>(1.0 / warp_sum_all(s));
        for (size_t t2 = lane; t2 < T; t2 += 32)
            a[t2] = t2 <= t ? cuda::real_mul_rn(a[t2], invS) : static_cast<real_t>(0);
    }
}

// In place on d (datt in, dpre out), att read-only; same launch shape as
// causal_softmax_kernel.
__global__ void causal_softmax_backward_kernel(real_t* d, const real_t* att, size_t rows, size_t T) {
    const unsigned lane = threadIdx.x % 32;
    const size_t row_stride = size_t(gridDim.x) * ATT_ROWS_PER_BLOCK;
    for (size_t r = size_t(blockIdx.x) * ATT_ROWS_PER_BLOCK + threadIdx.x / 32; r < rows; r += row_stride) {
        real_t* dr = d + r * T;
        const real_t* a = att + r * T;
        const size_t t = r % T;
        double s = 0.0;
        for (size_t t2 = lane; t2 <= t; t2 += 32) s += static_cast<double>(a[t2]) * static_cast<double>(dr[t2]);
        const real_t ds = static_cast<real_t>(warp_sum_all(s));
        for (size_t t2 = lane; t2 < T; t2 += 32) dr[t2] = t2 <= t ? a[t2] * (dr[t2] - ds) : static_cast<real_t>(0);
    }
}

unsigned att_grid(size_t rows) {
    const size_t blocks = cuda::ceil_div(rows, ATT_ROWS_PER_BLOCK);
    return static_cast<unsigned>(blocks < cuda::ELEMENTWISE_MAX_BLOCKS ? blocks : cuda::ELEMENTWISE_MAX_BLOCKS);
}

}  // namespace

// Launchers shared with causal::attention_* (attention_softmax.cuh, B6.3).
namespace detail {

void causal_softmax(real_t* att, size_t rows, size_t T) {
    if (rows == 0) return;
    causal_softmax_kernel<<<att_grid(rows), cuda::ELEMENTWISE_BLOCK>>>(att, rows, T);
    CUDA_LAUNCH_CHECK();
}

void causal_softmax_backward(real_t* d, const real_t* att, size_t rows, size_t T) {
    if (rows == 0) return;
    causal_softmax_backward_kernel<<<att_grid(rows), cuda::ELEMENTWISE_BLOCK>>>(d, att, rows, T);
    CUDA_LAUNCH_CHECK();
}

}  // namespace detail

void attention_forward(real_t* out, real_t* att, const real_t* qkv, int B, int T, int C, int NH) {
#if defined(TSLM_ATTENTION_CAUSAL)
    causal::attention_forward(out, att, qkv, B, T, C, NH);
#else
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
    detail::causal_softmax(att, rows, Ts);

    for (int b = 0; b < B; ++b) {
        const real_t* v = qkv + size_t(b) * Ts * 3 * Cs + 2 * Cs;
        const real_t* att_b = att + size_t(b) * size_t(NH) * Ts * Ts;
        real_t* out_b = out + size_t(b) * Ts * Cs;
        cuda::gemm_rm_strided_batched(false, false, T, hs, T, one, att_b, T, TT, v, C3, hs, zero, out_b, C, hs, NH);
    }
#endif
}

void attention_backward(real_t* dqkv, real_t* scratch, const real_t* dout, const real_t* qkv, const real_t* att, int B,
                        int T, int C, int NH) {
#if defined(TSLM_ATTENTION_CAUSAL)
    causal::attention_backward(dqkv, scratch, dout, qkv, att, B, T, C, NH);
#else
    if (B <= 0 || T <= 0 || C <= 0) return;
    CHECK(NH > 0 && C % NH == 0, "attention_backward: C=%d not divisible by NH=%d", C, NH);
    const int hs = C / NH, C3 = 3 * C;
    const size_t Ts = size_t(T), Cs = size_t(C);
    const long long TT = static_cast<long long>(Ts * Ts);
    const real_t scale = static_cast<real_t>(1.0 / std::sqrt(static_cast<double>(hs)));
    const real_t one = static_cast<real_t>(1), zero = static_cast<real_t>(0);

    // Stage 1: datt = dY V^T into scratch (beta = 0: scratch is never read);
    // dV += att^T dY.
    for (int b = 0; b < B; ++b) {
        const real_t* q = qkv + size_t(b) * Ts * 3 * Cs;
        real_t* dq = dqkv + size_t(b) * Ts * 3 * Cs;
        const real_t* dy = dout + size_t(b) * Ts * Cs;
        const real_t* att_b = att + size_t(b) * size_t(NH) * Ts * Ts;
        real_t* d_b = scratch + size_t(b) * size_t(NH) * Ts * Ts;
        cuda::gemm_rm_strided_batched(false, true, T, T, hs, one, dy, C, hs, q + 2 * Cs, C3, hs, zero, d_b, T, TT, NH);
        cuda::gemm_rm_strided_batched(true, false, T, hs, T, one, att_b, T, TT, dy, C, hs, one, dq + 2 * Cs, C3, hs,
                                      NH);
    }

    // Stage 2: softmax backward in place in scratch, exact zeros above the diagonal.
    const size_t rows = size_t(B) * size_t(NH) * Ts;
    detail::causal_softmax_backward(scratch, att, rows, Ts);

    // Stage 3: dQ += scale dpre K;  dK += scale dpre^T Q.
    for (int b = 0; b < B; ++b) {
        const real_t* q = qkv + size_t(b) * Ts * 3 * Cs;
        real_t* dq = dqkv + size_t(b) * Ts * 3 * Cs;
        const real_t* d_b = scratch + size_t(b) * size_t(NH) * Ts * Ts;
        cuda::gemm_rm_strided_batched(false, false, T, hs, T, scale, d_b, T, TT, q + Cs, C3, hs, one, dq, C3, hs, NH);
        cuda::gemm_rm_strided_batched(true, false, T, hs, T, scale, d_b, T, TT, q, C3, hs, one, dq + Cs, C3, hs, NH);
    }
#endif
}

}  // namespace ops
}  // namespace tslm
