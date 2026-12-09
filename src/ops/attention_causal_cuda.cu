// attention_causal_cuda.cu: causal-tile attention (ROADMAP_CUDA.md B6.3,
// optional; §5.6). A comparison exercise against the cuBLAS full-tile
// attention of attention_cuda.cu, for the report. The model uses it only in
// ATTENTION=causal builds (ROADMAP_MPI.md D-M17, M3.6), where ops::attention_*
// forward here; the default build's products stay cuBLAS (D-B2). Declared in
// include/tslm/attention_causal.h.
//
// The cuBLAS version computes every product over full T x T tiles, about 2x
// the triangular arithmetic of serial attention (attention_cpu.cpp). Here the
// products run on gemm_batched, a bespoke batched GEMM that knows which part
// of a causal problem is zero and skips it (Mode, in the header):
//   OUT_LOWER  scores S = Q K^T and datt = dY V^T: an output tile entirely
//              above the diagonal is not computed (the block returns at once);
//              the masked-softmax kernels never read those entries and write
//              exact 0 over them (attention_softmax.cuh), so nothing stale
//              survives. 64 x 64 tiles: (n + 1) n / 2 of n^2 tiles run,
//              10 of 16 at T = 256.
//   K_LE_ROW   out = att V and dQ = dpre K: att and dpre are exactly 0 above
//              the diagonal, so the row tile [row0, row0 + 64) needs only
//              k < row0 + 64.
//   K_GE_ROW   dV = att^T dY and dK = dpre^T Q: op(A) = att^T is 0 for k < r,
//              so the row tile needs only k >= row0.
// At T = 256 the K_* modes do 10/16 of the full k range on average, the same
// fraction as OUT_LOWER's tiles; the triangle is T(T+1)/2 / T^2 = 0.502, so
// 64-row tiles keep a 1.25x overhead over exact triangular work.
//
// gemm_tiled_batched_kernel<A_KFAST, B_KFAST, MODE, BN>
//   Launch: grid (ceil(N/BN), ceil(M/64), nb * nh), 256 threads; block z is
//   head h = z % nh of batch row b = z / nh, and computes one 64 x BN tile of
//   C_z. BN = 32 when N <= 32 (the T x hs products of every preset, hs = 32),
//   otherwise 64. One launch covers all B * NH heads (the cuBLAS version makes
//   one strided-batched call per batch row b).
//   Tiling: k in steps of BK = 16. Each step stages op(A)[64 x 16] and
//   op(B)[16 x BN] in shared memory, k-major (tile[k][row]); rows are padded
//   by 2 elements, which makes the k-fast stores bank-conflict free.
//   Global loads: 64*16 = 1024 A elements (4 per thread) and BN*16 B elements
//   (BN/16 per thread) per step. A "k-fast" operand (A not transposed, B
//   transposed) is read as consecutive k of one row per thread; an "m-fast"
//   one as consecutive rows/columns at one k (a warp reads two 64- or
//   32-element runs). Out-of-range elements load as 0 (no read).
//   Register blocking: thread (ty, tx) = (t/16, t%16) owns rows ty + 16 i
//   (i < 4) and columns tx + 16 j (j < BN/16): per k, 4 + BN/16 shared reads
//   (the A reads are warp broadcasts, the B reads 16 consecutive elements),
//   4 * BN/16 FMAs.
//   Reduction order: every C element is one register accumulator, updated by
//   an FMA per k in ascending k over the mode's range. No atomics (D-B3). The
//   terms a K_* mode skips are exact zeros (fma(0, b, acc) = acc for finite
//   b), so the values equal those of Mode::NONE (bit for bit, except that an
//   exactly zero sum may differ in sign: test_attention_causal_cuda).
//   Epilogue: v = alpha * acc, plus beta * C only when beta != 0 (C is not
//   read otherwise); bounds-checked stores.
//   Occupancy (sm_50): (64 + 2 + BN + 2) * 16 reals of shared memory per
//   block (8.4 KB float at BN = 64); 4 * BN/16 accumulators per thread.
//
// causal::attention_forward (as ops::attention_forward; scale = 1/sqrt(hs),
// qkv row stride 3C, Q/K/V at column offsets 0, C, 2C, head h at + h*hs; att
// head (b, h) at (b*NH + h) T^2):
//   1. att = scale Q K^T   gemm_batched(N, T, OUT_LOWER, T, T, hs, scale, Q, 3C,
//                          T*3C, hs,  K, 3C, T*3C, hs,  0, att, T, NH*T^2, T^2)
//   2. detail::causal_softmax (the kernel ops::attention_forward uses)
//   3. out = att V         gemm_batched(N, N, K_LE_ROW, T, hs, T, 1, att, ...,
//                          V, 3C, ...,  0, out, C, T*C, hs)
// causal::attention_backward (ACCUMULATES into dqkv; scratch as ops::):
//   1. datt = dY V^T  (OUT_LOWER, beta 0, into scratch)
//      dV += att^T dY (K_GE_ROW, beta 1)
//   2. detail::causal_softmax_backward (dpre in scratch, exact 0 above the
//      diagonal, including the tiles step 1 skipped)
//   3. dQ += scale dpre K   (K_LE_ROW, alpha = scale, beta 1)
//      dK += scale dpre^T Q (K_GE_ROW, alpha = scale, beta 1)
// The same products, alphas and betas as attention_cuda.cu, so semantics are
// identical; only the summation order inside each dot product differs.
// HANDOFF tolerance (test_equiv_ops): out, att, dqkv slices rel-L2 <= 1e-5.
#include "tslm/attention_causal.h"

#include <cmath>

#include "attention_softmax.cuh"
#include "blas_cuda.cuh"
#include "cuda_common.cuh"

namespace tslm {
namespace causal {

namespace {

constexpr int BM = 64, BK = 16, PAD = 2;
constexpr int TILE_THREADS = 256;  // 16 x 16
static_assert(BM * BK == 4 * TILE_THREADS, "each thread loads 4 A elements per step");

__device__ inline real_t real_fma(real_t a, real_t b, real_t c) {
    if constexpr (REAL_IS_DOUBLE) return fma(a, b, c);
    else return fmaf(a, b, c);
}

struct Args {
    int M, N, K, nh;
    real_t alpha, beta;
    const real_t* A;
    int lda;
    size_t sa_b, sa_h;
    const real_t* B;
    int ldb;
    size_t sb_b, sb_h;
    real_t* C;
    int ldc;
    size_t sc_b, sc_h;
};

// One operand's ROWS x BK slab into registers (L = ROWS*BK/256 per thread):
// element (r, k), r in [r0, r0 + ROWS), k in [k0, k0 + BK); rows >= nrows or
// k >= K load as 0.  KFAST: src[r * ld + k];  !KFAST: src[k * ld + r].
template <bool KFAST, int ROWS>
__device__ inline void load_slab(const real_t* __restrict__ src, int ld, int nrows, int K, int r0, int k0,
                                 real_t (&v)[ROWS * BK / TILE_THREADS]) {
    constexpr int L = ROWS * BK / TILE_THREADS;
    const int t = threadIdx.x;
    if (KFAST) {
        const int r = r0 + t / (BK / L), k = k0 + (t % (BK / L)) * L;
        for (int j = 0; j < L; ++j)
            v[j] = (r < nrows && k + j < K) ? src[size_t(r) * size_t(ld) + size_t(k + j)] : real_t(0);
    } else {
        const int k = k0 + t / (ROWS / L), r = r0 + (t % (ROWS / L)) * L;
        for (int j = 0; j < L; ++j)
            v[j] = (k < K && r + j < nrows) ? src[size_t(k) * size_t(ld) + size_t(r + j)] : real_t(0);
    }
}

// The registers of load_slab into the k-major shared tile[k][r].
template <bool KFAST, int ROWS>
__device__ inline void store_slab(real_t (*tile)[ROWS + PAD], const real_t (&v)[ROWS * BK / TILE_THREADS]) {
    constexpr int L = ROWS * BK / TILE_THREADS;
    const int t = threadIdx.x;
    if (KFAST) {
        const int r = t / (BK / L), k = (t % (BK / L)) * L;
        for (int j = 0; j < L; ++j) tile[k + j][r] = v[j];
    } else {
        const int k = t / (ROWS / L), r = (t % (ROWS / L)) * L;
        for (int j = 0; j < L; ++j) tile[k][r + j] = v[j];
    }
}

template <bool A_KFAST, bool B_KFAST, Mode MODE, int BN>
__global__ void __launch_bounds__(TILE_THREADS) gemm_tiled_batched_kernel(Args g) {
    constexpr int NB = BN / 16, LB = BN * BK / TILE_THREADS;
    __shared__ real_t As[BK][BM + PAD];
    __shared__ real_t Bs[BK][BN + PAD];
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    // Whole tile above the diagonal: every column > every row. The whole
    // block returns before any barrier.
    if (MODE == Mode::OUT_LOWER && col0 > row0 + BM - 1) return;

    const size_t b = blockIdx.z / unsigned(g.nh), h = blockIdx.z % unsigned(g.nh);
    const real_t* A = g.A + b * g.sa_b + h * g.sa_h;
    const real_t* B = g.B + b * g.sb_b + h * g.sb_h;
    real_t* C = g.C + b * g.sc_b + h * g.sc_h;

    // k range of this row tile (row0 is a multiple of BK).
    int kbeg = 0, kend = g.K;
    if (MODE == Mode::K_LE_ROW) kend = row0 + BM < g.K ? row0 + BM : g.K;
    if (MODE == Mode::K_GE_ROW) kbeg = row0 < g.K ? row0 : g.K;

    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    real_t acc[4][NB];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = real_t(0);

    real_t ra[4], rb[LB];
    if (kbeg < kend) {
        load_slab<A_KFAST, BM>(A, g.lda, g.M, kend, row0, kbeg, ra);
        load_slab<B_KFAST, BN>(B, g.ldb, g.N, kend, col0, kbeg, rb);
    }
    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        store_slab<A_KFAST, BM>(As, ra);
        store_slab<B_KFAST, BN>(Bs, rb);
        __syncthreads();
        if (k0 + BK < kend) {  // prefetch the next step into registers
            load_slab<A_KFAST, BM>(A, g.lda, g.M, kend, row0, k0 + BK, ra);
            load_slab<B_KFAST, BN>(B, g.ldb, g.N, kend, col0, k0 + BK, rb);
        }
        for (int kk = 0; kk < BK; ++kk) {
            real_t a[4], bv[NB];
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty + 16 * i];
            for (int j = 0; j < NB; ++j) bv[j] = Bs[kk][tx + 16 * j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < NB; ++j) acc[i][j] = real_fma(a[i], bv[j], acc[i][j]);
        }
        __syncthreads();  // the tiles are overwritten by the next step
    }

    for (int i = 0; i < 4; ++i) {
        const int r = row0 + ty + 16 * i;
        if (r >= g.M) continue;
        real_t* crow = C + size_t(r) * size_t(g.ldc);
        for (int j = 0; j < NB; ++j) {
            const int c = col0 + tx + 16 * j;
            if (c >= g.N) continue;
            real_t v = g.alpha * acc[i][j];
            if (g.beta != real_t(0)) v += g.beta * crow[c];
            crow[c] = v;
        }
    }
}

template <Mode MODE, int BN>
void launch(bool trans_a, bool trans_b, dim3 grid, const Args& g) {
    // op(A) is k-fast when A is not transposed; op(B) when B is transposed.
    if (!trans_a && trans_b) gemm_tiled_batched_kernel<true, true, MODE, BN><<<grid, TILE_THREADS>>>(g);
    else if (!trans_a && !trans_b) gemm_tiled_batched_kernel<true, false, MODE, BN><<<grid, TILE_THREADS>>>(g);
    else if (trans_a && !trans_b) gemm_tiled_batched_kernel<false, false, MODE, BN><<<grid, TILE_THREADS>>>(g);
    else gemm_tiled_batched_kernel<false, true, MODE, BN><<<grid, TILE_THREADS>>>(g);
    CUDA_LAUNCH_CHECK();
}

template <int BN>
void launch_mode(bool trans_a, bool trans_b, Mode mode, const Args& g, int batch) {
    const size_t gx = cuda::ceil_div(size_t(g.N), BN), gy = cuda::ceil_div(size_t(g.M), BM);
    CHECK(gy <= 65535, "causal::gemm_batched: M=%d needs %zu row blocks (> 65535)", g.M, gy);
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(batch));
    switch (mode) {
        case Mode::NONE: return launch<Mode::NONE, BN>(trans_a, trans_b, grid, g);
        case Mode::OUT_LOWER: return launch<Mode::OUT_LOWER, BN>(trans_a, trans_b, grid, g);
        case Mode::K_LE_ROW: return launch<Mode::K_LE_ROW, BN>(trans_a, trans_b, grid, g);
        case Mode::K_GE_ROW: return launch<Mode::K_GE_ROW, BN>(trans_a, trans_b, grid, g);
    }
}

}  // namespace

void gemm_batched(bool trans_a, bool trans_b, Mode mode, int M, int N, int K, real_t alpha, const real_t* A, int lda,
                  size_t sa_b, size_t sa_h, const real_t* B, int ldb, size_t sb_b, size_t sb_h, real_t beta, real_t* C,
                  int ldc, size_t sc_b, size_t sc_h, int nb, int nh) {
    cuda::check_gemm_rm_args(trans_a, trans_b, M, N, K, lda, ldb, ldc);
    CHECK(nb >= 0 && nh >= 0, "causal::gemm_batched: nb=%d nh=%d must be >= 0", nb, nh);
    CHECK(mode != Mode::OUT_LOWER || M == N, "causal::gemm_batched: OUT_LOWER needs M == N (M=%d N=%d)", M, N);
    CHECK((mode != Mode::K_LE_ROW && mode != Mode::K_GE_ROW) || K == M,
          "causal::gemm_batched: K_LE_ROW/K_GE_ROW need K == M (M=%d K=%d)", M, K);
    if (M == 0 || N == 0 || nb == 0 || nh == 0) return;
    const long long batch = static_cast<long long>(nb) * nh;
    CHECK(batch <= 65535, "causal::gemm_batched: nb*nh=%lld heads (> 65535)", batch);
    const Args g{M, N, K, nh, alpha, beta, A, lda, sa_b, sa_h, B, ldb, sb_b, sb_h, C, ldc, sc_b, sc_h};
    if (N <= 32) launch_mode<32>(trans_a, trans_b, mode, g, int(batch));
    else launch_mode<64>(trans_a, trans_b, mode, g, int(batch));
}

void attention_forward(real_t* out, real_t* att, const real_t* qkv, int B, int T, int C, int NH) {
    if (B <= 0 || T <= 0 || C <= 0) return;
    CHECK(NH > 0 && C % NH == 0, "causal::attention_forward: C=%d not divisible by NH=%d", C, NH);
    const int hs = C / NH, C3 = 3 * C;
    const size_t Ts = size_t(T), Cs = size_t(C), TT = Ts * Ts, row = Ts * 3 * Cs;
    const real_t scale = static_cast<real_t>(1.0 / std::sqrt(static_cast<double>(hs)));
    const real_t one = static_cast<real_t>(1), zero = static_cast<real_t>(0);
    const real_t *q = qkv, *k = qkv + Cs, *v = qkv + 2 * Cs;

    gemm_batched(false, true, Mode::OUT_LOWER, T, T, hs, scale, q, C3, row, size_t(hs), k, C3, row, size_t(hs), zero,
                 att, T, size_t(NH) * TT, TT, B, NH);
    ops::detail::causal_softmax(att, size_t(B) * size_t(NH) * Ts, Ts);
    gemm_batched(false, false, Mode::K_LE_ROW, T, hs, T, one, att, T, size_t(NH) * TT, TT, v, C3, row, size_t(hs),
                 zero, out, C, Ts * Cs, size_t(hs), B, NH);
}

void attention_backward(real_t* dqkv, real_t* scratch, const real_t* dout, const real_t* qkv, const real_t* att, int B,
                        int T, int C, int NH) {
    if (B <= 0 || T <= 0 || C <= 0) return;
    CHECK(NH > 0 && C % NH == 0, "causal::attention_backward: C=%d not divisible by NH=%d", C, NH);
    const int hs = C / NH, C3 = 3 * C;
    const size_t Ts = size_t(T), Cs = size_t(C), TT = Ts * Ts, row = Ts * 3 * Cs, NTT = size_t(NH) * TT;
    const size_t hss = size_t(hs), drow = Ts * Cs;
    const real_t scale = static_cast<real_t>(1.0 / std::sqrt(static_cast<double>(hs)));
    const real_t one = static_cast<real_t>(1), zero = static_cast<real_t>(0);
    const real_t *q = qkv, *k = qkv + Cs, *v = qkv + 2 * Cs;
    real_t *dq = dqkv, *dk = dqkv + Cs, *dv = dqkv + 2 * Cs;

    // Stage 1: datt = dY V^T into scratch (lower tiles only; beta = 0, so
    // scratch is never read); dV += att^T dY.
    gemm_batched(false, true, Mode::OUT_LOWER, T, T, hs, one, dout, C, drow, hss, v, C3, row, hss, zero, scratch, T,
                 NTT, TT, B, NH);
    gemm_batched(true, false, Mode::K_GE_ROW, T, hs, T, one, att, T, NTT, TT, dout, C, drow, hss, one, dv, C3, row, hss,
                 B, NH);
    // Stage 2: dpre in place, exact zeros above the diagonal.
    ops::detail::causal_softmax_backward(scratch, att, size_t(B) * size_t(NH) * Ts, Ts);
    // Stage 3: dQ += scale dpre K;  dK += scale dpre^T Q.
    gemm_batched(false, false, Mode::K_LE_ROW, T, hs, T, scale, scratch, T, NTT, TT, k, C3, row, hss, one, dq, C3, row,
                 hss, B, NH);
    gemm_batched(true, false, Mode::K_GE_ROW, T, hs, T, scale, scratch, T, NTT, TT, q, C3, row, hss, one, dk, C3, row,
                 hss, B, NH);
}

}  // namespace causal
}  // namespace tslm
