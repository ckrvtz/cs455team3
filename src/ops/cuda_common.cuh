// cuda_common.cuh: device-side helpers shared by the src/ops/*_cuda.cu files
// (ROADMAP_CUDA.md §4.1, §4.3; D-B11). Kernel-internal: never included by
// ops.h or by host .cpp code.
//
// B0.2 provides the launch check, ceil_div and the not-implemented abort used
// by the per-family stubs; B1.1 adds the element-wise launch shape and the
// real_t math overloads; B1.2 the fixed-order warp/block reductions and the
// two-pass reduction to a host double (sum_reduce, sumsq_reduce); B2.2 the
// two-stage deterministic column sum (dbias).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "../backend/cuda_internal.h"
#include "tslm/common.h"

namespace tslm {
namespace cuda {

// Check a kernel launch: always the launch error; in MODE=debug
// (TSLM_CUDA_DEBUG_SYNC, set by the Makefile) also synchronise, so an
// asynchronous fault is reported at the op that caused it.
#if defined(TSLM_CUDA_DEBUG_SYNC)
#define CUDA_LAUNCH_CHECK()                       \
    do {                                          \
        CUDA_CHECK(cudaGetLastError());           \
        CUDA_CHECK(cudaDeviceSynchronize());      \
    } while (0)
#else
#define CUDA_LAUNCH_CHECK() CUDA_CHECK(cudaGetLastError())
#endif

// Number of blocks of `block` threads covering n items (n > 0).
inline size_t ceil_div(size_t n, size_t block) { return (n + block - 1) / block; }

// Launch shape of the element-wise (grid-stride) kernels: 256 threads per
// block, one block per 256 elements, at most ELEMENTWISE_MAX_BLOCKS blocks.
// The cap only bounds the grid; 4096 x 256 = 1M threads is far more than any
// target GPU keeps resident (the M2000M: 5 SMs x 2048 threads), so larger n
// is covered by the grid-stride loop with no loss of occupancy. n > 0.
constexpr unsigned ELEMENTWISE_BLOCK = 256;
constexpr size_t ELEMENTWISE_MAX_BLOCKS = 4096;
inline unsigned elementwise_grid(size_t n) {
    const size_t blocks = ceil_div(n, ELEMENTWISE_BLOCK);
    return static_cast<unsigned>(blocks < ELEMENTWISE_MAX_BLOCKS ? blocks : ELEMENTWISE_MAX_BLOCKS);
}

// real_t overloads of CUDA's math library (D-B4: the accurate functions, never
// the __expf-style intrinsics; the build has no --use_fast_math).
__device__ inline float real_exp(float x) { return expf(x); }
__device__ inline double real_exp(double x) { return exp(x); }
__device__ inline float real_sqrt(float x) { return sqrtf(x); }  // IEEE correctly rounded (-prec-sqrt=true)
__device__ inline double real_sqrt(double x) { return sqrt(x); }
// IEEE round-to-nearest multiply that nvcc never contracts into an FMA with a
// following add (CUDA Math API: __fmul_rn / __dmul_rn). Not an approximate
// fast-math intrinsic: the product is correctly rounded, exactly as serial
// (g++ -std=c++17 does not contract). Used where a test or serial match needs
// the product rounded on its own (softmax_xent_backward, B3.2).
__device__ inline float real_mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ inline double real_mul_rn(double a, double b) { return __dmul_rn(a, b); }

// Abort for an ops:: entry point whose CUDA kernel is not written yet. Every
// stub calls it, so a CUDA binary stops loudly at the first unimplemented op
// (CLAUDE.md §10: no stub behind a passing test). Removed with the last stub.
[[noreturn]] inline void not_implemented(const char* file, int line, const char* op, const char* task) {
    ::tslm::check_fail(file, line, "implemented", "not implemented: %s (CUDA build; ROADMAP_CUDA.md task %s)", op,
                       task);
}
#define TSLM_CUDA_NOT_IMPLEMENTED(op, task) ::tslm::cuda::not_implemented(__FILE__, __LINE__, op, task)


// ---- deterministic two-pass reduction to a host double (B1.2, §5.1) ----------
//
// reduce_to_host<SQUARE>(x, n) returns sum_i f(x[i]) as a double, with
// f(v) = v (sum_reduce) or v*v (sumsq_reduce), every term converted to double
// before it is squared or added.
//
// Pass 1 (reduce_partials_kernel): nb = reduce_num_blocks(n) blocks of
//   REDUCE_BLOCK = 256 threads. Block b owns the contiguous chunk
//   [b*chunk, min((b+1)*chunk, n)), chunk = ceil(n / nb). Thread t adds the
//   chunk's elements t, t+256, t+512, ... in that order into a double
//   (coalesced loads); then block_reduce_sum combines the 256 thread sums by
//   a fixed tree (warp shuffle-down 16, 8, 4, 2, 1 inside each warp, then
//   warp 0 does the same over the 8 warp sums) and thread 0 writes partial b
//   to reduce_scratch()[b].
// Pass 2 (reduce_final_kernel): one thread adds partials 0..nb-1 in index
//   order and writes the total to reduce_scratch()[REDUCE_MAX_BLOCKS].
// The host then copies that one double back (the 8-byte cudaMemcpy that is
// the documented exception in ROADMAP_CUDA §4.3; it also orders the host
// after the reduction).
//
// Determinism (D-B3): no atomics; nb, chunk and every combination order are
// functions of n only (not of the GPU or its SM count), so the result is
// bit-identical across runs and across GPUs. It differs from serial's
// index-order sum only by double rounding, rel ~1e-15 for these sizes
// (HANDOFF: rel <= 1e-12). nb: one block per REDUCE_MIN_CHUNK elements,
// at most REDUCE_MAX_BLOCKS (1024), so small inputs use few blocks and the
// sequential pass 2 is at most 1024 adds. n == 0 returns 0 with no launch.
// The scratch (cuda_internal.h) is created once by backend_cuda; nothing is
// allocated here.
constexpr unsigned REDUCE_BLOCK = 256;
constexpr size_t REDUCE_MIN_CHUNK = 4096;

inline unsigned reduce_num_blocks(size_t n) {
    const size_t nb = ceil_div(n, REDUCE_MIN_CHUNK);
    return static_cast<unsigned>(nb < size_t(REDUCE_MAX_BLOCKS) ? nb : size_t(REDUCE_MAX_BLOCKS));
}

// Sum of v over the 32 lanes of a full warp, fixed shuffle-down tree; the
// result is in lane 0.
__device__ inline double warp_reduce_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

// Sum of v over a block of REDUCE_BLOCK threads, fixed order (each warp by
// warp_reduce_sum, then warp 0 over the warp sums in warp order). The result
// is valid in thread 0 only. Every thread of the block must call it.
__device__ inline double block_reduce_sum(double v) {
    constexpr unsigned NWARPS = REDUCE_BLOCK / 32;
    __shared__ double warp_sums[NWARPS];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_reduce_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    double r = 0.0;
    if (warp == 0) {
        r = lane < NWARPS ? warp_sums[lane] : 0.0;
        r = warp_reduce_sum(r);
    }
    return r;
}

template <bool SQUARE>
__global__ void reduce_partials_kernel(const real_t* x, size_t n, size_t chunk, double* partials) {
    const size_t begin = size_t(blockIdx.x) * chunk;
    const size_t end = begin + chunk < n ? begin + chunk : n;
    double s = 0.0;
    for (size_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const double v = static_cast<double>(x[i]);
        s += SQUARE ? v * v : v;
    }
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) partials[blockIdx.x] = s;
}

// A template (instantiated for double only) so that every .cu including this
// header may define it, like the templated pass-1 kernel.
template <typename Acc>
__global__ void reduce_final_kernel(const Acc* partials, unsigned nb, Acc* result) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    Acc s = 0;
    for (unsigned b = 0; b < nb; ++b) s += partials[b];
    *result = s;
}

template <bool SQUARE>
double reduce_to_host(const real_t* x, size_t n) {
    if (n == 0) return 0.0;
    double* scratch = reduce_scratch();
    const unsigned nb = reduce_num_blocks(n);
    const size_t chunk = ceil_div(n, nb);
    reduce_partials_kernel<SQUARE><<<nb, REDUCE_BLOCK>>>(x, n, chunk, scratch);
    CUDA_LAUNCH_CHECK();
    reduce_final_kernel<double><<<1, 1>>>(scratch, nb, scratch + REDUCE_MAX_BLOCKS);
    CUDA_LAUNCH_CHECK();
    double result = 0.0;
    CUDA_CHECK(cudaMemcpy(&result, scratch + REDUCE_MAX_BLOCKS, sizeof(double), cudaMemcpyDeviceToHost));
    return result;
}


// ---- deterministic two-stage column sum (B2.2, §5.3/§5.4) -------------------
//
// column_sum_accumulate(dst, src, N, M): dst[m] += sum_n src[n*M + m] for a
// row-major src [N,M], m = 0..M-1 (dbias = column sums of dout; LayerNorm's
// dgamma/dbeta use the same two stages). ACCUMULATES into dst.
//
// Rows are split into nc = column_num_chunks(N) chunks of rows_per_chunk =
// ceil(N / nc) consecutive rows (nc = ceil(N / 128), at most
// COLUMN_MAX_CHUNKS = 64). Columns are processed in slabs of at most
// COLUMN_MAX_COLS = 4096 (one slab for every preset), slab after slab.
//   Stage 1 (column_partials_kernel): grid (ceil(cols/256), nc), 256 threads;
//     thread m of block (x, chunk) adds rows r0..r1-1 of column m in row
//     order, in double, and writes partial[chunk, m] to column_scratch().
//     The 32 threads of a warp read 32 consecutive columns of one row
//     (coalesced).
//   Stage 2 (column_final_kernel): one thread per column (256 per block)
//     adds the nc partials in chunk order, in double, then adds the total to
//     dst once: dst[m] = real_t(double(dst[m]) + total).
// No atomics; nc, rows_per_chunk and every summation order depend only on
// (N, M), so the result is bit-identical across runs and GPUs (D-B3). The
// sums are in double, so the result is the exact column sum up to the final
// rounding; it differs from serial (which adds in real_t, in row order,
// directly into dst) by serial's own rounding (HANDOFF dbias: rel-L2 <= 1e-5).
constexpr unsigned COLUMN_BLOCK = 256;
constexpr size_t COLUMN_MIN_ROWS = 128;

inline unsigned column_num_chunks(size_t N) {
    const size_t nc = ceil_div(N, COLUMN_MIN_ROWS);
    return static_cast<unsigned>(nc < size_t(COLUMN_MAX_CHUNKS) ? nc : size_t(COLUMN_MAX_CHUNKS));
}

template <typename T>
__global__ void column_partials_kernel(const T* src, size_t N, size_t M, size_t col0, size_t ncols,
                                       size_t rows_per_chunk, double* partials) {
    const size_t m = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= ncols) return;
    const size_t r0 = size_t(blockIdx.y) * rows_per_chunk;
    const size_t r1 = r0 + rows_per_chunk < N ? r0 + rows_per_chunk : N;
    double acc = 0.0;
    for (size_t r = r0; r < r1; ++r) acc += static_cast<double>(src[r * M + col0 + m]);
    partials[size_t(blockIdx.y) * ncols + m] = acc;
}

template <typename T>
__global__ void column_final_kernel(T* dst, const double* partials, unsigned nc, size_t col0, size_t ncols) {
    const size_t m = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= ncols) return;
    double acc = 0.0;
    for (unsigned c = 0; c < nc; ++c) acc += partials[size_t(c) * ncols + m];
    dst[col0 + m] = static_cast<T>(static_cast<double>(dst[col0 + m]) + acc);
}

inline void column_sum_accumulate(real_t* dst, const real_t* src, size_t N, size_t M) {
    if (N == 0 || M == 0) return;
    double* partials = column_scratch();
    const unsigned nc = column_num_chunks(N);
    const size_t rows_per_chunk = ceil_div(N, nc);
    for (size_t col0 = 0; col0 < M; col0 += COLUMN_MAX_COLS) {
        const size_t ncols = M - col0 < size_t(COLUMN_MAX_COLS) ? M - col0 : size_t(COLUMN_MAX_COLS);
        const unsigned col_blocks = static_cast<unsigned>(ceil_div(ncols, COLUMN_BLOCK));
        column_partials_kernel<real_t><<<dim3(col_blocks, nc), COLUMN_BLOCK>>>(src, N, M, col0, ncols,
                                                                               rows_per_chunk, partials);
        CUDA_LAUNCH_CHECK();
        column_final_kernel<real_t><<<col_blocks, COLUMN_BLOCK>>>(dst, partials, nc, col0, ncols);
        CUDA_LAUNCH_CHECK();
    }
}

}  // namespace cuda
}  // namespace tslm
