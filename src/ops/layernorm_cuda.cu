// layernorm_cuda.cu: LayerNorm forward and backward over the last dimension, CUDA
// (ROADMAP_CUDA.md §5.3; D-B11: one .cu per op family, mirroring layernorm_cpu.cpp).
//
// Shapes (row-major, device pointers): inp, out, dout, dinp [N,C]; gamma, beta,
// dgamma, dbeta [C]; mean, rstd [N]. Math as layernorm_cpu.cpp (eps = 1e-5,
// biased variance):
//   mean = (1/C) sum_c x,  var = (1/C) sum_c (x - mean)^2,  rstd = 1/sqrt(var + eps)
//   out  = (x - mean) rstd gamma + beta
//   with xhat = (x - mean) rstd and g = dout gamma:
//   dinp   += rstd (g - mean_c(g) - xhat mean_c(g xhat))
//   dgamma += sum_n dout xhat,   dbeta += sum_n dout
// Semantics: forward OVERWRITES out, mean and rstd; backward ACCUMULATES into
// dinp, dgamma and dbeta.
//
// layernorm_forward_kernel: one warp per row, 8 rows per 256-thread block,
//   grid-stride over row groups (elementwise-style grid cap). Lane l handles
//   columns l, l+32, l+64, ... (coalesced). Two passes, as serial:
//   1. the row sum in double (per-lane sums in column order, then the fixed
//      shuffle tree warp_reduce_sum, broadcast from lane 0); m = sum / C;
//   2. the centred sum of squares sum (x - m)^2 in double, the same way.
//   mean and rstd are rounded to real_t once; the normalisation uses the
//   rounded values, so backward sees exactly the statistics forward used.
//   Serial sums in plain column order, so the doubles differ in the last
//   bits; after rounding to real_t, mean and rstd almost always agree
//   exactly (HANDOFF: rel-L2 <= 1e-6 for out, mean, rstd).
// layernorm_dinp_kernel: the same warp-per-row shape. sum_g and sum_gx are
//   accumulated in double, as serial; mean_g and mean_gx are rounded to real_t
//   and every lane then updates its columns of dinp.
// dgamma, dbeta: deterministic two-stage column reduction (no atomics):
//   Stage 1 (layernorm_param_partials_kernel): grid (ceil(cols/256), nc),
//     256 threads, nc = column_num_chunks(N) row chunks (cuda_common.cuh).
//     Thread m of block (x, chunk) walks its chunk's rows in order and sums,
//     in double, real_t(dout * xhat) (the same real_t product serial adds)
//     and dout. It writes both partials into the backend's column scratch:
//     dgamma partials in the first half, dbeta partials in the second, so a
//     slab is at most COLUMN_MAX_COLS / 2 = 2048 columns (wider C runs in
//     slabs, one after another).
//   Stage 2 (column_final_kernel, twice): one thread per column adds the nc
//     partials in chunk order, in double, and adds the total to
//     dgamma/dbeta once.
// The order of every sum depends only on (N, C), so results are bit-identical
// across runs and GPUs (D-B3). HANDOFF: dinp, dgamma, dbeta rel-L2 <= 1e-5.
#include "tslm/ops.h"

#include "cuda_common.cuh"

namespace tslm {
namespace ops {

namespace {

constexpr double LN_EPS = 1e-5;
constexpr unsigned LN_ROWS_PER_BLOCK = cuda::ELEMENTWISE_BLOCK / 32;  // one warp per row

// Sum over the warp, the result in every lane (fixed tree, then a broadcast).
__device__ inline double warp_sum_all(double v) { return __shfl_sync(0xffffffffu, cuda::warp_reduce_sum(v), 0); }

unsigned ln_grid(size_t N) {
    const size_t blocks = cuda::ceil_div(N, LN_ROWS_PER_BLOCK);
    return static_cast<unsigned>(blocks < cuda::ELEMENTWISE_MAX_BLOCKS ? blocks : cuda::ELEMENTWISE_MAX_BLOCKS);
}

__global__ void layernorm_forward_kernel(real_t* out, real_t* mean, real_t* rstd, const real_t* inp,
                                         const real_t* gamma, const real_t* beta, size_t N, size_t C) {
    const unsigned lane = threadIdx.x % 32;
    const size_t row_stride = size_t(gridDim.x) * LN_ROWS_PER_BLOCK;
    // n is the same for all 32 lanes of a warp, so the whole warp stays in the
    // loop together (the shuffles need every lane).
    for (size_t n = size_t(blockIdx.x) * LN_ROWS_PER_BLOCK + threadIdx.x / 32; n < N; n += row_stride) {
        const real_t* x = inp + n * C;
        real_t* o = out + n * C;
        double sum = 0.0;
        for (size_t c = lane; c < C; c += 32) sum += static_cast<double>(x[c]);
        const double m = warp_sum_all(sum) / static_cast<double>(C);
        double sq = 0.0;
        for (size_t c = lane; c < C; c += 32) {
            const double d = static_cast<double>(x[c]) - m;
            sq += d * d;
        }
        const double var = warp_sum_all(sq) / static_cast<double>(C);
        const real_t mr = static_cast<real_t>(m);
        const real_t rs = static_cast<real_t>(1.0 / sqrt(var + LN_EPS));
        for (size_t c = lane; c < C; c += 32) o[c] = (x[c] - mr) * rs * gamma[c] + beta[c];
        if (lane == 0) {
            mean[n] = mr;
            rstd[n] = rs;
        }
    }
}

__global__ void layernorm_dinp_kernel(real_t* dinp, const real_t* dout, const real_t* inp, const real_t* gamma,
                                      const real_t* mean, const real_t* rstd, size_t N, size_t C) {
    const unsigned lane = threadIdx.x % 32;
    const size_t row_stride = size_t(gridDim.x) * LN_ROWS_PER_BLOCK;
    const double invC = 1.0 / static_cast<double>(C);
    for (size_t n = size_t(blockIdx.x) * LN_ROWS_PER_BLOCK + threadIdx.x / 32; n < N; n += row_stride) {
        const real_t* x = inp + n * C;
        const real_t* d = dout + n * C;
        real_t* dx = dinp + n * C;
        const real_t mr = mean[n], rs = rstd[n];
        double sum_g = 0.0, sum_gx = 0.0;
        for (size_t c = lane; c < C; c += 32) {
            const real_t xhat = (x[c] - mr) * rs;
            const real_t g = d[c] * gamma[c];
            sum_g += static_cast<double>(g);
            sum_gx += static_cast<double>(g) * static_cast<double>(xhat);
        }
        const real_t mean_g = static_cast<real_t>(warp_sum_all(sum_g) * invC);
        const real_t mean_gx = static_cast<real_t>(warp_sum_all(sum_gx) * invC);
        for (size_t c = lane; c < C; c += 32) {
            const real_t xhat = (x[c] - mr) * rs;
            const real_t g = d[c] * gamma[c];
            dx[c] += rs * (g - mean_g - xhat * mean_gx);
        }
    }
}

// Stage 1 of dgamma/dbeta for columns [col0, col0 + ncols): partials
// [chunk, m] of sum dout*xhat at pg, of sum dout at pb.
__global__ void layernorm_param_partials_kernel(const real_t* dout, const real_t* inp, const real_t* mean,
                                                const real_t* rstd, size_t N, size_t C, size_t col0, size_t ncols,
                                                size_t rows_per_chunk, double* pg, double* pb) {
    const size_t m = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= ncols) return;
    const size_t c = col0 + m;
    const size_t r0 = size_t(blockIdx.y) * rows_per_chunk;
    const size_t r1 = r0 + rows_per_chunk < N ? r0 + rows_per_chunk : N;
    double sg = 0.0, sb = 0.0;
    for (size_t r = r0; r < r1; ++r) {
        const real_t d = dout[r * C + c];
        const real_t xhat = (inp[r * C + c] - mean[r]) * rstd[r];
        const real_t p = d * xhat;
        sg += static_cast<double>(p);
        sb += static_cast<double>(d);
    }
    pg[size_t(blockIdx.y) * ncols + m] = sg;
    pb[size_t(blockIdx.y) * ncols + m] = sb;
}

}  // namespace

void layernorm_forward(real_t* out, real_t* mean, real_t* rstd, const real_t* inp, const real_t* gamma,
                       const real_t* beta, int N, int C) {
    if (N <= 0 || C <= 0) return;
    layernorm_forward_kernel<<<ln_grid(size_t(N)), cuda::ELEMENTWISE_BLOCK>>>(out, mean, rstd, inp, gamma, beta,
                                                                              size_t(N), size_t(C));
    CUDA_LAUNCH_CHECK();
}

void layernorm_backward(real_t* dinp, real_t* dgamma, real_t* dbeta, const real_t* dout, const real_t* inp,
                        const real_t* gamma, const real_t* mean, const real_t* rstd, int N, int C) {
    if (N <= 0 || C <= 0) return;
    const size_t Ns = size_t(N), Cs = size_t(C);
    layernorm_dinp_kernel<<<ln_grid(Ns), cuda::ELEMENTWISE_BLOCK>>>(dinp, dout, inp, gamma, mean, rstd, Ns, Cs);
    CUDA_LAUNCH_CHECK();

    double* scratch = cuda::column_scratch();
    const unsigned nc = cuda::column_num_chunks(Ns);
    const size_t rows_per_chunk = cuda::ceil_div(Ns, nc);
    constexpr size_t SLAB = size_t(cuda::COLUMN_MAX_COLS) / 2;  // two partial sets share the scratch
    for (size_t col0 = 0; col0 < Cs; col0 += SLAB) {
        const size_t ncols = Cs - col0 < SLAB ? Cs - col0 : SLAB;
        double* pg = scratch;
        double* pb = scratch + size_t(nc) * ncols;
        const unsigned col_blocks = static_cast<unsigned>(cuda::ceil_div(ncols, cuda::COLUMN_BLOCK));
        layernorm_param_partials_kernel<<<dim3(col_blocks, nc), cuda::COLUMN_BLOCK>>>(
            dout, inp, mean, rstd, Ns, Cs, col0, ncols, rows_per_chunk, pg, pb);
        CUDA_LAUNCH_CHECK();
        cuda::column_final_kernel<real_t><<<col_blocks, cuda::COLUMN_BLOCK>>>(dgamma, pg, nc, col0, ncols);
        CUDA_LAUNCH_CHECK();
        cuda::column_final_kernel<real_t><<<col_blocks, cuda::COLUMN_BLOCK>>>(dbeta, pb, nc, col0, ncols);
        CUDA_LAUNCH_CHECK();
    }
}

}  // namespace ops
}  // namespace tslm
