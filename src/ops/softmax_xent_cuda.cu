// softmax_xent_cuda.cu: softmax + cross-entropy forward and backward, and sum_reduce, CUDA
// (ROADMAP_CUDA.md §5.5, §5.1; D-B11: one .cu per op family, mirroring softmax_xent_cpu.cpp).
//
// Shapes (row-major, device pointers): logits, probs, dlogits [N,V]; targets
// [N] int32 in [0,V) (checked on the host by the DataLoader); losses [N].
// Math as softmax_xent_cpu.cpp, per row n with m = max_v logits[n,v]:
//   e[v] = exp(logits[n,v] - m)              (real_t subtraction, CUDA expf/exp)
//   S    = sum_v e[v]                         (in double)
//   probs[n,v] = real_t(double(e[v]) / S)    (serial; CUDA: e[v] * real_t(1/S), below)
//   losses[n]  = real_t(log(S) - (double(logits[n,t]) - double(m)))   (log-sum-exp)
// Semantics: forward OVERWRITES probs and losses; backward ACCUMULATES:
//   dlogits[n,v] += probs[n,v] * (1/N)  for v != t,  (probs[n,t] - 1) * (1/N) for v = t
// (the gradient of the MEAN loss; 1/N is rounded to real_t once, as serial).
//
// softmax_xent_forward_kernel: one block of 256 threads per row (grid-stride
//   over rows, at most ELEMENTWISE_MAX_BLOCKS blocks). Thread j handles
//   v = j, j+256, ... (coalesced).
//   Pass 1: row max, per-thread then block_reduce_max (exact in any order).
//   Pass 2: e[v] = exp(l[v] - m) summed per thread in double, then combined
//     by block_reduce_sum's fixed tree (cuda_common.cuh). e is not stored.
//   Pass 3: probs[v] = e[v] * invS, with e recomputed (expf is
//     deterministic, so it equals pass 2's value) and invS = real_t(1/S)
//     computed once per row in double; one rounded real_t multiply
//     (real_mul_rn); thread 0 writes the loss.
//   Why (B6.2, docs/PROFILE_CUDA.md): serial's per-element double divide
//   cost 21.5 ms of this kernel's 45.5 ms per W-A step on the M2000M
//   (sm_50 runs double at 1/32 of the float rate); the reciprocal and the
//   recompute bring it to 19.1 ms.
//   Numerics: losses use S exactly as serial (only the order of the double
//   sum differs, rel ~1e-16). probs = real_t(1/S) * e is within about 1 ulp
//   of serial's real_t(e/S) (two roundings instead of one), far inside
//   HANDOFF's probs rel-L2 <= 1e-6; losses rel <= 1e-6 per element.
// softmax_xent_backward_kernel: one thread per element, grid-stride over
//   n*V + v (256 threads per block, elementwise_grid). The product is
//   real_mul_rn (never contracted into an FMA with the +=), so each update
//   is exactly serial's: one rounded multiply, one rounded add. Two calls
//   then give exactly twice one call from zero (test_softmax_xent_backward).
// sum_reduce: cuda::reduce_to_host<false> (B1.2).
#include "tslm/ops.h"

#include "cuda_common.cuh"

namespace tslm {
namespace ops {

namespace {

// Max over a block of ELEMENTWISE_BLOCK threads, returned to every thread.
// Max is exact, so the combination order does not matter.
__device__ inline real_t block_reduce_max(real_t v) {
    __shared__ real_t warp_max[cuda::ELEMENTWISE_BLOCK / 32];
    __shared__ real_t result;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int off = 16; off > 0; off >>= 1) {
        const real_t o = __shfl_down_sync(0xffffffffu, v, off);
        v = o > v ? o : v;
    }
    if (lane == 0) warp_max[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        real_t m = warp_max[0];
        for (unsigned w = 1; w < cuda::ELEMENTWISE_BLOCK / 32; ++w) m = warp_max[w] > m ? warp_max[w] : m;
        result = m;
    }
    __syncthreads();
    return result;
}

__global__ void softmax_xent_forward_kernel(real_t* probs, real_t* losses, const real_t* logits,
                                            const int32_t* targets, size_t N, size_t V) {
    __shared__ double S_shared;
    for (size_t n = blockIdx.x; n < N; n += gridDim.x) {
        const real_t* l = logits + n * V;
        real_t* p = probs + n * V;

        real_t m = l[0];
        for (size_t v = threadIdx.x; v < V; v += blockDim.x) m = l[v] > m ? l[v] : m;
        m = block_reduce_max(m);

        double s = 0.0;
        for (size_t v = threadIdx.x; v < V; v += blockDim.x) s += static_cast<double>(cuda::real_exp(l[v] - m));
        s = cuda::block_reduce_sum(s);
        if (threadIdx.x == 0) S_shared = s;
        __syncthreads();
        const double S = S_shared;
        const real_t invS = static_cast<real_t>(1.0 / S);

        for (size_t v = threadIdx.x; v < V; v += blockDim.x) p[v] = cuda::real_mul_rn(cuda::real_exp(l[v] - m), invS);
        if (threadIdx.x == 0) {
            const size_t t = static_cast<size_t>(targets[n]);
            losses[n] = static_cast<real_t>(log(S) - (static_cast<double>(l[t]) - static_cast<double>(m)));
        }
        // The shared reduction buffers are reused by the next row.
        __syncthreads();
    }
}

__global__ void softmax_xent_backward_kernel(real_t* dlogits, const real_t* probs, const int32_t* targets,
                                             size_t total, size_t V, real_t invN) {
    const real_t one = static_cast<real_t>(1);
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const size_t n = i / V, v = i % V;
        const real_t p = probs[i];
        const real_t q = v == static_cast<size_t>(targets[n]) ? p - one : p;
        dlogits[i] += cuda::real_mul_rn(q, invN);
    }
}

}  // namespace

void softmax_xent_forward(real_t* probs, real_t* losses, const real_t* logits, const int32_t* targets, int N,
                          int V) {
    if (N <= 0 || V <= 0) return;
    const unsigned grid = static_cast<unsigned>(size_t(N) < cuda::ELEMENTWISE_MAX_BLOCKS ? size_t(N)
                                                                                           : cuda::ELEMENTWISE_MAX_BLOCKS);
    softmax_xent_forward_kernel<<<grid, cuda::ELEMENTWISE_BLOCK>>>(probs, losses, logits, targets, size_t(N),
                                                                   size_t(V));
    CUDA_LAUNCH_CHECK();
}

void softmax_xent_backward(real_t* dlogits, const real_t* probs, const int32_t* targets, int N, int V) {
    if (N <= 0 || V <= 0) return;
    const real_t invN = static_cast<real_t>(1.0 / static_cast<double>(N));
    const size_t total = size_t(N) * size_t(V);
    softmax_xent_backward_kernel<<<cuda::elementwise_grid(total), cuda::ELEMENTWISE_BLOCK>>>(dlogits, probs, targets,
                                                                                             total, size_t(V), invN);
    CUDA_LAUNCH_CHECK();
}

double sum_reduce(const real_t* x, size_t n) { return cuda::reduce_to_host<false>(x, n); }

}  // namespace ops
}  // namespace tslm
