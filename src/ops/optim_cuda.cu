// optim_cuda.cu: CUDA implementation of the optimizer ops of include/tslm/ops.h
// (ROADMAP_CUDA.md §5.1; D-B11: one .cu per op family, mirroring optim_cpu.cpp).
//
// scale_inplace(x, s, n) (B1.1): x[i] *= s, in place, over n elements (device
// pointer; used for gradient clipping, s = clip / norm). Launch: 256 threads
// per block, elementwise_grid(n) blocks (cuda_common.cuh), grid-stride loop
// with one element per thread per iteration, coalesced; no reduction. One
// IEEE multiply per element, as serial: bit-exact. n == 0 launches nothing.
//
// sumsq_reduce(x, n) (B1.2): sum_i double(x[i])^2 over n elements (the flat
// grads buffer for clipping), returned to the host as a double: the
// deterministic two-pass reduction cuda::reduce_to_host<true> (launch shape
// and reduction order: cuda_common.cuh). rel <= 1e-12 vs serial.
//
// adamw_step(p, g, m, v, n, lr, beta1, beta2, eps, weight_decay, step) (B1.4):
// decoupled AdamW, in place over n elements, the math of optim_cpu.cpp:
//   m = b1 m + (1 - b1) g
//   v = b2 v + (1 - b2) g^2
//   p -= lr ( m inv_bc1 / (sqrt(v inv_bc2) + eps) + weight_decay p )
// The decay term uses p from before the update. inv_bc1 = 1/(1 - b1^step)
// and inv_bc2 = 1/(1 - b2^step) are computed once per call on the host, in
// double with std::pow exactly as serial does, rounded to real_t and passed
// to the kernel as arguments; step is 1-based. The caller passes
// weight_decay = 0 for non-decayed tensors (one call per tensor).
// Launch: 256 threads per block, elementwise_grid(n) blocks, grid-stride
// loop with one element per thread per iteration (each element independent,
// coalesced reads of p, g, m, v); no reduction. sqrt and division are CUDA's
// IEEE correctly rounded ones (no --use_fast_math, D-B4). The only
// difference from serial is nvcc's mul+add -> FMA contraction; HANDOFF
// tolerance rel-L2 <= 1e-6 per tensor.
#include "tslm/ops.h"

#include "cuda_common.cuh"

#include <cmath>

namespace tslm {
namespace ops {

namespace {

__global__ void scale_inplace_kernel(real_t* x, real_t s, size_t n) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) x[i] *= s;
}

__global__ void adamw_kernel(real_t* p, const real_t* g, real_t* m, real_t* v, size_t n, real_t lr, real_t beta1,
                             real_t beta2, real_t eps, real_t weight_decay, real_t inv_bc1, real_t inv_bc2) {
    const real_t one = static_cast<real_t>(1);
    const real_t b1c = one - beta1, b2c = one - beta2;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const real_t gi = g[i];
        const real_t mi = beta1 * m[i] + b1c * gi;
        const real_t vi = beta2 * v[i] + b2c * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const real_t m_hat = mi * inv_bc1;
        const real_t v_hat = vi * inv_bc2;
        const real_t pi = p[i];
        p[i] = pi - lr * (m_hat / (cuda::real_sqrt(v_hat) + eps) + weight_decay * pi);
    }
}

}  // namespace

double sumsq_reduce(const real_t* x, size_t n) { return cuda::reduce_to_host<true>(x, n); }

void scale_inplace(real_t* x, real_t s, size_t n) {
    if (n == 0) return;
    scale_inplace_kernel<<<cuda::elementwise_grid(n), cuda::ELEMENTWISE_BLOCK>>>(x, s, n);
    CUDA_LAUNCH_CHECK();
}

void adamw_step(real_t* p, const real_t* g, real_t* m, real_t* v, size_t n, real_t lr, real_t beta1, real_t beta2,
                real_t eps, real_t weight_decay, int step) {
    const double t = static_cast<double>(step);
    const real_t inv_bc1 = static_cast<real_t>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), t)));
    const real_t inv_bc2 = static_cast<real_t>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), t)));
    if (n == 0) return;
    adamw_kernel<<<cuda::elementwise_grid(n), cuda::ELEMENTWISE_BLOCK>>>(p, g, m, v, n, lr, beta1, beta2, eps,
                                                                         weight_decay, inv_bc1, inv_bc2);
    CUDA_LAUNCH_CHECK();
}

}  // namespace ops
}  // namespace tslm
