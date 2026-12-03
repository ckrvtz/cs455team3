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
// B0.2 STUB: adamw_step (B1.4) has the exact ops.h signature and aborts with
// "not implemented: adamw_step" until its task replaces it with the kernel,
// its header comment and the matching tests/test_equiv_ops.cpp rows.
#include "tslm/ops.h"

#include "cuda_common.cuh"

namespace tslm {
namespace ops {

namespace {

__global__ void scale_inplace_kernel(real_t* x, real_t s, size_t n) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) x[i] *= s;
}

}  // namespace

double sumsq_reduce(const real_t* x, size_t n) { return cuda::reduce_to_host<true>(x, n); }

void scale_inplace(real_t* x, real_t s, size_t n) {
    if (n == 0) return;
    scale_inplace_kernel<<<cuda::elementwise_grid(n), cuda::ELEMENTWISE_BLOCK>>>(x, s, n);
    CUDA_LAUNCH_CHECK();
}

void adamw_step(real_t*, const real_t*, real_t*, real_t*, size_t, real_t, real_t, real_t, real_t, real_t, int) {
    TSLM_CUDA_NOT_IMPLEMENTED("adamw_step", "B1.4");
}

}  // namespace ops
}  // namespace tslm
