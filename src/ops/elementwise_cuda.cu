// elementwise_cuda.cu: GELU and residual-add forward and backward, CUDA
// (ROADMAP_CUDA.md §5.1; D-B11: one .cu per op family, mirroring elementwise_cpu.cpp).
//
// Shapes: flat arrays of n elements (any tensor shape, contiguous, device
// pointers). The math and semantics are those of elementwise_cpu.cpp:
//   gelu_forward       out[i] = x sigma(2u),  u = k0 (x + k1 x^3),  OVERWRITES
//                      (== 0.5 x (1 + tanh u), the tanh GELU, evaluated
//                      without cancellation; k0 = sqrt(2/pi), k1 = 0.044715)
//   gelu_backward      s = sigma(2u), sm = sigma(-2u)
//                      dinp[i] += dout[i] (s + 2 x s sm k0 (1 + 3 k1 x^2)),  ACCUMULATES
//   residual_forward   out[i] = a[i] + b[i],  OVERWRITES
//   residual_backward  da[i] += dout[i]; db[i] += dout[i],  ACCUMULATES
// with sigma(z) = 1 / (1 + exp(-z)) written exactly as in serial (exp
// saturates to 0 or +inf for large |z|, so sigma is exactly 0 or 1, never NaN).
//
// Launch configuration (all four kernels): ELEMENTWISE_BLOCK = 256 threads per
// block, elementwise_grid(n) blocks (cuda_common.cuh), grid-stride loop with
// one element per thread per iteration; consecutive threads touch
// consecutive elements, so every load and store is coalesced. No tiling, no
// shared memory, no reductions: every element is independent, so the result
// does not depend on the launch shape and repeated runs are bit-identical.
// n == 0 launches nothing.
//
// Precision (D-B4): real_t throughout (float, or double in the gradcheck
// build); exp is CUDA's accurate expf/exp (real_exp), never __expf. Residual
// uses the same single IEEE operation per element as serial and is bit-exact.
// GELU differs from serial only by the last-bit differences of expf and of
// nvcc's default mul+add -> FMA contraction (gcc contracts too, possibly in
// other places); HANDOFF tolerance rel-L2 <= 1e-6.
#include "tslm/ops.h"

#include "cuda_common.cuh"

namespace tslm {
namespace ops {

namespace {

// sqrt(2/pi) and the cubic coefficient to double precision, converted to
// real_t at use, exactly as serial does.
constexpr double GELU_K0 = 0.7978845608028654;
constexpr double GELU_K1 = 0.044715;

__device__ inline real_t sigmoid(real_t z) {
    return static_cast<real_t>(1) / (static_cast<real_t>(1) + cuda::real_exp(-z));
}

__global__ void gelu_forward_kernel(real_t* out, const real_t* inp, size_t n) {
    const real_t k0 = static_cast<real_t>(GELU_K0);
    const real_t k1 = static_cast<real_t>(GELU_K1);
    const real_t two = static_cast<real_t>(2);
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const real_t x = inp[i];
        const real_t u = k0 * (x + k1 * x * x * x);
        out[i] = x * sigmoid(two * u);
    }
}

__global__ void gelu_backward_kernel(real_t* dinp, const real_t* inp, const real_t* dout, size_t n) {
    const real_t k0 = static_cast<real_t>(GELU_K0);
    const real_t k1 = static_cast<real_t>(GELU_K1);
    const real_t one = static_cast<real_t>(1);
    const real_t two = static_cast<real_t>(2);
    const real_t three = static_cast<real_t>(3);
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const real_t x = inp[i];
        const real_t u = k0 * (x + k1 * x * x * x);
        const real_t s = sigmoid(two * u);    // (1 + tanh u) / 2
        const real_t sm = sigmoid(-two * u);  // 1 - s, without cancellation
        const real_t grad = s + two * x * s * sm * k0 * (one + three * k1 * x * x);
        dinp[i] += dout[i] * grad;
    }
}

__global__ void residual_forward_kernel(real_t* out, const real_t* a, const real_t* b, size_t n) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) out[i] = a[i] + b[i];
}

__global__ void residual_backward_kernel(real_t* da, real_t* db, const real_t* dout, size_t n) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const real_t g = dout[i];
        da[i] += g;
        db[i] += g;
    }
}

}  // namespace

void gelu_forward(real_t* out, const real_t* inp, size_t n) {
    if (n == 0) return;
    gelu_forward_kernel<<<cuda::elementwise_grid(n), cuda::ELEMENTWISE_BLOCK>>>(out, inp, n);
    CUDA_LAUNCH_CHECK();
}

void gelu_backward(real_t* dinp, const real_t* inp, const real_t* dout, size_t n) {
    if (n == 0) return;
    gelu_backward_kernel<<<cuda::elementwise_grid(n), cuda::ELEMENTWISE_BLOCK>>>(dinp, inp, dout, n);
    CUDA_LAUNCH_CHECK();
}

void residual_forward(real_t* out, const real_t* a, const real_t* b, size_t n) {
    if (n == 0) return;
    residual_forward_kernel<<<cuda::elementwise_grid(n), cuda::ELEMENTWISE_BLOCK>>>(out, a, b, n);
    CUDA_LAUNCH_CHECK();
}

void residual_backward(real_t* da, real_t* db, const real_t* dout, size_t n) {
    if (n == 0) return;
    residual_backward_kernel<<<cuda::elementwise_grid(n), cuda::ELEMENTWISE_BLOCK>>>(da, db, dout, n);
    CUDA_LAUNCH_CHECK();
}

}  // namespace ops
}  // namespace tslm
