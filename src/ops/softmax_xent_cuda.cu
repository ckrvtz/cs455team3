// softmax_xent_cuda.cu: CUDA implementation of the softmax + cross-entropy and sum_reduce ops of include/tslm/ops.h
// (ROADMAP_CUDA.md §5.5, §5.1; D-B11: one .cu per op family, mirroring softmax_xent_cpu.cpp).
//
// sum_reduce(x, n) (B1.2): sum_i double(x[i]) over n elements (the per-position
// losses), returned to the host as a double: the deterministic two-pass
// reduction cuda::reduce_to_host<false> (launch shape and reduction order:
// cuda_common.cuh). rel <= 1e-12 vs serial.
//
// B0.2 STUB: softmax_xent_forward/backward have the exact ops.h signatures and abort with
// "not implemented: <op>" until their task (B3.2) replaces them with the kernels,
// their header comments (shapes, launch configuration, reduction order) and
// the matching tests/test_equiv_ops.cpp rows.
#include "tslm/ops.h"

#include "cuda_common.cuh"

namespace tslm {
namespace ops {

void softmax_xent_forward(real_t*, real_t*, const real_t*, const int32_t*, int, int) {
    TSLM_CUDA_NOT_IMPLEMENTED("softmax_xent_forward", "B3.2");
}

void softmax_xent_backward(real_t*, const real_t*, const int32_t*, int, int) {
    TSLM_CUDA_NOT_IMPLEMENTED("softmax_xent_backward", "B3.2");
}

double sum_reduce(const real_t* x, size_t n) { return cuda::reduce_to_host<false>(x, n); }

}  // namespace ops
}  // namespace tslm
