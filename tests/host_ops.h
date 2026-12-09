// host_ops.h: host-array wrappers over a few ops:: entry points, for tests
// whose hand cases and finite-difference loops are written on host arrays
// (B0.3; ROADMAP_CUDA.md §6.1). Each wrapper copies every pointer argument
// into a fresh device buffer (tests/devbuf.h), including the output buffers'
// current contents (so NaN pre-fills and += seeds reach the op unchanged),
// calls the op on the device buffers, and copies the outputs back.
//
// The arithmetic is the op's own, on the same values, so results are
// bit-identical to calling the op on host arrays in the CPU build, and the
// same tests exercise the CUDA kernels in the CUDA build. Signatures and
// semantics are exactly those of include/tslm/ops.h.
#pragma once

#include <cstddef>
#include <cstdint>

#include "devbuf.h"
#include "tslm/ops.h"

namespace tslm {
namespace test {
namespace host {

inline void softmax_xent_forward(real_t* probs, real_t* losses, const real_t* logits, const int32_t* targets, int N,
                                 int V) {
    const size_t NV = size_t(N) * size_t(V);
    DevBuf<real_t> d_probs(probs, NV), d_losses(losses, size_t(N));
    ops::softmax_xent_forward(d_probs.ptr(), d_losses.ptr(), DevBuf<real_t>(logits, NV).ptr(),
                              DevBuf<int32_t>(targets, size_t(N)).ptr(), N, V);
    if (NV) copy_d2h(probs, d_probs.ptr(), NV * sizeof(real_t));
    if (N) copy_d2h(losses, d_losses.ptr(), size_t(N) * sizeof(real_t));
}

inline void softmax_xent_backward(real_t* dlogits, const real_t* probs, const int32_t* targets, int N, int V) {
    const size_t NV = size_t(N) * size_t(V);
    DevBuf<real_t> d_dlogits(dlogits, NV);
    ops::softmax_xent_backward(d_dlogits.ptr(), DevBuf<real_t>(probs, NV).ptr(),
                               DevBuf<int32_t>(targets, size_t(N)).ptr(), N, V);
    if (NV) copy_d2h(dlogits, d_dlogits.ptr(), NV * sizeof(real_t));
}

inline double sum_reduce(const real_t* x, size_t n) { return ops::sum_reduce(DevBuf<real_t>(x, n).ptr(), n); }

inline double sumsq_reduce(const real_t* x, size_t n) { return ops::sumsq_reduce(DevBuf<real_t>(x, n).ptr(), n); }

inline void scale_inplace(real_t* x, real_t s, size_t n) {
    DevBuf<real_t> d_x(x, n);
    ops::scale_inplace(d_x.ptr(), s, n);
    if (n) copy_d2h(x, d_x.ptr(), n * sizeof(real_t));
}

inline void adamw_step(real_t* p, const real_t* g, real_t* m, real_t* v, size_t n, real_t lr, real_t beta1,
                       real_t beta2, real_t eps, real_t weight_decay, int step) {
    DevBuf<real_t> d_p(p, n), d_m(m, n), d_v(v, n);
    ops::adamw_step(d_p.ptr(), DevBuf<real_t>(g, n).ptr(), d_m.ptr(), d_v.ptr(), n, lr, beta1, beta2, eps,
                    weight_decay, step);
    if (n) {
        copy_d2h(p, d_p.ptr(), n * sizeof(real_t));
        copy_d2h(m, d_m.ptr(), n * sizeof(real_t));
        copy_d2h(v, d_v.ptr(), n * sizeof(real_t));
    }
}

}  // namespace host
}  // namespace test
}  // namespace tslm
