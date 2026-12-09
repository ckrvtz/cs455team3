// attention_softmax.cuh: the masked-softmax row kernels of attention_cuda.cu,
// for the two attention implementations that share them: ops::attention_* (the
// model's, cuBLAS full-tile) and causal::attention_* (B6.3, causal-tile,
// attention_causal_cuda.cu). Internal to src/ops; the kernels, their launch
// shape and reduction order are documented in attention_cuda.cu.
//
// Both kernels read row t of a T x T head matrix only at t2 <= t and write
// every element of the row (exact 0 above the diagonal), so an upper tile
// that a causal-tile GEMM never wrote is neither read nor left stale.
#pragma once

#include <cstddef>

#include "tslm/common.h"

namespace tslm {
namespace ops {
namespace detail {

// In place on att [rows, T] (row r is query position t = r % T): scores in,
// probabilities out (upper triangle exactly 0).
void causal_softmax(real_t* att, size_t rows, size_t T);

// In place on d [rows, T] (datt in, dpre out, upper triangle exactly 0); att
// read-only.
void causal_softmax_backward(real_t* d, const real_t* att, size_t rows, size_t T);

}  // namespace detail
}  // namespace ops
}  // namespace tslm
