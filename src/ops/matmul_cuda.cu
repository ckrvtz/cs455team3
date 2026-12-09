// matmul_cuda.cu: linear-layer forward and backward, CUDA
// (ROADMAP_CUDA.md §5.4; D-B11: one .cu per op family, mirroring matmul_cpu.cpp;
// D-B2: the three products on cuBLAS, the bias kernels written for this project).
//
// Shapes (row-major, device pointers): inp [N,C], W [OC,C] (nn.Linear layout),
// bias [OC] or nullptr, out [N,OC]; dout, dinp, dW, dbias as their tensors.
//
// matmul_forward (OVERWRITES out):
//   out[n,o] = sum_c inp[n,c] W[o,c] + (bias ? bias[o] : 0)
//   1. gemm_rm(false, true, N, OC, C, 1, inp, C, W, C, 0, out, OC)
//      -> cublasXgemm(T, N, m=OC, n=N, k=C, W lda=C, inp ldb=C, beta=0,
//         out ldc=OC) (§5.4 table row 1; blas_cuda.cuh has the mapping).
//      beta = 0, so out is never read (it may hold anything).
//   2. bias_add_kernel, only when bias != nullptr: out[n,o] += bias[o].
//      256 threads per block, elementwise_grid(N*OC) blocks, grid-stride over
//      the flat index i = n*OC + o (coalesced; bias[o] is re-read from cache).
//   Serial adds the bias first and the dot product onto it; here the bias is
//   added after the product. Both are one rounding of the same two terms
//   apart, well inside the rel-L2 1e-5 tolerance.
//
// matmul_backward (ACCUMULATES into dinp, dW and dbias):
//   dinp[n,c] += sum_o dout[n,o] W[o,c]
//     gemm_rm(false, false, N, C, OC, 1, dout, OC, W, C, 1, dinp, C)
//     -> cublasXgemm(N, N, m=C, n=N, k=OC, W lda=C, dout ldb=OC, beta=1,
//        dinp ldc=C) (§5.4 row 2)
//   dW[o,c] += sum_n dout[n,o] inp[n,c]
//     gemm_rm(true, false, OC, C, N, 1, dout, OC, inp, C, 1, dW, C)
//     -> cublasXgemm(N, T, m=C, n=OC, k=N, inp lda=C, dout ldb=OC, beta=1,
//        dW ldc=C) (§5.4 row 3). For the tied head this is wte's gradient,
//        which the embedding backward later adds to.
//   dbias[o] += sum_n dout[n,o], only when dbias != nullptr: the deterministic
//     two-stage column sum cuda::column_sum_accumulate (cuda_common.cuh: row
//     chunks summed in double into the backend's column scratch, then the
//     chunks in order per column; no atomics).
//
// Precision and determinism: real_t = float uses cublasSgemm, double (the
// gradcheck build) cublasDgemm, both with the handle's default math (no TF32,
// D-B4). cuBLAS is bit-reproducible for a given GPU and toolkit on one stream
// and the bias kernels have a fixed order, so repeated runs on the same GPU
// are bit-identical (D-B3). Tolerance (HANDOFF): rel-L2 <= 1e-5 per output.
// Any N, C, OC >= 0 work, including N = 1 (generation) and OC = 10,000.
#include "tslm/ops.h"

#include "blas_cuda.cuh"
#include "cuda_common.cuh"

namespace tslm {
namespace ops {

namespace {

__global__ void bias_add_kernel(real_t* out, const real_t* bias, size_t total, size_t OC) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) out[i] += bias[i % OC];
}

}  // namespace

void matmul_forward(real_t* out, const real_t* inp, const real_t* W, const real_t* bias, int N, int C, int OC) {
    const real_t one = static_cast<real_t>(1), zero = static_cast<real_t>(0);
    cuda::gemm_rm(false, true, N, OC, C, one, inp, C, W, C, zero, out, OC);
    const size_t total = size_t(N) * size_t(OC);
    if (bias == nullptr || total == 0) return;
    bias_add_kernel<<<cuda::elementwise_grid(total), cuda::ELEMENTWISE_BLOCK>>>(out, bias, total, size_t(OC));
    CUDA_LAUNCH_CHECK();
}

void matmul_backward(real_t* dinp, real_t* dW, real_t* dbias, const real_t* dout, const real_t* inp, const real_t* W,
                     int N, int C, int OC) {
    const real_t one = static_cast<real_t>(1);
    cuda::gemm_rm(false, false, N, C, OC, one, dout, OC, W, C, one, dinp, C);
    cuda::gemm_rm(true, false, OC, C, N, one, dout, OC, inp, C, one, dW, C);
    if (dbias != nullptr) cuda::column_sum_accumulate(dbias, dout, size_t(N), size_t(OC));
}

}  // namespace ops
}  // namespace tslm
