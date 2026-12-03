// embedding_cuda.cu: token + position embedding forward and backward, CUDA
// (ROADMAP_CUDA.md §5.2; D-B11: one .cu per op family, mirroring embedding_cpu.cpp).
//
// Shapes (row-major, device pointers): tokens [B,T] int32; wte [V,C];
// wpe [max_T,C] (rows 0..T-1 used); out and dout [B,T,C]; N = B*T rows.
// Token ids are trusted to be in [0, V) (the DataLoader checks them on the
// host; kernels never check).
//
// embedding_forward (OVERWRITES out):
//   out[n,c] = wte[tokens[n], c] + wpe[t, c],  t = n mod T
//   Launch: 256 threads per block, elementwise_grid(N*C) blocks, grid-stride
//   loop over the flat index i = n*C + c (c fastest, so the out/wte/wpe
//   accesses of a warp are contiguous). One add per element: bit-exact.
//
// embedding_backward (ACCUMULATES, +=; deterministic, no atomics):
//   dwte[tokens[n], c] += dout[n, c]   column-owner scheme: one thread per
//       column c (ceil(C/256) blocks of 256 threads, c < C active). Thread c
//       walks n = 0..N-1 in order and adds into the global dwte element, so
//       repeated tokens are summed in exactly serial's order and the result
//       is bit-exact vs serial. The threads of a warp read consecutive
//       columns of the same row (coalesced; tokens[n] is a broadcast).
//       Different columns never touch the same element, so no two threads
//       race. Parallelism is only C threads; ROADMAP_CUDA §5.2 expects this
//       to be negligible next to the matmuls (to be profiled in B6.1).
//   dwpe[t, c] += sum_b dout[b*T + t, c]   one thread per (t, c) (grid-stride
//       over i = t*C + c, c fastest): it starts from the existing dwpe value
//       and adds b = 0..B-1 in order, the order serial uses, so the result is
//       bit-exact; one load and one store of dwpe per element.
//   Tied model: dwte already holds the output head's gradient when this runs;
//   both kernels only ever add to their outputs, never overwrite them.
//   The two kernels write disjoint buffers and run one after the other on the
//   default stream.
#include "tslm/ops.h"

#include "cuda_common.cuh"

namespace tslm {
namespace ops {

namespace {

__global__ void embedding_forward_kernel(real_t* out, const int32_t* tokens, const real_t* wte, const real_t* wpe,
                                         int T, int C, size_t total) {
    const size_t Cs = size_t(C);
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const size_t n = i / Cs, c = i % Cs;
        const size_t t = n % size_t(T);
        out[i] = wte[size_t(tokens[n]) * Cs + c] + wpe[t * Cs + c];
    }
}

__global__ void embedding_dwte_kernel(real_t* dwte, const real_t* dout, const int32_t* tokens, size_t N, int C) {
    const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= size_t(C)) return;
    const size_t Cs = size_t(C);
    for (size_t n = 0; n < N; ++n) dwte[size_t(tokens[n]) * Cs + c] += dout[n * Cs + c];
}

__global__ void embedding_dwpe_kernel(real_t* dwpe, const real_t* dout, int B, int T, int C) {
    const size_t Cs = size_t(C), Ts = size_t(T);
    const size_t total = Ts * Cs;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        // i = t*C + c; row b*T + t of dout is at (b*T + t)*C + c = b*T*C + i.
        real_t acc = dwpe[i];
        for (size_t b = 0; b < size_t(B); ++b) acc += dout[b * total + i];
        dwpe[i] = acc;
    }
}

}  // namespace

void embedding_forward(real_t* out, const int32_t* tokens, const real_t* wte, const real_t* wpe, int B, int T,
                       int C) {
    const size_t total = size_t(B) * size_t(T) * size_t(C);
    if (total == 0) return;
    embedding_forward_kernel<<<cuda::elementwise_grid(total), cuda::ELEMENTWISE_BLOCK>>>(out, tokens, wte, wpe, T,
                                                                                         C, total);
    CUDA_LAUNCH_CHECK();
}

void embedding_backward(real_t* dwte, real_t* dwpe, const real_t* dout, const int32_t* tokens, int B, int T,
                        int C) {
    const size_t N = size_t(B) * size_t(T);
    if (N == 0 || C == 0) return;
    const unsigned col_blocks = static_cast<unsigned>(cuda::ceil_div(size_t(C), cuda::ELEMENTWISE_BLOCK));
    embedding_dwte_kernel<<<col_blocks, cuda::ELEMENTWISE_BLOCK>>>(dwte, dout, tokens, N, C);
    CUDA_LAUNCH_CHECK();
    embedding_dwpe_kernel<<<cuda::elementwise_grid(size_t(T) * size_t(C)), cuda::ELEMENTWISE_BLOCK>>>(dwpe, dout, B,
                                                                                                      T, C);
    CUDA_LAUNCH_CHECK();
}

}  // namespace ops
}  // namespace tslm
