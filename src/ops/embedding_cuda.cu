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
// embedding_backward (ACCUMULATES, +=; deterministic, no atomics, bit-exact
// vs serial; D-M16, M3.5):
//   dwte[tokens[n], c] += dout[n, c]   token-grouped. Serial adds the rows of
//       one token in increasing n into the existing dwte value; this kernel
//       keeps exactly that order (HANDOFF: bit-exact), with parallelism over
//       the distinct tokens of the batch and over C instead of C threads
//       walking all N rows (the B6.1 column-owner kernel: 4.48 ms per W-A
//       step on the M2000M, latency-bound).
//     1. Keys. key[n] = (uint64(tokens[n]) << 32) | n for n < N, padded to
//        P = next power of two >= max(N, 2) with UINT64_MAX. Every key is
//        unique, so the sorted order is fully defined: by token, then by n
//        (a stable grouping without any V-sized table: ops.h gives the op no
//        V, so a per-token histogram could not be sized or checked here).
//        The keys live in cuda::embedding_sort_scratch() (cuda_internal.h,
//        created once in dev_init); N > EMBEDDING_SORT_MAX_ROWS is a CHECK
//        failure naming the cap. Integer-only.
//     2. Bitonic sort of the P keys (compare-exchange network: data-
//        independent, so the result never depends on scheduling). Standard
//        global formulation: for k = 2, 4, ..., P and j = k/2, ..., 1, the
//        pair (i, i ^ j) is put in ascending order if (i & k) == 0, else in
//        descending order. Tiles of SORT_TILE = 2048 keys (16 KiB of shared
//        memory, one block of SORT_TILE/2 = 1024 threads, one pair per
//        thread per stage, __syncthreads between stages):
//          sort_tile_kernel   loads the keys of its tile (built from tokens)
//                             and runs every stage with k <= tile;
//          merge_global_kernel one stage with j >= tile, in global memory
//                             (one thread per pair, grid-stride);
//          merge_tile_kernel  the stages j = tile/2 .. 1 of one k, in shared
//                             memory.
//        For P = 8192 (B=32, T=256): 1 sort_tile launch, then k = 4096
//        (1 global + 1 tile launch) and k = 8192 (2 global + 1 tile).
//        Small P (< 2048): one tile of P keys, P/2 threads.
//     3. dwte_segment_kernel: grid (N, ceil(C/128)), 128 threads. Block x =
//        sorted position i; it returns at once unless i starts a token
//        segment (i == 0 or a different token at i - 1). A segment head
//        walks its segment m = i, i+1, ... while the token matches (m < N),
//        thread c accumulating acc = dwte[v,c]; acc += dout[n_m, c] in
//        increasing n_m, then one store. Same additions, same order as
//        serial: bit-exact. Different segments own different dwte rows and
//        different threads different columns, so there are no races. The
//        warp reads consecutive columns of one dout row (coalesced).
//   dwpe[t, c] += sum_b dout[b*T + t, c]   one thread per (t, c) (grid-stride
//       over i = t*C + c, c fastest): it starts from the existing dwpe value
//       and adds b = 0..B-1 in order, the order serial uses, so the result is
//       bit-exact; one load and one store of dwpe per element. Unchanged.
//   Tied model: dwte already holds the output head's gradient when this runs;
//   both kernels only ever add to their outputs, never overwrite them.
//   Everything runs in order on the default stream; no host synchronisation.
#include "tslm/ops.h"

#include <cstdint>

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

constexpr unsigned SORT_TILE = 2048;      // keys per tile: 16 KiB of shared memory
constexpr unsigned SEGMENT_BLOCK = 128;   // columns per block of dwte_segment_kernel
constexpr uint64_t PAD_KEY = ~uint64_t(0);

// Compare-exchange of the pair (i, i + j) of `s`, ascending iff (gi & k) == 0
// where gi is i's global index.
__device__ __forceinline__ void compare_exchange(uint64_t* s, unsigned i, unsigned j, size_t gi, size_t k) {
    const uint64_t a = s[i], b = s[i + j];
    const bool ascending = (gi & k) == 0;
    if (ascending ? a > b : a < b) {
        s[i] = b;
        s[i + j] = a;
    }
}

// Pair index of thread `tid` at stage j: the lower element of the tid-th pair.
__device__ __forceinline__ unsigned pair_lo(unsigned tid, unsigned j) { return 2 * j * (tid / j) + (tid % j); }

// Builds the keys of one tile from tokens and sorts the tile with every stage
// k <= tile (blockDim.x = tile / 2).
__global__ void sort_tile_kernel(uint64_t* keys, const int32_t* tokens, size_t N) {
    __shared__ uint64_t s[SORT_TILE];
    const unsigned tile = 2 * blockDim.x;
    const size_t base = size_t(blockIdx.x) * tile;
    for (unsigned e = threadIdx.x; e < tile; e += blockDim.x) {
        const size_t n = base + e;
        s[e] = n < N ? (uint64_t(uint32_t(tokens[n])) << 32) | uint64_t(n) : PAD_KEY;
    }
    __syncthreads();
    for (unsigned k = 2; k <= tile; k <<= 1) {
        for (unsigned j = k >> 1; j > 0; j >>= 1) {
            const unsigned i = pair_lo(threadIdx.x, j);
            compare_exchange(s, i, j, base + i, k);
            __syncthreads();
        }
    }
    for (unsigned e = threadIdx.x; e < tile; e += blockDim.x) keys[base + e] = s[e];
}

// One stage (k, j) with j >= the tile size, over all P keys in global memory.
__global__ void merge_global_kernel(uint64_t* keys, size_t P, size_t j, size_t k) {
    const size_t pairs = P / 2;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < pairs; t += stride) {
        const size_t i = 2 * j * (t / j) + (t % j);
        const uint64_t a = keys[i], b = keys[i + j];
        const bool ascending = (i & k) == 0;
        if (ascending ? a > b : a < b) {
            keys[i] = b;
            keys[i + j] = a;
        }
    }
}

// The stages j = tile/2 .. 1 of one k > tile, in shared memory.
__global__ void merge_tile_kernel(uint64_t* keys, size_t k) {
    __shared__ uint64_t s[SORT_TILE];
    const unsigned tile = 2 * blockDim.x;
    const size_t base = size_t(blockIdx.x) * tile;
    for (unsigned e = threadIdx.x; e < tile; e += blockDim.x) s[e] = keys[base + e];
    __syncthreads();
    for (unsigned j = tile >> 1; j > 0; j >>= 1) {
        const unsigned i = pair_lo(threadIdx.x, j);
        compare_exchange(s, i, j, base + i, k);
        __syncthreads();
    }
    for (unsigned e = threadIdx.x; e < tile; e += blockDim.x) keys[base + e] = s[e];
}

// One block per sorted position; segment heads add their token's dout rows in
// increasing n (see the header).
__global__ void dwte_segment_kernel(real_t* dwte, const real_t* dout, const uint64_t* keys, size_t N, int C) {
    const size_t i = blockIdx.x;
    const uint64_t v = keys[i] >> 32;
    if (i > 0 && (keys[i - 1] >> 32) == v) return;  // not the first row of its token
    const size_t c = size_t(blockIdx.y) * blockDim.x + threadIdx.x;
    const size_t Cs = size_t(C);
    if (c >= Cs) return;
    real_t* dst = dwte + size_t(v) * Cs + c;
    real_t acc = *dst;
    for (size_t m = i; m < N; ++m) {
        const uint64_t key = keys[m];
        if ((key >> 32) != v) break;
        acc += dout[size_t(uint32_t(key)) * Cs + c];
    }
    *dst = acc;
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
    CHECK(N <= cuda::EMBEDDING_SORT_MAX_ROWS,
          "embedding_backward: B*T = %zu rows exceed the embedding sort scratch cap of %zu rows "
          "(EMBEDDING_SORT_MAX_ROWS, cuda_internal.h)",
          N, cuda::EMBEDDING_SORT_MAX_ROWS);
    size_t P = 2;
    while (P < N) P <<= 1;
    const size_t tile = P < SORT_TILE ? P : SORT_TILE;
    const unsigned tiles = static_cast<unsigned>(P / tile);
    const unsigned tile_threads = static_cast<unsigned>(tile / 2);
    uint64_t* keys = cuda::embedding_sort_scratch();

    sort_tile_kernel<<<tiles, tile_threads>>>(keys, tokens, N);
    CUDA_LAUNCH_CHECK();
    for (size_t k = 2 * tile; k <= P; k <<= 1) {
        for (size_t j = k >> 1; j >= tile; j >>= 1) {
            merge_global_kernel<<<cuda::elementwise_grid(P / 2), cuda::ELEMENTWISE_BLOCK>>>(keys, P, j, k);
            CUDA_LAUNCH_CHECK();
        }
        merge_tile_kernel<<<tiles, tile_threads>>>(keys, k);
        CUDA_LAUNCH_CHECK();
    }
    const dim3 seg_grid(static_cast<unsigned>(N), static_cast<unsigned>(cuda::ceil_div(size_t(C), SEGMENT_BLOCK)));
    dwte_segment_kernel<<<seg_grid, SEGMENT_BLOCK>>>(dwte, dout, keys, N, C);
    CUDA_LAUNCH_CHECK();
    embedding_dwpe_kernel<<<cuda::elementwise_grid(size_t(T) * size_t(C)), cuda::ELEMENTWISE_BLOCK>>>(dwpe, dout, B,
                                                                                                      T, C);
    CUDA_LAUNCH_CHECK();
}

}  // namespace ops
}  // namespace tslm
