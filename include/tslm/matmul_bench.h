// matmul_bench.h: op-level timing of ops::matmul_forward / matmul_backward at
// one shape (ROADMAP_CUDA.md B2.2: cuBLAS GFLOP/s on the W-A head shape; B2.3
// reuses it). Works in every build; bin/bench_matmul is the app.
//
// Timed: each repetition is one call, bracketed by dev_sync() and read on the
// monotonic clock (so asynchronous device work is included); `warmup`
// repetitions are run first and discarded, as in ROADMAP §12. Inputs are
// random (seeded, own RNG), allocated once through backend.h before timing.
// The backward call accumulates into the same dinp/dW/dbias every repetition
// (the values grow, the work does not change).
// FLOP counts (multiply-adds x 2, bias terms not counted):
//   forward  2 N C OC        backward 4 N C OC (dinp and dW)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tslm {

struct MatmulBenchRow {
    std::string version, device, machine_id, git_hash;
    int N = 0, C = 0, OC = 0, bias = 0, warmup = 0, reps = 0;
    double fwd_median_ms = 0, fwd_gflops = 0, bwd_median_ms = 0, bwd_gflops = 0;
};

extern const char* const MATMUL_BENCH_CSV_HEADER;

// Times reps repetitions of each op (after warmup ones) and fills the shape,
// repetition and timing fields; the caller fills version/device/machine/git.
// use_tiled = true times the bespoke tiled GEMM (include/tslm/matmul_tiled.h,
// B2.3) instead of ops::matmul_*; it exists only in the CUDA build and aborts
// elsewhere. bench_matmul records such rows with version "<build>_tiled".
MatmulBenchRow run_matmul_bench(int N, int C, int OC, bool bias, int warmup, int reps, uint64_t seed,
                                bool use_tiled = false);

std::string format_matmul_bench_row(const MatmulBenchRow& r);

// Append r to path, creating it with the header; refuses (false, *err) if an
// existing file's first line is not MATMUL_BENCH_CSV_HEADER.
bool append_matmul_bench_row(const std::string& path, const MatmulBenchRow& r, std::string* err);

}  // namespace tslm
