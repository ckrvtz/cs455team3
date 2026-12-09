// attention_bench.h: op-level timing of attention_forward / attention_backward
// at one shape (ROADMAP_CUDA.md B6.3: the cuBLAS full-tile attention against
// the causal-tile one). Works in every build; bin/bench_attention is the app.
//
// Timed as matmul_bench.h: each repetition is one call, bracketed by
// dev_sync() and read on the monotonic clock; `warmup` repetitions are run
// first and discarded (ROADMAP §12). Inputs are random (seeded, own RNG),
// allocated once through backend.h before timing. Backward reads the att of
// one forward call made before timing and accumulates into the same dqkv
// every repetition (the values grow, the work does not change).
// Which attention runs: ops::attention_* of the build (the CUDA build's is
// full-tile, cuBLAS; the serial one is triangular), or, with use_causal,
// causal::attention_* (causal-tile, include/tslm/attention_causal.h; CUDA
// build only, aborts elsewhere). bench_attention records the latter with
// version "<build>_causal".
#pragma once

#include <cstdint>
#include <string>

namespace tslm {

struct AttentionBenchRow {
    std::string version, device, machine_id, git_hash;
    int B = 0, T = 0, C = 0, NH = 0, warmup = 0, reps = 0;
    double fwd_median_ms = 0, bwd_median_ms = 0;
};

extern const char* const ATTENTION_BENCH_CSV_HEADER;

// Fills the shape, repetition and timing fields; the caller fills
// version/device/machine/git.
AttentionBenchRow run_attention_bench(int B, int T, int C, int NH, int warmup, int reps, uint64_t seed,
                                      bool use_causal = false);

std::string format_attention_bench_row(const AttentionBenchRow& r);

// Append r to path, creating it with the header; refuses (false, *err) if an
// existing file's first line is not ATTENTION_BENCH_CSV_HEADER.
bool append_attention_bench_row(const std::string& path, const AttentionBenchRow& r, std::string* err);

}  // namespace tslm
