// allreduce_bench.h: timing of the bare gradient collective,
// comm_allreduce_avg, on a buffer of one preset's num_params_padded reals
// (ROADMAP_MPI.md §7 item 3, M2.4; bin/bench_allreduce is the app). A dev
// tool: the bench app's comm_ms (the allreduce inside a training step,
// including any wait for slower ranks and, in CUDA builds, the staging
// copies) is compared with it in docs/PROFILE_MPI.md.
//
// Timed: every rank allocates the buffer once through backend.h (device
// memory in CUDA builds, so the staging path is included) and fills it with
// the same small integers (k mod 16), whose average over any world size up
// to 2^20 is exact, so the buffer never changes. Each repetition is
//   comm_barrier(); t0 = now; comm_allreduce_avg(buf, n); t = now - t0
// on every rank; then the ranks' times are gathered (one
// comm_allreduce_sum_double of a world-sized vector, outside the timed
// region) and the repetition's time is the slowest rank's. `warmup`
// repetitions are run first and discarded (ROADMAP §12). median_ms, min_ms
// and max_ms are over the `reps` measured repetitions. algbw_GBps =
// bytes / median_ms (the message size over the time, not a bus bandwidth;
// 0 at world 1, where nothing is sent).
// After the last repetition every rank CHECKs that the buffer still holds
// its initial values. At world 1 the collective returns immediately, so the
// times are the barrier-free cost of a function call.
//
// A collective: every rank calls run_allreduce_bench with the same
// arguments, in the same order. Results are identical on every rank (the
// gathered times). Requires comm_init and dev_init.
//
// CSV (bench/allreduce_*.csv, dev tool, its own header):
//   ALLREDUCE_BENCH_CSV_HEADER, one row per (preset, world size).
#pragma once

#include <cstddef>
#include <string>

namespace tslm {

extern const char* const ALLREDUCE_BENCH_CSV_HEADER;

struct AllreduceBenchRow {
    std::string version, preset, machine_id, git_hash;
    size_t num_params_padded = 0, bytes = 0;
    int ranks = 0, warmup = 0, reps = 0;
    double median_ms = 0, min_ms = 0, max_ms = 0, algbw_GBps = 0;
};

// num_params_padded of the model in a config file (configs/<preset>.cfg),
// from make_param_layout; CHECK-fails on an unreadable or invalid config.
size_t preset_num_params_padded(const std::string& cfg_path);

// Times `reps` repetitions (after `warmup`) of comm_allreduce_avg on n reals
// and fills everything except version/machine_id/git_hash. n >= 1, reps >= 1,
// warmup >= 0.
AllreduceBenchRow run_allreduce_bench(const std::string& preset, size_t n, int warmup, int reps);

std::string format_allreduce_bench_row(const AllreduceBenchRow& r);

// Append r to path, creating it with the header; refuses (false, *err) if an
// existing file's first line is not ALLREDUCE_BENCH_CSV_HEADER.
bool append_allreduce_bench_row(const std::string& path, const AllreduceBenchRow& r, std::string* err);

}  // namespace tslm
