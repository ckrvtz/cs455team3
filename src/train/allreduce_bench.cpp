// allreduce_bench.cpp: comm_allreduce_avg timing (see
// include/tslm/allreduce_bench.h; ROADMAP_MPI.md §7, M2.4).
#include "tslm/allreduce_bench.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tslm/backend.h"
#include "tslm/bench.h"
#include "tslm/comm.h"
#include "tslm/common.h"
#include "tslm/config.h"
#include "tslm/layout.h"
#include "tslm/timer.h"

namespace tslm {

const char* const ALLREDUCE_BENCH_CSV_HEADER =
    "version,preset,num_params_padded,bytes,ranks,warmup,reps,median_ms,min_ms,max_ms,algbw_GBps,machine_id,"
    "git_hash";

size_t preset_num_params_padded(const std::string& cfg_path) {
    Config c;
    std::string err;
    CHECK(config_load_file(cfg_path, &c, &err), "%s", err.c_str());
    CHECK(config_validate(c, &err), "%s: %s", cfg_path.c_str(), err.c_str());
    return make_param_layout(c.model).num_params_padded;
}

AllreduceBenchRow run_allreduce_bench(const std::string& preset, size_t n, int warmup, int reps) {
    CHECK(n >= 1 && reps >= 1 && warmup >= 0, "run_allreduce_bench: n %zu, reps %d, warmup %d", n, reps, warmup);
    const int world = comm_size(), rank = comm_rank();
    // Small integers: every partial sum and the division by any world size
    // up to 2^20 are exact, so the buffer is unchanged by each allreduce.
    std::vector<real_t> init(n);
    for (size_t k = 0; k < n; ++k) init[k] = static_cast<real_t>(k % 16);
    real_t* buf = static_cast<real_t*>(dev_malloc(n * sizeof(real_t)));
    copy_h2d(buf, init.data(), n * sizeof(real_t));

    std::vector<double> times;  // slowest rank's ms per measured repetition
    std::vector<double> per_rank(static_cast<size_t>(world));
    for (int i = 0; i < warmup + reps; ++i) {
        comm_barrier();
        const double t0 = now_seconds();
        comm_allreduce_avg(buf, n);
        dev_sync();  // CUDA: staging is synchronous already; keeps the clock honest
        const double ms = (now_seconds() - t0) * 1e3;
        std::fill(per_rank.begin(), per_rank.end(), 0.0);
        per_rank[static_cast<size_t>(rank)] = ms;
        comm_allreduce_sum_double(per_rank.data(), world);
        if (i >= warmup) times.push_back(*std::max_element(per_rank.begin(), per_rank.end()));
    }

    std::vector<real_t> got(n);
    copy_d2h(got.data(), buf, n * sizeof(real_t));
    dev_free(buf);
    size_t bad = 0;
    for (size_t k = 0; k < n; ++k) bad += got[k] != init[k];
    CHECK(bad == 0, "run_allreduce_bench: %zu of %zu values changed on rank %d (expected k mod 16)", bad, n, rank);

    AllreduceBenchRow r;
    r.preset = preset;
    r.num_params_padded = n;
    r.bytes = n * sizeof(real_t);
    r.ranks = world;
    r.warmup = warmup;
    r.reps = reps;
    r.median_ms = median_of(times);
    r.min_ms = *std::min_element(times.begin(), times.end());
    r.max_ms = *std::max_element(times.begin(), times.end());
    // At world 1 nothing is communicated: no bandwidth to report.
    r.algbw_GBps = world > 1 && r.median_ms > 0 ? double(r.bytes) / (r.median_ms * 1e-3) / 1e9 : 0.0;
    return r;
}

std::string format_allreduce_bench_row(const AllreduceBenchRow& r) {
    char b[1024];
    std::snprintf(b, sizeof(b), "%s,%s,%zu,%zu,%d,%d,%d,%.4f,%.4f,%.4f,%.3f,%s,%s", r.version.c_str(),
                  r.preset.c_str(), r.num_params_padded, r.bytes, r.ranks, r.warmup, r.reps, r.median_ms, r.min_ms,
                  r.max_ms, r.algbw_GBps, r.machine_id.c_str(), r.git_hash.c_str());
    return b;
}

bool append_allreduce_bench_row(const std::string& path, const AllreduceBenchRow& r, std::string* err) {
    bool need_header = true;
    if (std::FILE* in = std::fopen(path.c_str(), "r")) {
        char line[512] = {0};
        const bool got = std::fgets(line, sizeof(line), in) != nullptr;
        std::fclose(in);
        if (got) {
            std::string first(line);
            if (!first.empty() && first.back() == '\n') first.pop_back();
            if (first != ALLREDUCE_BENCH_CSV_HEADER) {
                if (err) *err = path + ": first line is not the bench_allreduce CSV header; refusing to append";
                return false;
            }
            need_header = false;
        }
    }
    std::FILE* f = std::fopen(path.c_str(), "a");
    if (!f) {
        if (err) *err = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    bool ok = true;
    if (need_header) ok = std::fprintf(f, "%s\n", ALLREDUCE_BENCH_CSV_HEADER) >= 0;
    ok = ok && std::fprintf(f, "%s\n", format_allreduce_bench_row(r).c_str()) >= 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok && err) *err = "write to " + path + " failed";
    return ok;
}

}  // namespace tslm
