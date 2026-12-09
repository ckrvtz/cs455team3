// bench_allreduce: time the bare gradient collective, comm_allreduce_avg, on a
// buffer of each preset's num_params_padded reals and print a table
// (ROADMAP_MPI.md §7 item 3, M2.4; include/tslm/allreduce_bench.h). A dev tool.
//
//   scripts/mpi_local.sh -np 2 bin/mpi-float/bench_allreduce [--presets smoke,small,base]
//       [--warmup 3] [--reps 20] [--configs configs] [--out bench/allreduce_<tag>.csv] [--machine_id "..."]
//
// Presets default to every locked and cluster preset (smoke, small, base,
// large, huge, full), read from <configs>/<preset>.cfg, and are measured
// largest first: in the CUDA + MPI build the first device collective sizes
// comm's one staging buffer, which never grows (D-M12). Each line of the
// table is the median, min and max over `reps` repetitions of the slowest
// rank's time. --out appends one CSV row per preset (rank 0 only, D-M9).
// Works in every build; at world 1 the collective is a no-op.
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "tslm/allreduce_bench.h"
#include "tslm/backend.h"
#include "tslm/bench.h"
#include "tslm/comm.h"
#include "tslm/common.h"
#include "tslm/train.h"

using namespace tslm;

namespace {

long parse_int(const std::string& key, const char* s, long lo) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    CHECK(errno == 0 && end != s && *end == '\0' && v >= lo && v <= 1000000L, "%s: bad value '%s'", key.c_str(), s);
    return v;
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t c = s.find(',', pos);
        const std::string item = s.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        CHECK(!item.empty(), "--presets: empty name in '%s'", s.c_str());
        out.push_back(item);
        if (c == std::string::npos) break;
        pos = c + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    comm_init(&argc, &argv);
    dev_init(comm_local_rank());  // node-local rank -> GPU (D-M13)
    long warmup = 3, reps = 20;
    std::string presets = "smoke,small,base,large,huge,full", configs = "configs", out;
    std::string machine_id = bench_machine_id();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        CHECK(i + 1 < argc, "missing value for '%s'", a.c_str());
        const char* v = argv[++i];
        if (a == "--warmup") warmup = parse_int(a, v, 0);
        else if (a == "--reps") reps = parse_int(a, v, 1);
        else if (a == "--presets") presets = v;
        else if (a == "--configs") configs = v;
        else if (a == "--out") out = v;
        else if (a == "--machine_id") machine_id = v;
        else CHECK(false, "unknown option '%s'", a.c_str());
    }
    CHECK(machine_id.find(',') == std::string::npos, "--machine_id must not contain commas");

    const bool lead = comm_rank() == 0;
    if (lead) {
        std::printf("bench_allreduce: %s, %d ranks, real_t %zu bytes, warmup %ld, reps %ld\n%s\n", build_version(),
                    comm_size(), sizeof(real_t), warmup, reps, machine_id.c_str());
        std::printf("%-6s %12s %12s %11s %11s %11s %10s\n", "preset", "params_pad", "bytes", "median_ms", "min_ms",
                    "max_ms", "algbw_GB/s");
        std::fflush(stdout);
    }
    std::vector<std::pair<size_t, std::string>> jobs;  // (num_params_padded, preset)
    for (const std::string& p : split_commas(presets))
        jobs.emplace_back(preset_num_params_padded(configs + "/" + p + ".cfg"), p);
    std::stable_sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [n, p] : jobs) {
        AllreduceBenchRow r = run_allreduce_bench(p, n, int(warmup), int(reps));
        r.version = build_version();
        r.machine_id = machine_id;
        r.git_hash = build_git_hash();
        if (lead) {
            std::printf("%-6s %12zu %12zu %11.4f %11.4f %11.4f %10.3f\n", p.c_str(), r.num_params_padded, r.bytes,
                        r.median_ms, r.min_ms, r.max_ms, r.algbw_GBps);
            std::fflush(stdout);
            if (!out.empty()) {
                std::string err;
                CHECK(append_allreduce_bench_row(out, r, &err), "%s", err.c_str());
            }
        }
    }
    if (lead && !out.empty()) std::printf("rows appended to %s\n", out.c_str());
    comm_finalize();
    return 0;
}
