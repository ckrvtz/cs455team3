// bench_matmul: time ops::matmul_forward / matmul_backward at one shape and
// append one CSV row (ROADMAP_CUDA.md B2.2/B2.3; include/tslm/matmul_bench.h).
//
//   bin/cuda-float/bench_matmul --N 8192 --C 128 --OC 10000 --out bench/matmul_cuda.csv
//       [--bias 0] [--warmup 3] [--reps 10] [--seed 1337] [--machine_id "..."] [--impl cublas]
//
// The defaults are the W-A head shape (small preset, B*T = 8192, C = 128,
// V = 10,000, no bias). Works in every build (bin/bench_matmul is the serial
// matmul). Prints the row; the device column is dev_name() with commas
// replaced by ';'.
// --impl tiled (CUDA build only; B2.3) times the bespoke tiled GEMM of
// include/tslm/matmul_tiled.h instead of ops::matmul_* (cuBLAS); its rows have
// version "cuda_tiled". --impl cublas (the default) is ops::matmul_*.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "tslm/backend.h"
#include "tslm/bench.h"
#include "tslm/common.h"
#include "tslm/matmul_bench.h"
#include "tslm/train.h"

using namespace tslm;

namespace {

long parse_int(const std::string& key, const char* s, long lo) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    CHECK(errno == 0 && end != s && *end == '\0' && v >= lo && v <= 1000000000L, "%s: bad value '%s'", key.c_str(),
          s);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    dev_init(0);
    long N = 8192, C = 128, OC = 10000, bias = 0, warmup = 3, reps = 10, seed = 1337;
    std::string out, machine_id = default_machine_id();
    std::string impl = "cublas";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        CHECK(i + 1 < argc, "missing value for '%s'", a.c_str());
        const char* v = argv[++i];
        if (a == "--N") N = parse_int(a, v, 1);
        else if (a == "--C") C = parse_int(a, v, 1);
        else if (a == "--OC") OC = parse_int(a, v, 1);
        else if (a == "--bias") bias = parse_int(a, v, 0);
        else if (a == "--warmup") warmup = parse_int(a, v, 0);
        else if (a == "--reps") reps = parse_int(a, v, 1);
        else if (a == "--seed") seed = parse_int(a, v, 0);
        else if (a == "--out") out = v;
        else if (a == "--machine_id") machine_id = v;
        else if (a == "--impl") impl = v;
        else CHECK(false, "unknown option '%s'", a.c_str());
    }
    CHECK(!out.empty(), "--out <csv> is required");
    CHECK(bias == 0 || bias == 1, "--bias must be 0 or 1");
    CHECK(impl == "cublas" || impl == "tiled", "--impl must be cublas or tiled (got '%s')", impl.c_str());
    CHECK(machine_id.find(',') == std::string::npos, "--machine_id must not contain commas");

    MatmulBenchRow r = run_matmul_bench(int(N), int(C), int(OC), bias != 0, int(warmup), int(reps), uint64_t(seed),
                                       impl == "tiled");
    r.version = std::string(build_version()) + (impl == "tiled" ? "_tiled" : "");
    r.device = dev_name();
    for (char& ch : r.device)
        if (ch == ',') ch = ';';
    r.machine_id = machine_id;
    r.git_hash = build_git_hash();
    std::string err;
    CHECK(append_matmul_bench_row(out, r, &err), "%s", err.c_str());
    std::printf("%s\n%s\n", MATMUL_BENCH_CSV_HEADER, format_matmul_bench_row(r).c_str());
    return 0;
}
