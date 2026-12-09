// bench_attention: time attention_forward / attention_backward at one shape and
// append one CSV row (ROADMAP_CUDA.md B6.3; include/tslm/attention_bench.h).
//
//   bin/cuda-float/bench_attention --out bench/attention_cuda.csv
//       [--B 32] [--T 256] [--C 128] [--NH 4] [--warmup 3] [--reps 10]
//       [--seed 1337] [--machine_id "..."] [--impl cublas]
//
// The defaults are one attention layer of W-A (small preset: B = 32, T = 256,
// C = 128, NH = 4); base is --C 256 --NH 8. Works in every build
// (bin/bench_attention times the serial, triangular attention). Prints the row;
// the device column is dev_name() with commas replaced by ';'.
// --impl causal (CUDA build only; B6.3) times the causal-tile attention of
// include/tslm/attention_causal.h; its rows have version "cuda_causal".
// --impl cublas (the default) is ops::attention_* (in the CUDA build, the
// cuBLAS full-tile attention the model uses). An ATTENTION=causal build
// (D-M17) has no cuBLAS attention products: there ops::attention_* are the
// causal-tile ones, --impl defaults to causal and cublas is refused, and the
// rows keep version "cuda_causal".
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "tslm/attention_bench.h"
#include "tslm/backend.h"
#include "tslm/bench.h"
#include "tslm/build_config.h"
#include "tslm/common.h"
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
    long B = 32, T = 256, C = 128, NH = 4, warmup = 3, reps = 10, seed = 1337;
    std::string out, machine_id = default_machine_id();
    const bool causal_build = std::string(BUILD_ATTENTION) == "causal";
    std::string impl = causal_build ? "causal" : "cublas";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        CHECK(i + 1 < argc, "missing value for '%s'", a.c_str());
        const char* v = argv[++i];
        if (a == "--B") B = parse_int(a, v, 1);
        else if (a == "--T") T = parse_int(a, v, 1);
        else if (a == "--C") C = parse_int(a, v, 1);
        else if (a == "--NH") NH = parse_int(a, v, 1);
        else if (a == "--warmup") warmup = parse_int(a, v, 0);
        else if (a == "--reps") reps = parse_int(a, v, 1);
        else if (a == "--seed") seed = parse_int(a, v, 0);
        else if (a == "--out") out = v;
        else if (a == "--machine_id") machine_id = v;
        else if (a == "--impl") impl = v;
        else CHECK(false, "unknown option '%s'", a.c_str());
    }
    CHECK(!out.empty(), "--out <csv> is required");
    CHECK(impl == "cublas" || impl == "causal", "--impl must be cublas or causal (got '%s')", impl.c_str());
    CHECK(!causal_build || impl == "causal",
          "--impl cublas: this ATTENTION=causal build has no cuBLAS attention products (D-M17); use the default "
          "build's bench_attention");
    CHECK(machine_id.find(',') == std::string::npos, "--machine_id must not contain commas");

    AttentionBenchRow r = run_attention_bench(int(B), int(T), int(C), int(NH), int(warmup), int(reps), uint64_t(seed),
                                              impl == "causal");
    // build_version() already ends in _causal in an ATTENTION=causal build.
    r.version = std::string(build_version()) + (impl == "causal" && !causal_build ? "_causal" : "");
    r.device = dev_name();
    for (char& ch : r.device)
        if (ch == ',') ch = ';';
    r.machine_id = machine_id;
    r.git_hash = build_git_hash();
    std::string err;
    CHECK(append_attention_bench_row(out, r, &err), "%s", err.c_str());
    std::printf("%s\n%s\n", ATTENTION_BENCH_CSV_HEADER, format_attention_bench_row(r).c_str());
    return 0;
}
