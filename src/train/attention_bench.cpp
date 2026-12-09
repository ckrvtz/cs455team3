// attention_bench.cpp: see include/tslm/attention_bench.h.
#include "tslm/attention_bench.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tslm/backend.h"
#include "tslm/bench.h"
#include "tslm/common.h"
#include "tslm/ops.h"
#include "tslm/rng.h"
#if defined(TSLM_BACKEND_CUDA)
#include "tslm/attention_causal.h"
#endif
#include "tslm/timer.h"

namespace tslm {

const char* const ATTENTION_BENCH_CSV_HEADER =
    "version,device,machine_id,git_hash,B,T,C,NH,warmup,reps,fwd_median_ms,bwd_median_ms";

namespace {

real_t* random_device_buffer(size_t n, Rng& rng, double scale) {
    std::vector<real_t> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = static_cast<real_t>(scale * rng.normal());
    real_t* d = static_cast<real_t*>(dev_malloc(n * sizeof(real_t)));
    copy_h2d(d, h.data(), n * sizeof(real_t));
    return d;
}

template <typename Fn>
double median_ms(Fn fn, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ms;
    for (int i = 0; i < reps; ++i) {
        dev_sync();
        const double t0 = now_seconds();
        fn();
        dev_sync();
        ms.push_back((now_seconds() - t0) * 1e3);
    }
    return median_of(ms);
}

}  // namespace

AttentionBenchRow run_attention_bench(int B, int T, int C, int NH, int warmup, int reps, uint64_t seed,
                                      bool use_causal) {
#if !defined(TSLM_BACKEND_CUDA)
    CHECK(!use_causal, "bench_attention: the causal-tile attention (--impl causal, B6.3) exists only in the CUDA build");
#endif
    CHECK(B > 0 && T > 0 && C > 0 && NH > 0 && C % NH == 0,
          "bench_attention: need B, T, C, NH > 0 and C %% NH == 0 (got %d, %d, %d, %d)", B, T, C, NH);
    CHECK(warmup >= 0 && reps > 0, "bench_attention: warmup must be >= 0 and reps > 0 (got %d, %d)", warmup, reps);
    Rng rng(seed);
    const size_t BTC = size_t(B) * T * C, Q3 = 3 * BTC, A = size_t(B) * NH * T * T;
    real_t* qkv = random_device_buffer(Q3, rng, 1.0);
    real_t* dout = random_device_buffer(BTC, rng, 1e-3);
    real_t* out = static_cast<real_t*>(dev_malloc(BTC * sizeof(real_t)));
    real_t* att = static_cast<real_t*>(dev_malloc(A * sizeof(real_t)));
    real_t* scratch = static_cast<real_t*>(dev_malloc(A * sizeof(real_t)));
    real_t* dqkv = static_cast<real_t*>(dev_malloc(Q3 * sizeof(real_t)));
    dev_memset(dqkv, 0, Q3 * sizeof(real_t));

    auto fwd = [&] {
#if defined(TSLM_BACKEND_CUDA)
        if (use_causal) return causal::attention_forward(out, att, qkv, B, T, C, NH);
#endif
        ops::attention_forward(out, att, qkv, B, T, C, NH);
    };
    auto bwd = [&] {
#if defined(TSLM_BACKEND_CUDA)
        if (use_causal) return causal::attention_backward(dqkv, scratch, dout, qkv, att, B, T, C, NH);
#endif
        ops::attention_backward(dqkv, scratch, dout, qkv, att, B, T, C, NH);
    };

    AttentionBenchRow r;
    r.B = B, r.T = T, r.C = C, r.NH = NH, r.warmup = warmup, r.reps = reps;
    r.fwd_median_ms = median_ms(fwd, warmup, reps);
    fwd();  // backward reads a valid att
    r.bwd_median_ms = median_ms(bwd, warmup, reps);
    for (real_t* p : {qkv, dout, out, att, scratch, dqkv}) dev_free(p);
    return r;
}

std::string format_attention_bench_row(const AttentionBenchRow& r) {
    char b[1024];
    std::snprintf(b, sizeof(b), "%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%.4f,%.4f", r.version.c_str(), r.device.c_str(),
                  r.machine_id.c_str(), r.git_hash.c_str(), r.B, r.T, r.C, r.NH, r.warmup, r.reps, r.fwd_median_ms,
                  r.bwd_median_ms);
    return b;
}

bool append_attention_bench_row(const std::string& path, const AttentionBenchRow& r, std::string* err) {
    bool need_header = true;
    if (std::FILE* in = std::fopen(path.c_str(), "r")) {
        char line[512] = {0};
        const bool got = std::fgets(line, sizeof(line), in) != nullptr;
        std::fclose(in);
        if (got) {
            std::string first(line);
            if (!first.empty() && first.back() == '\n') first.pop_back();
            if (first != ATTENTION_BENCH_CSV_HEADER) {
                if (err) *err = path + ": first line is not the bench_attention CSV header; refusing to append";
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
    if (need_header) ok = std::fprintf(f, "%s\n", ATTENTION_BENCH_CSV_HEADER) >= 0;
    ok = ok && std::fprintf(f, "%s\n", format_attention_bench_row(r).c_str()) >= 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok && err) *err = "write to " + path + " failed";
    return ok;
}

}  // namespace tslm
