// matmul_bench.cpp: see include/tslm/matmul_bench.h.
#include "tslm/matmul_bench.h"

#include <cerrno>
#include <cstdio>
#include <cstring>

#include "tslm/backend.h"
#include "tslm/bench.h"
#include "tslm/common.h"
#include "tslm/ops.h"
#include "tslm/rng.h"
#if defined(TSLM_BACKEND_CUDA)
#include "tslm/matmul_tiled.h"
#endif
#include "tslm/timer.h"

namespace tslm {

const char* const MATMUL_BENCH_CSV_HEADER =
    "version,device,machine_id,git_hash,N,C,OC,bias,warmup,reps,fwd_median_ms,fwd_gflops,bwd_median_ms,bwd_gflops";

namespace {

real_t* random_device_buffer(size_t n, Rng& rng, double scale) {
    std::vector<real_t> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = static_cast<real_t>(scale * rng.normal());
    real_t* d = static_cast<real_t*>(dev_malloc(n * sizeof(real_t)));
    copy_h2d(d, h.data(), n * sizeof(real_t));
    return d;
}

template <typename Fn>
std::vector<double> time_reps(Fn fn, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ms;
    for (int i = 0; i < reps; ++i) {
        dev_sync();
        const double t0 = now_seconds();
        fn();
        dev_sync();
        ms.push_back((now_seconds() - t0) * 1e3);
    }
    return ms;
}

}  // namespace

MatmulBenchRow run_matmul_bench(int N, int C, int OC, bool bias, int warmup, int reps, uint64_t seed,
                                bool use_tiled) {
#if !defined(TSLM_BACKEND_CUDA)
    CHECK(!use_tiled, "bench_matmul: the tiled GEMM (--impl tiled, B2.3) exists only in the CUDA build");
#endif
    CHECK(N > 0 && C > 0 && OC > 0, "bench_matmul: N, C, OC must be > 0 (got %d, %d, %d)", N, C, OC);
    CHECK(warmup >= 0 && reps > 0, "bench_matmul: warmup must be >= 0 and reps > 0 (got %d, %d)", warmup, reps);
    Rng rng(seed);
    const size_t NC = size_t(N) * C, NO = size_t(N) * OC, OCC = size_t(OC) * C;
    real_t* inp = random_device_buffer(NC, rng, 1.0);
    real_t* W = random_device_buffer(OCC, rng, 0.05);
    real_t* b = bias ? random_device_buffer(size_t(OC), rng, 0.1) : nullptr;
    real_t* dout = random_device_buffer(NO, rng, 1e-3);
    real_t* out = static_cast<real_t*>(dev_malloc(NO * sizeof(real_t)));
    real_t* dinp = static_cast<real_t*>(dev_malloc(NC * sizeof(real_t)));
    real_t* dW = static_cast<real_t*>(dev_malloc(OCC * sizeof(real_t)));
    real_t* db = bias ? static_cast<real_t*>(dev_malloc(size_t(OC) * sizeof(real_t))) : nullptr;
    dev_memset(dinp, 0, NC * sizeof(real_t));
    dev_memset(dW, 0, OCC * sizeof(real_t));
    if (db) dev_memset(db, 0, size_t(OC) * sizeof(real_t));

    MatmulBenchRow r;
    r.N = N, r.C = C, r.OC = OC, r.bias = bias ? 1 : 0, r.warmup = warmup, r.reps = reps;
    const double flop = 2.0 * double(N) * double(C) * double(OC);
    auto fwd = [&] {
#if defined(TSLM_BACKEND_CUDA)
        if (use_tiled) return tiled::matmul_forward(out, inp, W, b, N, C, OC);
#endif
        ops::matmul_forward(out, inp, W, b, N, C, OC);
    };
    auto bwd = [&] {
#if defined(TSLM_BACKEND_CUDA)
        if (use_tiled) return tiled::matmul_backward(dinp, dW, db, dout, inp, W, N, C, OC);
#endif
        ops::matmul_backward(dinp, dW, db, dout, inp, W, N, C, OC);
    };
    r.fwd_median_ms = median_of(time_reps(fwd, warmup, reps));
    r.bwd_median_ms = median_of(time_reps(bwd, warmup, reps));
    r.fwd_gflops = flop / (r.fwd_median_ms * 1e-3) / 1e9;
    r.bwd_gflops = 2.0 * flop / (r.bwd_median_ms * 1e-3) / 1e9;
    for (real_t* p : {inp, W, b, dout, out, dinp, dW, db}) dev_free(p);
    return r;
}

std::string format_matmul_bench_row(const MatmulBenchRow& r) {
    char b[1024];
    std::snprintf(b, sizeof(b), "%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%.4f,%.2f,%.4f,%.2f", r.version.c_str(),
                  r.device.c_str(), r.machine_id.c_str(), r.git_hash.c_str(), r.N, r.C, r.OC, r.bias, r.warmup, r.reps,
                  r.fwd_median_ms, r.fwd_gflops, r.bwd_median_ms, r.bwd_gflops);
    return b;
}

bool append_matmul_bench_row(const std::string& path, const MatmulBenchRow& r, std::string* err) {
    bool need_header = true;
    if (std::FILE* in = std::fopen(path.c_str(), "r")) {
        char line[512] = {0};
        const bool got = std::fgets(line, sizeof(line), in) != nullptr;
        std::fclose(in);
        if (got) {
            std::string first(line);
            if (!first.empty() && first.back() == '\n') first.pop_back();
            if (first != MATMUL_BENCH_CSV_HEADER) {
                if (err) *err = path + ": first line is not the bench_matmul CSV header; refusing to append";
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
    if (need_header) ok = std::fprintf(f, "%s\n", MATMUL_BENCH_CSV_HEADER) >= 0;
    ok = ok && std::fprintf(f, "%s\n", format_matmul_bench_row(r).c_str()) >= 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok && err) *err = "write to " + path + " failed";
    return ok;
}

}  // namespace tslm
