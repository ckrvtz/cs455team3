// test_equiv_ops.cpp: every ops:: kernel of this build against the serial
// reference kernels tslm::ops_ref (B0.4; ROADMAP_CUDA.md §6.2, D-B7).
//
// ops_ref is src/ops/*_cpu.cpp compiled a second time with -Dops=ops_ref (a
// Makefile rule; ops_ref.h is generated from include/tslm/ops.h). In the CUDA
// build this compares the CUDA kernels with the serial ones; in the CPU build
// both sides are the same code, so every row is exactly 0 and the test passes
// trivially.
//
// For each op and each shape of its sweep:
//   - inputs come from the project Rng (fixed seeds), on the host;
//   - every accumulated (+=) output is seeded with non-zero values, identical
//     on both sides, so an op that overwrites instead of accumulating fails;
//   - the reference runs on host arrays, the op under test on device buffers
//     (tests/devbuf.h), and its outputs are copied back;
//   - the op under test runs twice from identical inputs and both results
//     must be bit-identical (determinism, D-B3);
//   - each output is compared by rel-L2 = ||got - ref||_2 / ||ref||_2 (in
//     double), or bit-exactly where HANDOFF says "bit-exact", or by relative
//     error for scalars and per-element losses.
// Each op prints one row per output with its worst error, the shape where it
// occurred and the tolerance. Tolerances are HANDOFF's per-op values, adopted
// in docs/DECISIONS.md (2026-12-03, B0.4); they are not to be loosened
// without a DECISIONS entry (CLAUDE.md §6).
//
// Shape sweep (ROADMAP_CUDA §6.2): N in {1, 7, 64, 8192}, C in {16, 32, 128,
// 256}, V in {32, 10000}, T in {1, 8, 32, 256} (plus T = 7, a non-power of
// two), and the smoke, small and base layer shapes, including N = 1 and the
// OC = 10,000 head. Some large products are capped to keep `make test` fast
// on the CPU side (the reference runs serially); the caps are listed at each
// sweep.
//
// Each op's sweep runs in a child process (test::run_in_child): in the CUDA
// build an op that is not implemented yet aborts ("not implemented: <op>")
// and fails only its own test, while the other ops still run and report.
#include "devbuf.h"
#include "test.h"

#include "tslm/common.h"
#include "tslm/ops.h"
#include "tslm/rng.h"
#if defined(TSLM_BACKEND_CUDA)
#include "tslm/attention_causal.h"
#include "tslm/matmul_tiled.h"
#endif
#include "tslm_ref/ops_ref.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <string>
#include <vector>

using namespace tslm;
using test::DevBuf;

namespace {

using Vec = std::vector<real_t>;
using IVec = std::vector<int32_t>;

// ---- inputs ------------------------------------------------------------------

Vec randn(Rng& rng, size_t n, double scale = 1.0, double mean = 0.0) {
    Vec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<real_t>(mean + scale * rng.normal());
    return v;
}

Vec rand_pos(Rng& rng, size_t n, double scale) {  // values in (0, scale]
    Vec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<real_t>(scale * (1.0 - rng.uniform()));
    return v;
}

IVec rand_tokens(Rng& rng, size_t n, int V) {
    IVec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(rng.uniform_int(uint64_t(V)));
    return v;
}

// ---- comparisons -----------------------------------------------------------

// ||got - ref|| / ||ref|| over [off, off + len) of every row of width `stride`
// (stride == len: the whole vector), in double. If ||ref|| = 0, the absolute
// norm of the difference.
double rel_l2(const Vec& got, const Vec& ref, size_t stride = 0, size_t off = 0, size_t len = 0) {
    CHECK(got.size() == ref.size(), "rel_l2: size mismatch %zu vs %zu", got.size(), ref.size());
    if (stride == 0) stride = len = ref.size();
    double num = 0, den = 0;
    for (size_t r = 0; r + stride <= ref.size() && stride > 0; r += stride) {
        for (size_t i = r + off; i < r + off + len; ++i) {
            const double d = double(got[i]) - double(ref[i]);
            num += d * d;
            den += double(ref[i]) * double(ref[i]);
        }
    }
    if (!(num == num)) return std::numeric_limits<double>::infinity();  // NaN in got
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

double max_rel(const Vec& got, const Vec& ref) {  // per element |got-ref|/|ref|
    double w = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        const double r = ref[i] != 0 ? d / std::fabs(double(ref[i])) : d;
        if (!(r <= w)) w = r;  // also catches NaN
    }
    return w;
}

template <typename T>
bool bit_equal(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Worst error of one output of one op over the sweep; prints its row.
class Row {
public:
    enum Kind { REL_L2, MAX_REL, SCALAR_REL, EXACT };
    Row(const char* op, const char* output, Kind kind, double tol)
        : op_(op), output_(output), kind_(kind), tol_(tol) {}

    void add(double err, const std::string& shape) {
        ++cases_;
        if (!(err <= worst_)) {  // NaN/inf always becomes the worst
            worst_ = err;
            worst_shape_ = shape;
        }
        if (!(err <= tol_)) {
            ++failed_;
            test::report(__FILE__, __LINE__,
                         std::string(op_) + "." + output_ + " at " + shape + ": error " + fmt(err) +
                             " > tolerance " + fmt(tol_));
        }
    }
    void add_l2(const Vec& got, const Vec& ref, const std::string& shape) { add(rel_l2(got, ref), shape); }
    void add_exact(const Vec& got, const Vec& ref, const std::string& shape) {
        add(bit_equal(got, ref) ? 0.0 : std::max(rel_l2(got, ref), 1e-300), shape);
    }
    // The op under test, run twice from identical inputs, must agree bit for bit.
    void add_repeat(const Vec& first, const Vec& second, const std::string& shape) {
        ++repeat_cases_;
        if (!bit_equal(first, second)) {
            ++failed_;
            test::report(__FILE__, __LINE__,
                         std::string(op_) + "." + output_ + " at " + shape + ": two runs differ (not deterministic)");
        }
    }

    void print() const {
        const char* what = kind_ == REL_L2 ? "rel-L2" : kind_ == MAX_REL ? "max rel" : kind_ == SCALAR_REL ? "rel" : "exact";
        std::printf("    %-20s %-7s %-7s worst %-10s tol %-8s %3d cases%s  worst at %s\n", op_, output_, what,
                    fmt(worst_).c_str(), kind_ == EXACT ? "0" : fmt(tol_).c_str(), cases_,
                    repeat_cases_ ? ", repeat bit-identical" : "", worst_shape_.empty() ? "-" : worst_shape_.c_str());
        std::fflush(stdout);
    }

private:
    static std::string fmt(double x) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.2e", x);
        return b;
    }
    const char* op_;
    const char* output_;
    Kind kind_;
    double tol_;
    double worst_ = 0;
    std::string worst_shape_;
    int cases_ = 0, repeat_cases_ = 0, failed_ = 0;
};

// The rows of one op sweep, printed in declaration order when the sweep ends.
class Table {
public:
    Row& add(const char* op, const char* output, Row::Kind kind, double tol) {
        rows_.emplace_back(op, output, kind, tol);
        return rows_.back();
    }
    ~Table() {
        for (const Row& r : rows_) r.print();
    }

private:
    std::deque<Row> rows_;  // stable references
};

std::string shape(const char* fmt_str, long a, long b = -1, long c = -1, long d = -1) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), fmt_str, a, b, c, d);
    return buf;
}

// Runs one op's sweep in a child process; its stdout/stderr go to the
// terminal. The child exits 0 iff none of its checks failed.
template <typename Fn>
void run_sweep(Fn fn) {
    const int status = test::run_in_child(
        [&fn] {
            fn();
            std::fflush(nullptr);
            _exit(test::current_failures() == 0 ? 0 : 1);
        },
        nullptr);
    if (status == test::CHILD_SKIPPED) return;
    const bool ok = status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (!ok && status != -1 && WIFSIGNALED(status))
        std::printf("    (sweep aborted by signal %d; an op not implemented in this build aborts here)\n",
                    WTERMSIG(status));
    EXPECT_TRUE(ok);
}

// Debug builds (-O0 with ASan/UBSan, or nvcc -G) run the serial reference
// 10-100x slower, so there each sweep skips the cases whose work (elements,
// or multiply-adds for matmul and attention) exceeds DEBUG_WORK_CAP, as
// test_smoke and test_signoff shorten their runs in debug builds. Release
// builds (CPU and CUDA) run the whole sweep.
// TSLM_EQUIV_WORK_CAP=<work> sets the cap explicitly in any build (a positive
// number; invalid values abort). Only `make sanitize` sets it, for the
// racecheck run, whose shared-memory instrumentation makes the full sweep
// impractical (B5.3, docs/DECISIONS.md); `make test` never does, so plain
// runs keep the full sweep.
constexpr double DEBUG_WORK_CAP = double(1 << 25);
double work_cap() {
    static const double cap = [] {
        const char* s = std::getenv("TSLM_EQUIV_WORK_CAP");
        if (s != nullptr && *s != '\0') {
            char* end = nullptr;
            const double v = std::strtod(s, &end);
            CHECK(end != s && *end == '\0' && v > 0 && std::isfinite(v),
                  "TSLM_EQUIV_WORK_CAP='%s' is not a positive number", s);
            std::printf("    (TSLM_EQUIV_WORK_CAP: cases with work > %.0f skipped)\n", v);
            return v;
        }
        return std::strcmp(TSLM_BUILD_MODE, "debug") == 0 ? DEBUG_WORK_CAP : std::numeric_limits<double>::infinity();
    }();
    return cap;
}
bool skip_over_cap(double work) { return work > work_cap(); }

// Element counts for the element-wise family, reductions and AdamW: 1, odd and
// power-of-two sizes, N*C of the base preset (8192*256) and the untied base
// parameter count (the flat grads buffer that sumsq_reduce sees).
const size_t ELEM_SIZES[] = {1, 7, 64, 1000, 65537, size_t(8192) * 256, 8345088};

// ---- element-wise family (HANDOFF: GELU rel-L2 1e-6; residual bit-exact) -----

TEST(gelu_forward_backward) {
    run_sweep([] {
        Table table;
        Row& fwd = table.add("gelu_forward", "out", Row::REL_L2, 1e-6);
        Row& bwd = table.add("gelu_backward", "dinp", Row::REL_L2, 1e-6);
        Rng rng(1001);
        for (size_t n : ELEM_SIZES) {
            if (skip_over_cap(double(n))) continue;
            const std::string s = shape("n=%ld", long(n));
            const Vec x = randn(rng, n, 3.0), dout = randn(rng, n), seed = randn(rng, n);
            Vec out_ref(n, real_t(0)), dinp_ref = seed;
            ops_ref::gelu_forward(out_ref.data(), x.data(), n);
            ops_ref::gelu_backward(dinp_ref.data(), x.data(), dout.data(), n);
            DevBuf<real_t> d_x(x), d_dout(dout);
            Vec got[2], dgot[2];
            for (int rep = 0; rep < 2; ++rep) {
                DevBuf<real_t> d_out(Vec(n, real_t(-7))), d_dinp(seed);
                ops::gelu_forward(d_out.ptr(), d_x.ptr(), n);
                ops::gelu_backward(d_dinp.ptr(), d_x.ptr(), d_dout.ptr(), n);
                got[rep] = d_out.to_host();
                dgot[rep] = d_dinp.to_host();
            }
            fwd.add_l2(got[0], out_ref, s);
            fwd.add_repeat(got[0], got[1], s);
            bwd.add_l2(dgot[0], dinp_ref, s);
            bwd.add_repeat(dgot[0], dgot[1], s);
        }
    });
}

TEST(residual_forward_backward) {
    run_sweep([] {
        Table table;
        Row& fwd = table.add("residual_forward", "out", Row::EXACT, 0);
        Row& bda = table.add("residual_backward", "da", Row::EXACT, 0);
        Row& bdb = table.add("residual_backward", "db", Row::EXACT, 0);
        Rng rng(1002);
        for (size_t n : ELEM_SIZES) {
            if (skip_over_cap(double(n))) continue;
            const std::string s = shape("n=%ld", long(n));
            const Vec a = randn(rng, n), b = randn(rng, n), dout = randn(rng, n);
            const Vec da0 = randn(rng, n), db0 = randn(rng, n);
            Vec out_ref(n, real_t(0)), da_ref = da0, db_ref = db0;
            ops_ref::residual_forward(out_ref.data(), a.data(), b.data(), n);
            ops_ref::residual_backward(da_ref.data(), db_ref.data(), dout.data(), n);
            DevBuf<real_t> d_a(a), d_b(b), d_dout(dout);
            Vec got[2], gda[2], gdb[2];
            for (int rep = 0; rep < 2; ++rep) {
                DevBuf<real_t> d_out(Vec(n, real_t(-7))), d_da(da0), d_db(db0);
                ops::residual_forward(d_out.ptr(), d_a.ptr(), d_b.ptr(), n);
                ops::residual_backward(d_da.ptr(), d_db.ptr(), d_dout.ptr(), n);
                got[rep] = d_out.to_host();
                gda[rep] = d_da.to_host();
                gdb[rep] = d_db.to_host();
            }
            fwd.add_exact(got[0], out_ref, s);
            fwd.add_repeat(got[0], got[1], s);
            bda.add_exact(gda[0], da_ref, s);
            bda.add_repeat(gda[0], gda[1], s);
            bdb.add_exact(gdb[0], db_ref, s);
            bdb.add_repeat(gdb[0], gdb[1], s);
        }
    });
}

// ---- reductions, scaling, AdamW (HANDOFF: rel 1e-12; bit-exact; rel-L2 1e-6) --

TEST(sum_and_sumsq_reduce) {
    run_sweep([] {
        Table table;
        Row& sum = table.add("sum_reduce", "value", Row::SCALAR_REL, 1e-12);
        Row& sq = table.add("sumsq_reduce", "value", Row::SCALAR_REL, 1e-12);
        Rng rng(1003);
        for (size_t n : ELEM_SIZES) {
            if (skip_over_cap(double(n))) continue;
            const std::string s = shape("n=%ld", long(n));
            const Vec x = randn(rng, n, 2.0, 0.5);
            const double s_ref = ops_ref::sum_reduce(x.data(), n), q_ref = ops_ref::sumsq_reduce(x.data(), n);
            DevBuf<real_t> d_x(x);
            const double s1 = ops::sum_reduce(d_x.ptr(), n), s2 = ops::sum_reduce(d_x.ptr(), n);
            const double q1 = ops::sumsq_reduce(d_x.ptr(), n), q2 = ops::sumsq_reduce(d_x.ptr(), n);
            sum.add(std::fabs(s1 - s_ref) / std::fabs(s_ref), s);
            sum.add_repeat(Vec{real_t(0)}, Vec{s1 == s2 ? real_t(0) : real_t(1)}, s);
            sq.add(std::fabs(q1 - q_ref) / std::fabs(q_ref), s);
            sq.add_repeat(Vec{real_t(0)}, Vec{q1 == q2 ? real_t(0) : real_t(1)}, s);
        }
    });
}

TEST(scale_inplace) {
    run_sweep([] {
        Table table;
        Row& row = table.add("scale_inplace", "x", Row::EXACT, 0);
        Rng rng(1004);
        for (size_t n : ELEM_SIZES) {
            if (skip_over_cap(double(n))) continue;
            const std::string s = shape("n=%ld", long(n));
            const Vec x = randn(rng, n);
            const real_t factor = real_t(0.3712);
            Vec ref = x;
            ops_ref::scale_inplace(ref.data(), factor, n);
            Vec got[2];
            for (int rep = 0; rep < 2; ++rep) {
                DevBuf<real_t> d_x(x);
                ops::scale_inplace(d_x.ptr(), factor, n);
                got[rep] = d_x.to_host();
            }
            row.add_exact(got[0], ref, s);
            row.add_repeat(got[0], got[1], s);
        }
    });
}

TEST(adamw_step) {
    run_sweep([] {
        Table table;
        Row& rp = table.add("adamw_step", "p", Row::REL_L2, 1e-6);
        Row& rm = table.add("adamw_step", "m", Row::REL_L2, 1e-6);
        Row& rv = table.add("adamw_step", "v", Row::REL_L2, 1e-6);
        Rng rng(1005);
        const int steps[] = {1, 10, 1000};
        const real_t wds[] = {real_t(0.1), real_t(0)};
        int k = 0;
        for (size_t n : ELEM_SIZES) {
            if (skip_over_cap(double(n))) continue;
            const int step = steps[k % 3];
            const real_t wd = wds[k % 2];
            ++k;
            const std::string s = shape("n=%ld step=%ld wd=%ld/10", long(n), long(step), long(wd * 10 + real_t(0.5)));
            const Vec p0 = randn(rng, n, 0.02), g = randn(rng, n, 0.01), m0 = randn(rng, n, 0.001),
                      v0 = rand_pos(rng, n, 1e-4);
            Vec p = p0, m = m0, v = v0;
            const real_t lr = real_t(1e-3), b1 = real_t(0.9), b2 = real_t(0.95), eps = real_t(1e-8);
            ops_ref::adamw_step(p.data(), g.data(), m.data(), v.data(), n, lr, b1, b2, eps, wd, step);
            DevBuf<real_t> d_g(g);
            Vec gp[2], gm[2], gv[2];
            for (int rep = 0; rep < 2; ++rep) {
                DevBuf<real_t> d_p(p0), d_m(m0), d_v(v0);
                ops::adamw_step(d_p.ptr(), d_g.ptr(), d_m.ptr(), d_v.ptr(), n, lr, b1, b2, eps, wd, step);
                gp[rep] = d_p.to_host();
                gm[rep] = d_m.to_host();
                gv[rep] = d_v.to_host();
            }
            rp.add_l2(gp[0], p, s);
            rp.add_repeat(gp[0], gp[1], s);
            rm.add_l2(gm[0], m, s);
            rm.add_repeat(gm[0], gm[1], s);
            rv.add_l2(gv[0], v, s);
            rv.add_repeat(gv[0], gv[1], s);
        }
    });
}

// ---- embedding (forward bit-exact, HANDOFF; backward bit-exact, D-M16) -------
// The CUDA backward groups rows by token with a bitonic sort (M3.5) and adds
// each token's rows in increasing n, serial's order, so dwte and dwpe must be
// bit-identical to serial (tighter than HANDOFF's 1e-6, docs/DECISIONS.md).

TEST(embedding_forward_backward) {
    run_sweep([] {
        Table table;
        Row& fwd = table.add("embedding_forward", "out", Row::EXACT, 0);
        Row& bwte = table.add("embedding_backward", "dwte", Row::EXACT, 0);
        Row& bwpe = table.add("embedding_backward", "dwpe", Row::EXACT, 0);
        // (B, T, C, V): V = 32 forces many repeated tokens, V = 1 one segment
        // of all N rows, V = 2 two long interleaved ones; N = 1, 7, 64; N =
        // 1025, 3000, 4097 (not powers of two: padded sort, one and several
        // 2048-key tiles plus global merges); the smoke, small and base
        // batches (N = 128, 8192, 8192); N = 65536, the sort scratch cap.
        const int shapes[][4] = {{1, 1, 16, 32},     {1, 7, 16, 32},        {2, 32, 32, 32},
                                 {1, 1025, 16, 1},   {3, 1000, 16, 2},      {1, 4097, 8, 32},
                                 {4, 32, 32, 10000}, {32, 256, 128, 10000}, {32, 256, 256, 10000},
                                 {16, 4096, 8, 32}};
        Rng rng(1006);
        for (const auto& sh : shapes) {
            const int B = sh[0], T = sh[1], C = sh[2], V = sh[3];
            const std::string s = shape("B=%ld T=%ld C=%ld V=%ld", B, T, C, V);
            const size_t N = size_t(B) * T;
            if (skip_over_cap(double(N) * C)) continue;
            const IVec tok = rand_tokens(rng, N, V);
            const Vec wte = randn(rng, size_t(V) * C), wpe = randn(rng, size_t(T) * C), dout = randn(rng, N * C);
            const Vec dwte0 = randn(rng, size_t(V) * C), dwpe0 = randn(rng, size_t(T) * C);
            Vec out_ref(N * C), dwte_ref = dwte0, dwpe_ref = dwpe0;
            ops_ref::embedding_forward(out_ref.data(), tok.data(), wte.data(), wpe.data(), B, T, C);
            ops_ref::embedding_backward(dwte_ref.data(), dwpe_ref.data(), dout.data(), tok.data(), B, T, C);
            DevBuf<int32_t> d_tok(tok);
            DevBuf<real_t> d_wte(wte), d_wpe(wpe), d_dout(dout);
            Vec got[2], gte[2], gpe[2];
            for (int rep = 0; rep < 2; ++rep) {
                DevBuf<real_t> d_out(Vec(N * C, real_t(-7))), d_dwte(dwte0), d_dwpe(dwpe0);
                ops::embedding_forward(d_out.ptr(), d_tok.ptr(), d_wte.ptr(), d_wpe.ptr(), B, T, C);
                ops::embedding_backward(d_dwte.ptr(), d_dwpe.ptr(), d_dout.ptr(), d_tok.ptr(), B, T, C);
                got[rep] = d_out.to_host();
                gte[rep] = d_dwte.to_host();
                gpe[rep] = d_dwpe.to_host();
            }
            fwd.add_exact(got[0], out_ref, s);
            fwd.add_repeat(got[0], got[1], s);
            bwte.add_l2(gte[0], dwte_ref, s);
            bwte.add_repeat(gte[0], gte[1], s);
            bwpe.add_l2(gpe[0], dwpe_ref, s);
            bwpe.add_repeat(gpe[0], gpe[1], s);
        }
    });
}

// Tied model (model_backward): the output head's matmul_backward writes its dW
// into dwte before embedding_backward adds the token rows. dwte is seeded with
// this build's head gradient (copied to both sides), then embedding_backward
// must add to it bit-exactly vs serial, never overwrite it.
TEST(embedding_backward_tied_head) {
    run_sweep([] {
        Table table;
        Row& tied = table.add("embedding_backward", "dwte+hd", Row::EXACT, 0);
        const int shapes[][4] = {{4, 32, 32, 10000}, {2, 256, 128, 10000}};  // (B, T, C, V)
        Rng rng(1016);
        for (const auto& sh : shapes) {
            const int B = sh[0], T = sh[1], C = sh[2], V = sh[3];
            const std::string s = shape("B=%ld T=%ld C=%ld V=%ld", B, T, C, V);
            const size_t N = size_t(B) * T;
            if (skip_over_cap(double(N) * C * V)) continue;
            const IVec tok = rand_tokens(rng, N, V);
            const Vec wte = randn(rng, size_t(V) * C), x = randn(rng, N * C), dlogits = randn(rng, N * size_t(V), 1e-2);
            const Vec dout = randn(rng, N * C), dwpe0 = randn(rng, size_t(T) * C);
            DevBuf<int32_t> d_tok(tok);
            DevBuf<real_t> d_wte(wte), d_x(x), d_dlogits(dlogits), d_dout(dout);
            // The head gradient of this build, into a zeroed dwte.
            DevBuf<real_t> d_head(Vec(size_t(V) * C, real_t(0))), d_dx(Vec(N * C, real_t(0)));
            ops::matmul_backward(d_dx.ptr(), d_head.ptr(), nullptr, d_dlogits.ptr(), d_x.ptr(), d_wte.ptr(),
                                 static_cast<int>(N), C, V);
            const Vec head = d_head.to_host();
            Vec ref = head, ref_pe = dwpe0;
            ops_ref::embedding_backward(ref.data(), ref_pe.data(), dout.data(), tok.data(), B, T, C);
            Vec got[2];
            for (int rep = 0; rep < 2; ++rep) {
                DevBuf<real_t> d_dwte(head), d_dwpe(dwpe0);
                ops::embedding_backward(d_dwte.ptr(), d_dwpe.ptr(), d_dout.ptr(), d_tok.ptr(), B, T, C);
                got[rep] = d_dwte.to_host();
            }
            tied.add_exact(got[0], ref, s);
            tied.add_repeat(got[0], got[1], s);
        }
    });
}

#if defined(TSLM_BACKEND_CUDA)
// The token sort's scratch holds EMBEDDING_SORT_MAX_ROWS = 65,536 keys
// (src/backend/cuda_internal.h); one row more must abort with the cap named,
// never write past the scratch. (N = 65,536 itself is in the sweep above.)
TEST(embedding_backward_scratch_cap) {
    std::string err;
    EXPECT_TRUE(test::dies_with_abort(
        [] {
            const int B = 1, T = 65537, C = 1;
            DevBuf<int32_t> d_tok(IVec(size_t(T), 0));
            DevBuf<real_t> d_dwte(Vec(1, real_t(0))), d_dwpe(Vec(size_t(T), real_t(0))),
                d_dout(Vec(size_t(T), real_t(1)));
            ops::embedding_backward(d_dwte.ptr(), d_dwpe.ptr(), d_dout.ptr(), d_tok.ptr(), B, T, C);
        },
        &err));
    EXPECT_TRUE(err.find("exceed the embedding sort scratch cap of 65536 rows") != std::string::npos);
}
#endif

// ---- LayerNorm (HANDOFF: forward rel-L2 1e-6 each; backward 1e-5 each) -------

TEST(layernorm_forward_backward) {
    run_sweep([] {
        Table table;
        Row& fo = table.add("layernorm_forward", "out", Row::REL_L2, 1e-6);
        Row& fm = table.add("layernorm_forward", "mean", Row::REL_L2, 1e-6);
        Row& fr = table.add("layernorm_forward", "rstd", Row::REL_L2, 1e-6);
        Row& bi = table.add("layernorm_backward", "dinp", Row::REL_L2, 1e-5);
        Row& bg = table.add("layernorm_backward", "dgamma", Row::REL_L2, 1e-5);
        Row& bb = table.add("layernorm_backward", "dbeta", Row::REL_L2, 1e-5);
        Rng rng(1007);
        for (int N : {1, 7, 64, 8192}) {
            for (int C : {16, 32, 128, 256}) {
                if (skip_over_cap(double(N) * C)) continue;
                const std::string s = shape("N=%ld C=%ld", N, C);
                const size_t NC = size_t(N) * C;
                // Non-zero row means (3) exercise the mean subtraction.
                const Vec x = randn(rng, NC, 2.0, 3.0), gamma = randn(rng, C, 0.5, 1.0), beta = randn(rng, C, 0.5),
                          dout = randn(rng, NC);
                const Vec dinp0 = randn(rng, NC), dg0 = randn(rng, C), db0 = randn(rng, C);
                Vec out_ref(NC), mean_ref(N), rstd_ref(N), dinp_ref = dinp0, dg_ref = dg0, db_ref = db0;
                ops_ref::layernorm_forward(out_ref.data(), mean_ref.data(), rstd_ref.data(), x.data(), gamma.data(),
                                           beta.data(), N, C);
                ops_ref::layernorm_backward(dinp_ref.data(), dg_ref.data(), db_ref.data(), dout.data(), x.data(),
                                            gamma.data(), mean_ref.data(), rstd_ref.data(), N, C);
                // Backward on both sides uses the reference forward's saved
                // mean/rstd, so the backward rows measure backward only.
                DevBuf<real_t> d_x(x), d_gamma(gamma), d_beta(beta), d_dout(dout), d_mean_ref(mean_ref),
                    d_rstd_ref(rstd_ref);
                Vec go[2], gm[2], gr[2], gi[2], gg[2], gb[2];
                for (int rep = 0; rep < 2; ++rep) {
                    DevBuf<real_t> d_out(Vec(NC, real_t(-7))), d_mean(Vec(N, real_t(-7))), d_rstd(Vec(N, real_t(-7)));
                    DevBuf<real_t> d_dinp(dinp0), d_dg(dg0), d_db(db0);
                    ops::layernorm_forward(d_out.ptr(), d_mean.ptr(), d_rstd.ptr(), d_x.ptr(), d_gamma.ptr(),
                                           d_beta.ptr(), N, C);
                    ops::layernorm_backward(d_dinp.ptr(), d_dg.ptr(), d_db.ptr(), d_dout.ptr(), d_x.ptr(),
                                            d_gamma.ptr(), d_mean_ref.ptr(), d_rstd_ref.ptr(), N, C);
                    go[rep] = d_out.to_host();
                    gm[rep] = d_mean.to_host();
                    gr[rep] = d_rstd.to_host();
                    gi[rep] = d_dinp.to_host();
                    gg[rep] = d_dg.to_host();
                    gb[rep] = d_db.to_host();
                }
                fo.add_l2(go[0], out_ref, s);
                fo.add_repeat(go[0], go[1], s);
                fm.add_l2(gm[0], mean_ref, s);
                fm.add_repeat(gm[0], gm[1], s);
                fr.add_l2(gr[0], rstd_ref, s);
                fr.add_repeat(gr[0], gr[1], s);
                bi.add_l2(gi[0], dinp_ref, s);
                bi.add_repeat(gi[0], gi[1], s);
                bg.add_l2(gg[0], dg_ref, s);
                bg.add_repeat(gg[0], gg[1], s);
                bb.add_l2(gb[0], db_ref, s);
                bb.add_repeat(gb[0], gb[1], s);
            }
        }
    });
}

// ---- matmul (HANDOFF: rel-L2 1e-5 for out and for each backward output) ------

// The sweep is shared by ops::matmul_* and, in the CUDA build, the bespoke
// tiled GEMM's tiled::matmul_* (B2.3, not used by the model): fwd and bwd have
// the ops.h signatures; both runs see the same cases and inputs (seed 1008).
template <class Fwd, class Bwd>
void matmul_sweep(const char* fwd_name, const char* bwd_name, Fwd fwd, Bwd bwd) {
    run_sweep([&] {
        Table table;
        Row& fo = table.add(fwd_name, "out", Row::REL_L2, 1e-5);
        Row& bi = table.add(bwd_name, "dinp", Row::REL_L2, 1e-5);
        Row& bw = table.add(bwd_name, "dW", Row::REL_L2, 1e-5);
        Row& bb = table.add(bwd_name, "dbias", Row::REL_L2, 1e-5);
        // (C, OC, bias): qkv, attention projection, MLP up and down of the
        // smoke (32), small (128) and base (256) presets, then the bias-free
        // OC = 10,000 heads.
        const int layers[][3] = {{32, 96, 1},   {32, 32, 1},   {32, 128, 1},  {128, 32, 1},
                                 {128, 384, 1}, {128, 128, 1}, {128, 512, 1}, {512, 128, 1},
                                 {256, 768, 1}, {256, 256, 1}, {256, 1024, 1}, {1024, 256, 1},
                                 {32, 10000, 0}, {128, 10000, 0}, {256, 10000, 0}};
        Rng rng(1008);
        for (const auto& l : layers) {
            const int C = l[0], OC = l[1];
            const bool has_bias = l[2] != 0;
            for (int N : {1, 7, 64, 8192}) {
                // Cap: the OC = 10,000 heads at N = 8192 run only for the base
                // head (C = 256), the shape base training uses.
                if (N == 8192 && OC == 10000 && C != 256) continue;
                if (skip_over_cap(double(N) * C * OC)) continue;
                const std::string s = shape(has_bias ? "N=%ld C=%ld OC=%ld bias" : "N=%ld C=%ld OC=%ld", N, C, OC);
                const size_t NC = size_t(N) * C, NO = size_t(N) * OC, OCC = size_t(OC) * C;
                const Vec inp = randn(rng, NC), W = randn(rng, OCC, 0.05), bias = randn(rng, OC, 0.1),
                          dout = randn(rng, NO);
                // Seeds of about the size of the increments (dinp: ~0.05 sqrt(OC)), so
                // the comparison sees the accumulated part, and an overwrite
                // (= instead of +=) leaves an error of order 1.
                const Vec dinp0 = randn(rng, NC, 0.1), dW0 = randn(rng, OCC), db0 = randn(rng, OC);
                const real_t* bias_h = has_bias ? bias.data() : nullptr;
                Vec out_ref(NO), dinp_ref = dinp0, dW_ref = dW0, db_ref = db0;
                ops_ref::matmul_forward(out_ref.data(), inp.data(), W.data(), bias_h, N, C, OC);
                ops_ref::matmul_backward(dinp_ref.data(), dW_ref.data(), has_bias ? db_ref.data() : nullptr,
                                         dout.data(), inp.data(), W.data(), N, C, OC);
                DevBuf<real_t> d_inp(inp), d_W(W), d_bias(bias), d_dout(dout);
                Vec go[2], gi[2], gw[2], gb[2];
                for (int rep = 0; rep < 2; ++rep) {
                    DevBuf<real_t> d_out(Vec(NO, real_t(-7))), d_dinp(dinp0), d_dW(dW0), d_db(db0);
                    fwd(d_out.ptr(), d_inp.ptr(), d_W.ptr(), has_bias ? d_bias.ptr() : nullptr, N, C, OC);
                    bwd(d_dinp.ptr(), d_dW.ptr(), has_bias ? d_db.ptr() : nullptr, d_dout.ptr(), d_inp.ptr(),
                        d_W.ptr(), N, C, OC);
                    go[rep] = d_out.to_host();
                    gi[rep] = d_dinp.to_host();
                    gw[rep] = d_dW.to_host();
                    gb[rep] = d_db.to_host();
                }
                fo.add_l2(go[0], out_ref, s);
                fo.add_repeat(go[0], go[1], s);
                bi.add_l2(gi[0], dinp_ref, s);
                bi.add_repeat(gi[0], gi[1], s);
                bw.add_l2(gw[0], dW_ref, s);
                bw.add_repeat(gw[0], gw[1], s);
                // dbias == nullptr: the seed must come back untouched.
                if (has_bias) bb.add_l2(gb[0], db_ref, s);
                else bb.add_exact(gb[0], db0, s);
                bb.add_repeat(gb[0], gb[1], s);
            }
        }
    });
}

TEST(matmul_forward_backward) {
    matmul_sweep("matmul_forward", "matmul_backward", ops::matmul_forward, ops::matmul_backward);
}

#if defined(TSLM_BACKEND_CUDA)
// B2.3 (optional): the bespoke tiled GEMM against the serial kernels, same
// tolerances. CUDA build only: the tiled GEMM does not exist in CPU builds.
TEST(matmul_tiled_forward_backward) {
    matmul_sweep("tiled_matmul_fwd", "tiled_matmul_bwd", tiled::matmul_forward, tiled::matmul_backward);
}
#endif

// ---- attention (HANDOFF: out, att rel-L2 1e-5; dqkv slices rel-L2 1e-5) ------

// Forward and backward are separate sweeps, so each op's rows pass or fail on
// their own (B4.1 lands the forward, B4.2 the backward). Both sweeps use the
// same cases and seed, so they see the same qkv.
struct AttCase {
    int B, T, C, NH;
};
// (C, NH) of the smoke, small and base presets; T in {1, 7, 8, 32, 256}; B = 3
// for short T, B = 4 at T = 256, plus the full base batch (B = 32, T = 256,
// C = 256, NH = 8).
std::vector<AttCase> attention_cases() {
    const int heads[][2] = {{32, 2}, {128, 4}, {256, 8}};
    std::vector<AttCase> cases;
    for (const auto& h : heads)
        for (int T : {1, 7, 8, 32, 256}) cases.push_back({T == 256 ? 4 : 3, T, h[0], h[1]});
    cases.push_back({32, 256, 256, 8});
    return cases;
}

// fwd has the signature of ops::attention_forward (the cuBLAS op, or the B6.3
// causal-tile causal::attention_forward).
template <class Fwd>
void attention_fwd_sweep(const char* name, Fwd fwd) {
    run_sweep([&] {
        Table table;
        Row& fo = table.add(name, "out", Row::REL_L2, 1e-5);
        Row& fa = table.add(name, "att", Row::REL_L2, 1e-5);
        Row& fz = table.add(name, "att_up", Row::EXACT, 0);  // upper triangle exactly 0
        Rng rng(1009);
        for (const AttCase& c : attention_cases()) {
            const int B = c.B, T = c.T, C = c.C, NH = c.NH;
            if (skip_over_cap(double(B) * T * T * C)) continue;
            const std::string s = shape("B=%ld T=%ld C=%ld NH=%ld", B, T, C, NH);
            const size_t BT = size_t(B) * T, Q3 = BT * 3 * C, A = size_t(B) * NH * T * T;
            const Vec qkv = randn(rng, Q3), dout = randn(rng, BT * C), dqkv0 = randn(rng, Q3, 0.1);
            (void)dout;  // drawn to keep the rng stream equal to the backward sweep's
            (void)dqkv0;
            Vec out_ref(BT * C), att_ref(A);
            ops_ref::attention_forward(out_ref.data(), att_ref.data(), qkv.data(), B, T, C, NH);
            DevBuf<real_t> d_qkv(qkv);
            Vec go[2], ga[2];
            for (int rep = 0; rep < 2; ++rep) {
                // NaN-filled outputs: every element must be written.
                const real_t nan = std::numeric_limits<real_t>::quiet_NaN();
                DevBuf<real_t> d_out(Vec(BT * C, nan)), d_att(Vec(A, nan));
                fwd(d_out.ptr(), d_att.ptr(), d_qkv.ptr(), B, T, C, NH);
                go[rep] = d_out.to_host();
                ga[rep] = d_att.to_host();
            }
            fo.add_l2(go[0], out_ref, s);
            fo.add_repeat(go[0], go[1], s);
            fa.add_l2(ga[0], att_ref, s);
            fa.add_repeat(ga[0], ga[1], s);
            bool upper_zero = true;
            for (size_t r = 0; r < size_t(B) * NH; ++r)
                for (int t = 0; t < T; ++t)
                    for (int t2 = t + 1; t2 < T; ++t2) upper_zero = upper_zero && ga[0][(r * T + t) * T + t2] == real_t(0);
            fz.add(upper_zero ? 0.0 : 1.0, s);
        }
    });
}

template <class Bwd>
void attention_bwd_sweep(const char* name, Bwd bwd) {
    run_sweep([&] {
        Table table;
        Row& bq = table.add(name, "dQ", Row::REL_L2, 1e-5);
        Row& bk = table.add(name, "dK", Row::REL_L2, 1e-5);
        Row& bv = table.add(name, "dV", Row::REL_L2, 1e-5);
        Rng rng(1009);
        for (const AttCase& c : attention_cases()) {
            const int B = c.B, T = c.T, C = c.C, NH = c.NH;
            if (skip_over_cap(double(B) * T * T * C)) continue;
            const std::string s = shape("B=%ld T=%ld C=%ld NH=%ld", B, T, C, NH);
            const size_t BT = size_t(B) * T, Q3 = BT * 3 * C, A = size_t(B) * NH * T * T;
            const Vec qkv = randn(rng, Q3), dout = randn(rng, BT * C), dqkv0 = randn(rng, Q3, 0.1);
            Vec out_ref(BT * C), att_ref(A), dqkv_ref = dqkv0;
            // Scratch is workspace with undefined contents: NaN on both sides,
            // so reading it before writing shows up.
            Vec scratch(A, std::numeric_limits<real_t>::quiet_NaN());
            ops_ref::attention_forward(out_ref.data(), att_ref.data(), qkv.data(), B, T, C, NH);
            ops_ref::attention_backward(dqkv_ref.data(), scratch.data(), dout.data(), qkv.data(), att_ref.data(), B,
                                        T, C, NH);
            // Backward on both sides reads the reference forward's att.
            DevBuf<real_t> d_qkv(qkv), d_dout(dout), d_att_ref(att_ref);
            Vec gd[2];
            for (int rep = 0; rep < 2; ++rep) {
                DevBuf<real_t> d_dqkv(dqkv0), d_scratch(Vec(A, std::numeric_limits<real_t>::quiet_NaN()));
                bwd(d_dqkv.ptr(), d_scratch.ptr(), d_dout.ptr(), d_qkv.ptr(), d_att_ref.ptr(), B,
                                        T, C, NH);
                gd[rep] = d_dqkv.to_host();
            }
            const size_t W3 = size_t(3) * C;
            bq.add(rel_l2(gd[0], dqkv_ref, W3, 0, C), s);
            bk.add(rel_l2(gd[0], dqkv_ref, W3, C, C), s);
            bv.add(rel_l2(gd[0], dqkv_ref, W3, 2 * size_t(C), C), s);
            bq.add_repeat(gd[0], gd[1], s);
        }
    });
}

TEST(attention_forward) { attention_fwd_sweep("attention_forward", ops::attention_forward); }
TEST(attention_backward) { attention_bwd_sweep("attention_backward", ops::attention_backward); }

#if defined(TSLM_BACKEND_CUDA)
// B6.3 (optional): the causal-tile attention (include/tslm/attention_causal.h)
// against the serial kernels, same cases and tolerances, including the
// exact-zero upper triangle of att (its skipped tiles are written only by the
// softmax kernel) and the NaN-filled out/att/scratch. CUDA build only.
TEST(causal_attention_forward) { attention_fwd_sweep("causal_attention_forward", causal::attention_forward); }
TEST(causal_attention_backward) { attention_bwd_sweep("causal_attention_backward", causal::attention_backward); }
#endif

#if defined(TSLM_ATTENTION_CAUSAL)
// M3.6 (D-M17): in an ATTENTION=causal build, ops::attention_* ARE the
// causal-tile products: out, att and dqkv bit-identical to causal::attention_*
// on the same inputs (the sweeps above then check both against serial).
TEST(attention_causal_build_wiring) {
    const int cases[][4] = {{3, 7, 32, 2}, {2, 256, 128, 4}};
    const auto same = [](const Vec& a, const Vec& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(real_t)) == 0;
    };
    Rng rng(2027);
    for (const auto& c : cases) {
        const int B = c[0], T = c[1], C = c[2], NH = c[3];
        const size_t BT = size_t(B) * T, Q3 = BT * 3 * C, A = size_t(B) * NH * T * T;
        const Vec qkv = randn(rng, Q3), dout = randn(rng, BT * C), dqkv0 = randn(rng, Q3, 0.1);
        DevBuf<real_t> d_qkv(qkv), d_dout(dout);
        Vec out[2], att[2], dqkv[2];
        for (int k = 0; k < 2; ++k) {
            DevBuf<real_t> d_out{Vec(BT * C)}, d_att{Vec(A)}, d_dqkv{dqkv0}, d_scratch{Vec(A)};
            if (k == 0) {
                ops::attention_forward(d_out.ptr(), d_att.ptr(), d_qkv.ptr(), B, T, C, NH);
                ops::attention_backward(d_dqkv.ptr(), d_scratch.ptr(), d_dout.ptr(), d_qkv.ptr(), d_att.ptr(), B, T,
                                        C, NH);
            } else {
                causal::attention_forward(d_out.ptr(), d_att.ptr(), d_qkv.ptr(), B, T, C, NH);
                causal::attention_backward(d_dqkv.ptr(), d_scratch.ptr(), d_dout.ptr(), d_qkv.ptr(), d_att.ptr(), B,
                                           T, C, NH);
            }
            out[k] = d_out.to_host();
            att[k] = d_att.to_host();
            dqkv[k] = d_dqkv.to_host();
        }
        std::printf("    B=%d T=%d C=%d NH=%d: ops:: vs causal:: out/att/dqkv bit-identical: %d/%d/%d\n", B, T, C, NH,
                    int(same(out[0], out[1])), int(same(att[0], att[1])), int(same(dqkv[0], dqkv[1])));
        EXPECT_TRUE(same(out[0], out[1]));
        EXPECT_TRUE(same(att[0], att[1]));
        EXPECT_TRUE(same(dqkv[0], dqkv[1]));
    }
}
#endif

// ---- softmax + cross-entropy (HANDOFF: losses max rel 1e-6; probs and
// dlogits rel-L2 1e-6) --------------------------------------------------------

TEST(softmax_xent_forward_backward) {
    run_sweep([] {
        Table table;
        Row& fp = table.add("softmax_xent_forward", "probs", Row::REL_L2, 1e-6);
        Row& fl = table.add("softmax_xent_forward", "losses", Row::MAX_REL, 1e-6);
        Row& bd = table.add("softmax_xent_backward", "dlogits", Row::REL_L2, 1e-6);
        Rng rng(1010);
        for (int V : {32, 10000}) {
            for (int N : {1, 7, 64, 1024, 8192}) {
                // Cap: N = 8192 only for V = 32. At V = 10,000 one [8192, V]
                // tensor is 328 MB and this sweep holds about a dozen.
                if (N == 8192 && V == 10000) continue;
                if (skip_over_cap(double(N) * V)) continue;
                const std::string s = shape("N=%ld V=%ld", N, V);
                const size_t NV = size_t(N) * V;
                Vec logits = randn(rng, NV, 3.0);
                // Odd rows are offset by +50: without the max subtraction
                // exp(50 + x) overflows float, and the probabilities stay
                // spread (not one-hot), so every entry is compared.
                for (int n = 1; n < N; n += 2)
                    for (int v = 0; v < V; ++v) logits[size_t(n) * V + v] += real_t(50);
                const IVec tgt = rand_tokens(rng, size_t(N), V);
                // Seed of the increments' size: ||(p - onehot)/N|| ~ 1/sqrt(N).
                const Vec dl0 = randn(rng, NV, 0.5 / (double(N) * std::sqrt(double(V))));
                Vec probs_ref(NV), losses_ref(N), dl_ref = dl0;
                ops_ref::softmax_xent_forward(probs_ref.data(), losses_ref.data(), logits.data(), tgt.data(), N, V);
                ops_ref::softmax_xent_backward(dl_ref.data(), probs_ref.data(), tgt.data(), N, V);
                DevBuf<real_t> d_logits(logits), d_probs_ref(probs_ref);
                DevBuf<int32_t> d_tgt(tgt);
                Vec gp[2], gl[2], gd[2];
                for (int rep = 0; rep < 2; ++rep) {
                    DevBuf<real_t> d_probs(Vec(NV, real_t(-7))), d_losses(Vec(N, real_t(-7))), d_dl(dl0);
                    ops::softmax_xent_forward(d_probs.ptr(), d_losses.ptr(), d_logits.ptr(), d_tgt.ptr(), N, V);
                    // Backward on both sides reads the reference forward's probs.
                    ops::softmax_xent_backward(d_dl.ptr(), d_probs_ref.ptr(), d_tgt.ptr(), N, V);
                    gp[rep] = d_probs.to_host();
                    gl[rep] = d_losses.to_host();
                    gd[rep] = d_dl.to_host();
                }
                fp.add_l2(gp[0], probs_ref, s);
                fp.add_repeat(gp[0], gp[1], s);
                fl.add(max_rel(gl[0], losses_ref), s);
                fl.add_repeat(gl[0], gl[1], s);
                bd.add_l2(gd[0], dl_ref, s);
                bd.add_repeat(gd[0], gd[1], s);
            }
        }
    });
}

}  // namespace

TEST_MAIN()
