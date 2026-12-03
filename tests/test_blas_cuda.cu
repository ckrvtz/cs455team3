// test_blas_cuda.cu: the row-major cuBLAS wrappers of src/ops/blas_cuda.cuh
// (ROADMAP_CUDA.md B2.1, §5.4). CUDA build only: the wrappers do not exist in
// the CPU build (docs/DECISIONS.md, B2.1), so the Makefile adds
// tests/test_*_cuda.cu files to the suite only when BACKEND=cuda.
//
// Every product is checked against a host reference computed in double from
// the same real_t inputs, written from the row-major definition
//   C[r,c] = alpha * sum_k op(A)[r,k] op(B)[k,c] + beta * C0[r,c]
// independently of the column-major mapping under test:
//   gemm_rm_all_cases   gemm_rm over non-square shapes (including 1 in every
//                       dimension), all four transpose combinations, leading
//                       dimensions larger than the minimum, and three
//                       (alpha, beta) cases: (1, 0) with C pre-filled with NaN
//                       (beta = 0 must not read C), (1, 1) accumulation into
//                       a non-zero C, and (0.5, -2).
//   gemm_rm_strided_batched_all_cases  the same for 3 matrices with gaps
//                       between them.
//   matmul_products     the three ops.h matmul products of the §5.4 table,
//                       each against its own hand-written loop.
//   repeat_is_bit_identical  the same call twice gives the same bits (D-B3).
// Elements outside the product (the padding columns ldc > N, and the gaps
// between batched matrices) must keep their exact original bits.
// Tolerance: rel-L2 over each product <= 1e-6 (float) / 1e-13 (double); the
// sums have K <= 37 terms of size ~1.
#include "devbuf.h"
#include "test.h"

#include "tslm/common.h"
#include "tslm/rng.h"

#include "../src/ops/blas_cuda.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace tslm;
using test::DevBuf;

namespace {

using Vec = std::vector<real_t>;
constexpr double TOL = REAL_IS_DOUBLE ? 1e-13 : 1e-6;

Vec randn(Rng& rng, size_t n) {
    Vec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<real_t>(rng.normal());
    return v;
}

struct Shape {
    int M, N, K;
};
const Shape SHAPES[] = {{3, 5, 7}, {1, 9, 4}, {6, 1, 5}, {5, 4, 1}, {1, 1, 1}, {13, 7, 37}, {64, 33, 17}};

// One row-major product of the batch: its operands start at A, B, C.
struct Gemm {
    bool ta, tb;
    int M, N, K, lda, ldb, ldc;
    double alpha, beta;
};

// Reference for one matrix of the batch: C_ref = alpha op(A) op(B) + beta C0
// over the [M,N] region only.
void reference(const Gemm& g, const real_t* A, const real_t* B, const real_t* C0, std::vector<double>* out) {
    out->assign(size_t(g.M) * g.N, 0.0);
    for (int r = 0; r < g.M; ++r)
        for (int c = 0; c < g.N; ++c) {
            double s = 0;
            for (int k = 0; k < g.K; ++k) {
                const double a = g.ta ? A[size_t(k) * g.lda + r] : A[size_t(r) * g.lda + k];
                const double b = g.tb ? B[size_t(c) * g.ldb + k] : B[size_t(k) * g.ldb + c];
                s += a * b;
            }
            double v = g.alpha * s;
            if (g.beta != 0) v += g.beta * double(C0[size_t(r) * g.ldc + c]);
            (*out)[size_t(r) * g.N + c] = v;
        }
}

// rel-L2 of the [M,N] region of one matrix C (leading dimension ldc) vs ref;
// infinity if C holds a NaN there (e.g. beta = 0 read the NaN-filled C).
double rel_l2(const real_t* C, const std::vector<double>& ref, const Gemm& g) {
    double num = 0, den = 0;
    for (int r = 0; r < g.M; ++r)
        for (int c = 0; c < g.N; ++c) {
            const double want = ref[size_t(r) * g.N + c], got = C[size_t(r) * g.ldc + c];
            num += (got - want) * (got - want);
            den += want * want;
        }
    if (!(num == num)) return std::numeric_limits<double>::infinity();  // NaN read from C
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::string describe(const Gemm& g, int batch) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "M=%d N=%d K=%d ta=%d tb=%d lda=%d ldb=%d ldc=%d alpha=%g beta=%g batch=%d", g.M,
                  g.N, g.K, int(g.ta), int(g.tb), g.lda, g.ldb, g.ldc, g.alpha, g.beta, batch);
    return buf;
}

// Runs one (batched when batch > 1) case through the wrapper and checks it.
// Returns the worst rel-L2 (for the summary line).
double run_case(Rng& rng, const Shape& s, bool ta, bool tb, double alpha, double beta, int batch, bool batched_api) {
    Gemm g{ta, tb, s.M, s.N, s.K, 0, 0, 0, alpha, beta};
    // Leading dimensions 3 above the minimum: a swapped ld cannot pass.
    g.lda = (ta ? s.M : s.K) + 3;
    g.ldb = (tb ? s.K : s.N) + 3;
    g.ldc = s.N + 3;
    const size_t a_rows = ta ? s.K : s.M, b_rows = tb ? s.N : s.K;
    // Per-matrix storage plus a gap of 5 elements before the next one.
    const long long sa = (long long)(a_rows * g.lda) + 5, sb = (long long)(b_rows * g.ldb) + 5,
                    sc = (long long)(size_t(s.M) * g.ldc) + 5;
    const Vec A = randn(rng, size_t(sa) * batch), B = randn(rng, size_t(sb) * batch);
    Vec C0 = randn(rng, size_t(sc) * batch);
    if (beta == 0)  // beta = 0 must not read C: fill the product region with NaN
        for (int i = 0; i < batch; ++i)
            for (int r = 0; r < s.M; ++r)
                for (int c = 0; c < s.N; ++c)
                    C0[size_t(i) * sc + size_t(r) * g.ldc + c] = std::numeric_limits<real_t>::quiet_NaN();
    DevBuf<real_t> dA(A), dB(B), dC(C0);
    const real_t al = static_cast<real_t>(alpha), be = static_cast<real_t>(beta);
    if (batched_api)
        cuda::gemm_rm_strided_batched(ta, tb, s.M, s.N, s.K, al, dA.ptr(), g.lda, sa, dB.ptr(), g.ldb, sb, be,
                                      dC.ptr(), g.ldc, sc, batch);
    else
        cuda::gemm_rm(ta, tb, s.M, s.N, s.K, al, dA.ptr(), g.lda, dB.ptr(), g.ldb, be, dC.ptr(), g.ldc);
    const Vec C = dC.to_host();

    double worst = 0;
    std::vector<char> in_product(C.size(), 0);
    for (int i = 0; i < batch; ++i) {
        std::vector<double> ref;
        reference(g, A.data() + size_t(i) * sa, B.data() + size_t(i) * sb, C0.data() + size_t(i) * sc, &ref);
        const double e = rel_l2(C.data() + size_t(i) * sc, ref, g);
        worst = e > worst ? e : worst;
        if (!(e <= TOL)) {
            char buf[320];
            std::snprintf(buf, sizeof(buf), "%s matrix %d: rel-L2 %.3e > %.0e", describe(g, batch).c_str(), i, e,
                          TOL);
            test::report(__FILE__, __LINE__, buf);
        }
        for (int r = 0; r < s.M; ++r)
            for (int c = 0; c < s.N; ++c) in_product[size_t(i) * sc + size_t(r) * g.ldc + c] = 1;
    }
    size_t touched = 0;
    for (size_t j = 0; j < C.size(); ++j)
        if (!in_product[j] && std::memcmp(&C[j], &C0[j], sizeof(real_t)) != 0) ++touched;
    if (touched) {
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s: %zu elements outside the product were modified",
                      describe(g, batch).c_str(), touched);
        test::report(__FILE__, __LINE__, buf);
    }
    return worst;
}

void sweep(bool batched_api) {
    Rng rng(batched_api ? 2102 : 2101);
    const double ab[][2] = {{1, 0}, {1, 1}, {0.5, -2}};
    double worst = 0;
    int n = 0;
    for (const Shape& s : SHAPES)
        for (int t = 0; t < 4; ++t)
            for (const auto& x : ab) {
                const double e = run_case(rng, s, t & 1, t & 2, x[0], x[1], batched_api ? 3 : 1, batched_api);
                worst = e > worst ? e : worst;
                ++n;
            }
    std::printf("    %d cases, worst rel-L2 %.3e (tolerance %.0e)\n", n, worst, TOL);
}

}  // namespace

TEST(gemm_rm_all_cases) { sweep(false); }

TEST(gemm_rm_strided_batched_all_cases) { sweep(true); }

// The three ops.h matmul products (ROADMAP_CUDA §5.4 table), as B2.2 will
// call them, each against its own loop. N=7, C=16, OC=10 (all different).
TEST(matmul_products) {
    const int N = 7, C = 16, OC = 10;
    Rng rng(2103);
    const Vec inp = randn(rng, size_t(N) * C), W = randn(rng, size_t(OC) * C), dout = randn(rng, size_t(N) * OC);
    const Vec dinp0 = randn(rng, size_t(N) * C), dW0 = randn(rng, size_t(OC) * C);
    DevBuf<real_t> d_inp(inp), d_W(W), d_dout(dout), d_out(Vec(size_t(N) * OC, real_t(-7))), d_dinp(dinp0),
        d_dW(dW0);
    // out[N,OC] = inp[N,C] W[OC,C]^T
    cuda::gemm_rm(false, true, N, OC, C, 1, d_inp.ptr(), C, d_W.ptr(), C, 0, d_out.ptr(), OC);
    // dinp[N,C] += dout[N,OC] W[OC,C]
    cuda::gemm_rm(false, false, N, C, OC, 1, d_dout.ptr(), OC, d_W.ptr(), C, 1, d_dinp.ptr(), C);
    // dW[OC,C] += dout[N,OC]^T inp[N,C]
    cuda::gemm_rm(true, false, OC, C, N, 1, d_dout.ptr(), OC, d_inp.ptr(), C, 1, d_dW.ptr(), C);
    const Vec out = d_out.to_host(), dinp = d_dinp.to_host(), dW = d_dW.to_host();

    double num[3] = {0, 0, 0}, den[3] = {0, 0, 0};
    for (int n = 0; n < N; ++n)
        for (int o = 0; o < OC; ++o) {
            double s = 0;
            for (int c = 0; c < C; ++c) s += double(inp[size_t(n) * C + c]) * W[size_t(o) * C + c];
            const double d = out[size_t(n) * OC + o] - s;
            num[0] += d * d;
            den[0] += s * s;
        }
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) {
            double s = dinp0[size_t(n) * C + c];
            for (int o = 0; o < OC; ++o) s += double(dout[size_t(n) * OC + o]) * W[size_t(o) * C + c];
            const double d = dinp[size_t(n) * C + c] - s;
            num[1] += d * d;
            den[1] += s * s;
        }
    for (int o = 0; o < OC; ++o)
        for (int c = 0; c < C; ++c) {
            double s = dW0[size_t(o) * C + c];
            for (int n = 0; n < N; ++n) s += double(dout[size_t(n) * OC + o]) * inp[size_t(n) * C + c];
            const double d = dW[size_t(o) * C + c] - s;
            num[2] += d * d;
            den[2] += s * s;
        }
    const char* names[3] = {"out = inp W^T", "dinp += dout W", "dW += dout^T inp"};
    for (int i = 0; i < 3; ++i) {
        const double e = std::sqrt(num[i] / den[i]);
        std::printf("    %-18s rel-L2 %.3e\n", names[i], e);
        EXPECT_TRUE(e <= TOL);
    }
}

TEST(repeat_is_bit_identical) {
    const int M = 64, N = 33, K = 17;
    Rng rng(2104);
    const Vec A = randn(rng, size_t(M) * K), B = randn(rng, size_t(N) * K), C0 = randn(rng, size_t(M) * N);
    DevBuf<real_t> dA(A), dB(B);
    Vec got[2];
    for (int rep = 0; rep < 2; ++rep) {
        DevBuf<real_t> dC(C0);
        cuda::gemm_rm(false, true, M, N, K, real_t(0.75), dA.ptr(), K, dB.ptr(), K, 1, dC.ptr(), N);
        got[rep] = dC.to_host();
    }
    EXPECT_TRUE(std::memcmp(got[0].data(), got[1].data(), got[0].size() * sizeof(real_t)) == 0);
}

TEST(bad_leading_dimension_aborts) {
    std::string err;
    EXPECT_TRUE(test::dies_with_abort(
        [] {
            DevBuf<real_t> a(12), b(12), c(12);
            // A is [3,4] row-major: lda must be >= 4.
            cuda::gemm_rm(false, false, 3, 3, 4, 1, a.ptr(), 3, b.ptr(), 3, 0, c.ptr(), 3);
        },
        &err));
    EXPECT_TRUE(err.find("lda=3") != std::string::npos);
}

TEST_MAIN()
