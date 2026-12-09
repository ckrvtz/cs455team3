// test_matmul_tiled_cuda.cu: the bespoke tiled GEMM tiled::gemm_rm
// (src/ops/matmul_tiled_cuda.cu; ROADMAP_CUDA.md B2.3, optional). CUDA build
// only (the Makefile adds tests/test_*_cuda.cu only when BACKEND=cuda); its
// equivalence with the serial matmul ops is in tests/test_equiv_ops.cpp.
//
// Every product is checked against a host reference computed in double from
// the same real_t inputs, from the row-major definition
//   C[r,c] = alpha * sum_k op(A)[r,k] op(B)[k,c] + beta * C0[r,c] (+ bias[c])
//   all_cases        shapes around the 128 x 128 x 8 tiling (127, 128, 129,
//                    130 rows/columns; K not a multiple of 8; K = 0; 1 in
//                    every dimension), all four transpose combinations,
//                    leading dimensions 3 above the minimum, (alpha, beta) in
//                    {(1, 0) with C pre-filled with NaN, (1, 1), (0.5, -2)},
//                    each without and with a bias. Elements outside the
//                    product (the ldc padding) must keep their exact bits.
//   repeat_is_bit_identical  the same call twice gives the same bits (D-B3).
//   bad_leading_dimension_aborts  argument checks are those of cuda::gemm_rm.
// Tolerance: rel-L2 over each product <= 1e-5 (float; the HANDOFF matmul
// bound, sums of up to 300 terms) / 1e-13 (double).
#include "devbuf.h"
#include "test.h"

#include "tslm/common.h"
#include "tslm/matmul_tiled.h"
#include "tslm/rng.h"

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
constexpr double TOL = REAL_IS_DOUBLE ? 1e-13 : 1e-5;

Vec randn(Rng& rng, size_t n) {
    Vec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<real_t>(rng.normal());
    return v;
}

struct Shape {
    int M, N, K;
};
const Shape SHAPES[] = {{1, 1, 1},     {3, 5, 7},     {128, 128, 8}, {129, 130, 9}, {127, 257, 17},
                        {200, 1, 300}, {1, 300, 128}, {5, 4, 0},     {300, 260, 70}};

struct Gemm {
    bool ta, tb;
    int M, N, K, lda, ldb, ldc;
    double alpha, beta;
    bool bias;
};

std::string describe(const Gemm& g) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "M=%d N=%d K=%d ta=%d tb=%d lda=%d ldb=%d ldc=%d alpha=%g beta=%g bias=%d", g.M,
                  g.N, g.K, int(g.ta), int(g.tb), g.lda, g.ldb, g.ldc, g.alpha, g.beta, int(g.bias));
    return buf;
}

double run_case(Rng& rng, const Shape& s, bool ta, bool tb, double alpha, double beta, bool with_bias) {
    Gemm g{ta, tb, s.M, s.N, s.K, 0, 0, 0, alpha, beta, with_bias};
    g.lda = (ta ? s.M : s.K) + 3;
    g.ldb = (tb ? s.K : s.N) + 3;
    g.ldc = s.N + 3;
    const size_t a_rows = ta ? s.K : s.M, b_rows = tb ? s.N : s.K;
    const Vec A = randn(rng, a_rows * size_t(g.lda) + 1), B = randn(rng, b_rows * size_t(g.ldb) + 1);
    const Vec bias = randn(rng, size_t(s.N));
    Vec C0 = randn(rng, size_t(s.M) * size_t(g.ldc));
    if (beta == 0)  // beta = 0 must not read C
        for (int r = 0; r < s.M; ++r)
            for (int c = 0; c < s.N; ++c) C0[size_t(r) * g.ldc + c] = std::numeric_limits<real_t>::quiet_NaN();
    DevBuf<real_t> dA(A), dB(B), dC(C0), dbias(bias);
    tiled::gemm_rm(ta, tb, s.M, s.N, s.K, static_cast<real_t>(alpha), dA.ptr(), g.lda, dB.ptr(), g.ldb,
                   static_cast<real_t>(beta), dC.ptr(), g.ldc, with_bias ? dbias.ptr() : nullptr);
    const Vec C = dC.to_host();

    double num = 0, den = 0;
    size_t touched = 0;
    for (int r = 0; r < s.M; ++r) {
        for (int c = 0; c < s.N; ++c) {
            double sum = 0;
            for (int k = 0; k < s.K; ++k) {
                const double a = ta ? A[size_t(k) * g.lda + r] : A[size_t(r) * g.lda + k];
                const double b = tb ? B[size_t(c) * g.ldb + k] : B[size_t(k) * g.ldb + c];
                sum += a * b;
            }
            double want = alpha * sum;
            if (beta != 0) want += beta * double(C0[size_t(r) * g.ldc + c]);
            if (with_bias) want += double(bias[c]);
            const double got = C[size_t(r) * g.ldc + c];
            num += (got - want) * (got - want);
            den += want * want;
        }
        for (int c = s.N; c < g.ldc; ++c)
            if (std::memcmp(&C[size_t(r) * g.ldc + c], &C0[size_t(r) * g.ldc + c], sizeof(real_t)) != 0) ++touched;
    }
    double e = !(num == num) ? std::numeric_limits<double>::infinity() : (den > 0 ? std::sqrt(num / den) : std::sqrt(num));
    if (!(e <= TOL)) {
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s: rel-L2 %.3e > %.0e", describe(g).c_str(), e, TOL);
        test::report(__FILE__, __LINE__, buf);
    }
    if (touched) {
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s: %zu padding elements modified", describe(g).c_str(), touched);
        test::report(__FILE__, __LINE__, buf);
    }
    return e;
}

}  // namespace

TEST(all_cases) {
    Rng rng(2301);
    const double ab[][2] = {{1, 0}, {1, 1}, {0.5, -2}};
    double worst = 0;
    int n = 0;
    for (const Shape& s : SHAPES)
        for (int t = 0; t < 4; ++t)
            for (const auto& x : ab)
                for (bool with_bias : {false, true}) {
                    const double e = run_case(rng, s, t & 1, t & 2, x[0], x[1], with_bias);
                    worst = e > worst ? e : worst;
                    ++n;
                }
    std::printf("    %d cases, worst rel-L2 %.3e (tolerance %.0e)\n", n, worst, TOL);
}

TEST(repeat_is_bit_identical) {
    const int M = 300, N = 260, K = 70;
    Rng rng(2302);
    const Vec A = randn(rng, size_t(M) * K), B = randn(rng, size_t(N) * K);
    DevBuf<real_t> dA(A), dB(B), dC1(size_t(M) * N), dC2(size_t(M) * N);
    tiled::gemm_rm(false, true, M, N, K, 1, dA.ptr(), K, dB.ptr(), K, 0, dC1.ptr(), N, nullptr);
    tiled::gemm_rm(false, true, M, N, K, 1, dA.ptr(), K, dB.ptr(), K, 0, dC2.ptr(), N, nullptr);
    const Vec c1 = dC1.to_host(), c2 = dC2.to_host();
    EXPECT_TRUE(std::memcmp(c1.data(), c2.data(), c1.size() * sizeof(real_t)) == 0);
}

TEST(bad_leading_dimension_aborts) {
    DevBuf<real_t> d(size_t(64));
    std::string out;
    // lda = 3 < K = 4 for a non-transposed A.
    EXPECT_TRUE(test::dies_with_abort(
        [&] { tiled::gemm_rm(false, false, 2, 2, 4, 1, d.ptr(), 3, d.ptr(), 2, 0, d.ptr(), 2, nullptr); }, &out));
    EXPECT_TRUE(out.find("lda=3") != std::string::npos);
}

TEST_MAIN()
