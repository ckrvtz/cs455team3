// test_attention_causal_cuda.cu: the causal-tile attention of ROADMAP_CUDA.md
// B6.3 (optional; src/ops/attention_causal_cuda.cu, include/tslm/attention_causal.h).
// CUDA build only (the Makefile adds tests/test_*_cuda.cu only when
// BACKEND=cuda); its equivalence with the serial attention ops is in
// tests/test_equiv_ops.cpp (causal_attention_* rows).
//
//   gemm_none_vs_host   Mode::NONE against a double host reference: shapes
//                       around the 64 x {32, 64} x 16 tiling, all four
//                       transpose combinations, nb = 2 batch rows x nh = 3
//                       heads with padded strides, leading dimensions 3 above
//                       the minimum, (alpha, beta) in {(1, 0) with C NaN-filled,
//                       (0.5, -2)}. Elements outside every product (padding)
//                       must keep their exact bits. Tolerance rel-L2 1e-5
//                       (float) / 1e-13 (double).
//   modes_match_none    each causal mode against NONE on the same inputs:
//                       K_LE_ROW (lower-triangular op(A)) and K_GE_ROW (upper-
//                       triangular op(A)) give exactly the same bits;
//                       OUT_LOWER gives the same bits in every tile it computes
//                       and leaves every tile entirely above the diagonal
//                       untouched (the tiles on the diagonal are complete).
//   forward_is_causal   causal::attention_forward's out at positions <= t0 and
//                       att rows <= t0 do not change when qkv at positions
//                       > t0 changes (memcmp).
//   repeat_is_bit_identical  forward and backward twice give the same bits.
//   bad_arguments_abort  OUT_LOWER with M != N, K_* with K != M, and a short
//                       lda abort with a message.
#include "devbuf.h"
#include "test.h"

#include "tslm/attention_causal.h"
#include "tslm/common.h"
#include "tslm/rng.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace tslm;
using test::DevBuf;
using causal::Mode;

namespace {

using Vec = std::vector<real_t>;
constexpr double TOL = REAL_IS_DOUBLE ? 1e-13 : 1e-5;
constexpr int NB = 2, NH = 3;

Vec randn(Rng& rng, size_t n) {
    Vec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<real_t>(rng.normal());
    return v;
}

void fail(const std::string& what, int line) { test::report(__FILE__, line, what); }

// A batched problem: operand X of head (b, h) at X + b * sx_b + h * sx_h, each
// head's matrix rows x ld with ld 3 above the minimum and a 5-element gap
// between heads, so out-of-bounds writes land in checked padding.
struct Problem {
    bool ta, tb;
    int M, N, K, lda, ldb, ldc;
    size_t sa_h, sa_b, sb_h, sb_b, sc_h, sc_b;
    size_t a_size, b_size, c_size;
};

Problem make_problem(bool ta, bool tb, int M, int N, int K) {
    Problem p{ta, tb, M, N, K, (ta ? M : K) + 3, (tb ? K : N) + 3, N + 3, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const size_t a_rows = ta ? K : M, b_rows = tb ? N : K;
    p.sa_h = a_rows * size_t(p.lda) + 5, p.sa_b = NH * p.sa_h + 7;
    p.sb_h = b_rows * size_t(p.ldb) + 5, p.sb_b = NH * p.sb_h + 7;
    p.sc_h = size_t(M) * size_t(p.ldc) + 5, p.sc_b = NH * p.sc_h + 7;
    p.a_size = NB * p.sa_b + 1, p.b_size = NB * p.sb_b + 1, p.c_size = NB * p.sc_b + 1;
    return p;
}

std::string describe(const Problem& p, const char* what) {
    char buf[240];
    std::snprintf(buf, sizeof(buf), "%s M=%d N=%d K=%d ta=%d tb=%d", what, p.M, p.N, p.K, int(p.ta), int(p.tb));
    return buf;
}

// op(A)[r,k] of head (b, h), as an index into the A buffer.
size_t a_index(const Problem& p, int b, int h, int r, int k) {
    const size_t base = size_t(b) * p.sa_b + size_t(h) * p.sa_h;
    return base + (p.ta ? size_t(k) * p.lda + r : size_t(r) * p.lda + k);
}
size_t b_index(const Problem& p, int b, int h, int k, int c) {
    const size_t base = size_t(b) * p.sb_b + size_t(h) * p.sb_h;
    return base + (p.tb ? size_t(c) * p.ldb + k : size_t(k) * p.ldb + c);
}
size_t c_index(const Problem& p, int b, int h, int r, int c) {
    return size_t(b) * p.sc_b + size_t(h) * p.sc_h + size_t(r) * p.ldc + c;
}

Vec run(const Problem& p, Mode mode, real_t alpha, real_t beta, const Vec& A, const Vec& B, const Vec& C0) {
    DevBuf<real_t> dA(A), dB(B), dC(C0);
    causal::gemm_batched(p.ta, p.tb, mode, p.M, p.N, p.K, alpha, dA.ptr(), p.lda, p.sa_b, p.sa_h, dB.ptr(), p.ldb,
                         p.sb_b, p.sb_h, beta, dC.ptr(), p.ldc, p.sc_b, p.sc_h, NB, NH);
    return dC.to_host();
}

// Marks the elements of C that some head's product covers.
std::vector<char> product_mask(const Problem& p) {
    std::vector<char> in(p.c_size, 0);
    for (int b = 0; b < NB; ++b)
        for (int h = 0; h < NH; ++h)
            for (int r = 0; r < p.M; ++r)
                for (int c = 0; c < p.N; ++c) in[c_index(p, b, h, r, c)] = 1;
    return in;
}

double none_vs_host(Rng& rng, bool ta, bool tb, int M, int N, int K, double alpha, double beta) {
    const Problem p = make_problem(ta, tb, M, N, K);
    const Vec A = randn(rng, p.a_size), B = randn(rng, p.b_size);
    Vec C0 = randn(rng, p.c_size);
    const std::vector<char> in = product_mask(p);
    if (beta == 0)  // beta = 0 must not read C
        for (size_t i = 0; i < p.c_size; ++i)
            if (in[i]) C0[i] = std::numeric_limits<real_t>::quiet_NaN();
    const Vec C = run(p, Mode::NONE, real_t(alpha), real_t(beta), A, B, C0);
    double num = 0, den = 0;
    for (int b = 0; b < NB; ++b)
        for (int h = 0; h < NH; ++h)
            for (int r = 0; r < M; ++r)
                for (int c = 0; c < N; ++c) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += double(A[a_index(p, b, h, r, k)]) * double(B[b_index(p, b, h, k, c)]);
                    double want = alpha * s;
                    if (beta != 0) want += beta * double(C0[c_index(p, b, h, r, c)]);
                    const double d = double(C[c_index(p, b, h, r, c)]) - want;
                    num += d * d;
                    den += want * want;
                }
    size_t touched = 0;
    for (size_t i = 0; i < p.c_size; ++i)
        if (!in[i] && std::memcmp(&C[i], &C0[i], sizeof(real_t)) != 0) ++touched;
    const double e = !(num == num) ? std::numeric_limits<double>::infinity() : (den > 0 ? std::sqrt(num / den) : std::sqrt(num));
    if (!(e <= TOL)) fail(describe(p, "NONE vs host") + ": rel-L2 " + std::to_string(e), __LINE__);
    if (touched) fail(describe(p, "NONE") + ": " + std::to_string(touched) + " padding elements modified", __LINE__);
    return e;
}

}  // namespace

TEST(gemm_none_vs_host) {
    Rng rng(6301);
    const int shapes[][3] = {{1, 1, 1},   {7, 5, 3},    {64, 32, 16}, {65, 33, 17},
                             {63, 64, 15}, {130, 70, 40}, {9, 129, 0},  {40, 20, 100}};
    const double AB[][2] = {{1, 0}, {0.5, -2}};
    double worst = 0;
    int n = 0;
    for (const auto& s : shapes)
        for (int t = 0; t < 4; ++t)
            for (const auto& ab : AB) {
                const double e = none_vs_host(rng, t & 1, t & 2, s[0], s[1], s[2], ab[0], ab[1]);
                worst = e > worst ? e : worst;
                ++n;
            }
    std::printf("    %d cases, worst rel-L2 %.3e (tolerance %.0e)\n", n, worst, TOL);
}

TEST(modes_match_none) {
    Rng rng(6302);
    int n = 0;
    for (int T : {1, 7, 16, 63, 64, 65, 130, 200})
        for (int hs : {16, 32, 48}) {
            // OUT_LOWER: the T x T products (scores, datt), op(B) = X^T.
            {
                const Problem p = make_problem(false, true, T, T, hs);
                const Vec A = randn(rng, p.a_size), B = randn(rng, p.b_size), C0 = randn(rng, p.c_size);
                const Vec full = run(p, Mode::NONE, real_t(0.25), real_t(0), A, B, C0);
                const Vec part = run(p, Mode::OUT_LOWER, real_t(0.25), real_t(0), A, B, C0);
                // Tile (row0, col0) is skipped iff col0 > row0 + 63 (the kernel's
                // test; 64-row tiles, 32-column tiles when N <= 32).
                const int bn = T <= 32 ? 32 : 64;
                size_t diff = 0, written_above = 0;
                for (int b = 0; b < NB; ++b)
                    for (int h = 0; h < NH; ++h)
                        for (int r = 0; r < T; ++r)
                            for (int c = 0; c < T; ++c) {
                                const size_t i = c_index(p, b, h, r, c);
                                const bool skipped = (c / bn) * bn > (r / 64) * 64 + 63;
                                if (skipped) written_above += std::memcmp(&part[i], &C0[i], sizeof(real_t)) != 0;
                                else diff += std::memcmp(&part[i], &full[i], sizeof(real_t)) != 0;
                            }
                const std::vector<char> in = product_mask(p);
                for (size_t i = 0; i < p.c_size; ++i)
                    if (!in[i]) written_above += std::memcmp(&part[i], &C0[i], sizeof(real_t)) != 0;
                if (diff) fail(describe(p, "OUT_LOWER") + ": " + std::to_string(diff) + " computed elements differ", __LINE__);
                if (written_above)
                    fail(describe(p, "OUT_LOWER") + ": " + std::to_string(written_above) + " skipped/padding elements written",
                         __LINE__);
                ++n;
            }
            // K_LE_ROW (att V, dpre K): op(A) lower triangular; K_GE_ROW
            // (att^T dY, dpre^T Q): op(A) = A^T with A lower triangular.
            for (Mode mode : {Mode::K_LE_ROW, Mode::K_GE_ROW}) {
                const bool ta = mode == Mode::K_GE_ROW;
                const Problem p = make_problem(ta, false, T, hs, T);
                Vec A = randn(rng, p.a_size);
                for (int b = 0; b < NB; ++b)
                    for (int h = 0; h < NH; ++h)
                        for (int r = 0; r < T; ++r)
                            for (int k = 0; k < T; ++k) {
                                const bool zero = mode == Mode::K_LE_ROW ? k > r : k < r;
                                if (zero) A[a_index(p, b, h, r, k)] = real_t(0);
                            }
                const Vec B = randn(rng, p.b_size), C0 = randn(rng, p.c_size);
                const Vec full = run(p, Mode::NONE, real_t(0.5), real_t(1), A, B, C0);
                const Vec part = run(p, mode, real_t(0.5), real_t(1), A, B, C0);
                if (std::memcmp(full.data(), part.data(), full.size() * sizeof(real_t)) != 0)
                    fail(describe(p, mode == Mode::K_LE_ROW ? "K_LE_ROW" : "K_GE_ROW") + ": bits differ from NONE", __LINE__);
                ++n;
            }
        }
    std::printf("    %d mode comparisons\n", n);
}

TEST(forward_is_causal) {
    const int B = 2, T = 130, C = 64, NH = 2, t0 = 70;
    Rng rng(6303);
    const size_t Q3 = size_t(B) * T * 3 * C, A = size_t(B) * NH * T * T, BTC = size_t(B) * T * C;
    Vec qkv = randn(rng, Q3);
    DevBuf<real_t> d_qkv(qkv), d_out(BTC), d_att(A);
    causal::attention_forward(d_out.ptr(), d_att.ptr(), d_qkv.ptr(), B, T, C, NH);
    const Vec out1 = d_out.to_host(), att1 = d_att.to_host();
    for (int b = 0; b < B; ++b)
        for (int t = t0 + 1; t < T; ++t)
            for (int i = 0; i < 3 * C; ++i) qkv[(size_t(b) * T + t) * 3 * C + i] += real_t(3);
    DevBuf<real_t> d_qkv2(qkv);
    causal::attention_forward(d_out.ptr(), d_att.ptr(), d_qkv2.ptr(), B, T, C, NH);
    const Vec out2 = d_out.to_host(), att2 = d_att.to_host();
    size_t changed = 0, upper_nonzero = 0, later_same = 0;
    for (int b = 0; b < B; ++b)
        for (int t = 0; t <= t0; ++t)
            changed += std::memcmp(&out1[(size_t(b) * T + t) * C], &out2[(size_t(b) * T + t) * C], C * sizeof(real_t)) != 0;
    for (size_t r = 0; r < size_t(B) * NH; ++r)
        for (int t = 0; t < T; ++t) {
            const size_t row = (r * T + t) * T;
            if (t <= t0) changed += std::memcmp(&att1[row], &att2[row], T * sizeof(real_t)) != 0;
            for (int t2 = t + 1; t2 < T; ++t2) upper_nonzero += att2[row + t2] != real_t(0);
        }
    for (int b = 0; b < B; ++b)  // the perturbation must reach later positions
        later_same += std::memcmp(&out1[(size_t(b) * T + T - 1) * C], &out2[(size_t(b) * T + T - 1) * C],
                                  C * sizeof(real_t)) == 0;
    EXPECT_EQ(changed, size_t(0));
    EXPECT_EQ(upper_nonzero, size_t(0));
    EXPECT_EQ(later_same, size_t(0));
}

TEST(repeat_is_bit_identical) {
    const int B = 3, T = 100, C = 96, NH = 3;
    Rng rng(6304);
    const size_t Q3 = size_t(B) * T * 3 * C, A = size_t(B) * NH * T * T, BTC = size_t(B) * T * C;
    const Vec qkv = randn(rng, Q3), dout = randn(rng, BTC), dqkv0 = randn(rng, Q3);
    DevBuf<real_t> d_qkv(qkv), d_dout(dout);
    Vec o[2], a[2], g[2];
    for (int rep = 0; rep < 2; ++rep) {
        DevBuf<real_t> d_out(BTC), d_att(A), d_scr(A), d_dqkv(dqkv0);
        causal::attention_forward(d_out.ptr(), d_att.ptr(), d_qkv.ptr(), B, T, C, NH);
        causal::attention_backward(d_dqkv.ptr(), d_scr.ptr(), d_dout.ptr(), d_qkv.ptr(), d_att.ptr(), B, T, C, NH);
        o[rep] = d_out.to_host(), a[rep] = d_att.to_host(), g[rep] = d_dqkv.to_host();
    }
    EXPECT_TRUE(std::memcmp(o[0].data(), o[1].data(), BTC * sizeof(real_t)) == 0);
    EXPECT_TRUE(std::memcmp(a[0].data(), a[1].data(), A * sizeof(real_t)) == 0);
    EXPECT_TRUE(std::memcmp(g[0].data(), g[1].data(), Q3 * sizeof(real_t)) == 0);
}

TEST(bad_arguments_abort) {
    DevBuf<real_t> d(size_t(256));
    std::string out;
    EXPECT_TRUE(test::dies_with_abort(
        [&] { causal::gemm_batched(false, true, Mode::OUT_LOWER, 4, 5, 2, 1, d.ptr(), 2, 0, 0, d.ptr(), 2, 0, 0, 0,
                                   d.ptr(), 5, 0, 0, 1, 1); },
        &out));
    EXPECT_TRUE(out.find("OUT_LOWER needs M == N") != std::string::npos);
    out.clear();
    EXPECT_TRUE(test::dies_with_abort(
        [&] { causal::gemm_batched(false, false, Mode::K_LE_ROW, 4, 2, 3, 1, d.ptr(), 3, 0, 0, d.ptr(), 2, 0, 0, 0,
                                   d.ptr(), 2, 0, 0, 1, 1); },
        &out));
    EXPECT_TRUE(out.find("need K == M") != std::string::npos);
    out.clear();
    EXPECT_TRUE(test::dies_with_abort(
        [&] { causal::gemm_batched(false, false, Mode::NONE, 2, 2, 4, 1, d.ptr(), 3, 0, 0, d.ptr(), 2, 0, 0, 0,
                                   d.ptr(), 2, 0, 0, 1, 1); },
        &out));
    EXPECT_TRUE(out.find("lda=3") != std::string::npos);
}

TEST_MAIN()
