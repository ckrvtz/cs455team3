// test_equiv_tools.cpp: dump_step and compare_tensor_files, the tools of the
// ROADMAP §10 cross-version protocol (ROADMAP_CUDA.md §6.2 item 4, B0.5).
//
//   compare_*   hand-built tensor files: identical files pass with every error
//               exactly 0; each rule (loss rel, grad rel-L2, exact for the
//               rest, missing/extra names, shape, NaN) fails when broken and
//               passes just inside its bound.
//   dump_step   on the committed smoke fixture: two dumps are bit-identical,
//               hold one grad.<name> per layout tensor, a step-0 loss near
//               ln V, and the same loss and gradients as a hand-written
//               forward/backward on the loader's first batch. The
//               multi-rank form is tests/mpi/test_mpi_dump_step.cpp.
#include "devbuf.h"
#include "test.h"
#include "test_util.h"

#include "tslm/backend.h"
#include "tslm/config.h"
#include "tslm/dataset.h"
#include "tslm/dump_step.h"
#include "tslm/model.h"
#include "tslm/tensor_compare.h"
#include "tslm/tensor_file.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace tslm;

namespace {

// A small file shaped like a dump: config, tokens, loss and two gradients.
TensorFile make_file(double loss, double g0_scale = 1.0) {
    TensorFile tf;
    const int32_t conf[3] = {10, 4, 2};
    tf.add_i32("config", {3}, conf);
    const int32_t tok[4] = {1, 2, 3, 4};
    tf.add_i32("tokens", {2, 2}, tok);
    tf.add_f64("loss", {1}, &loss);
    std::vector<double> g0(100), g1(6);
    for (size_t i = 0; i < g0.size(); ++i) g0[i] = std::sin(double(i) + 1) * g0_scale;
    for (size_t i = 0; i < g1.size(); ++i) g1[i] = 0.5 * double(i) - 1;
    tf.add_f64("grad.w", {10, 10}, g0.data());
    tf.add_f64("grad.b", {6}, g1.data());
    return tf;
}

const CompareRow* row(const CompareResult& r, const std::string& name) {
    for (const CompareRow& x : r.rows)
        if (x.name == name) return &x;
    return nullptr;
}

Config smoke_cfg() {
    Config c;
    std::string err;
    CHECK(config_load_file("configs/smoke.cfg", &c, &err), "%s", err.c_str());
    c.train.train_data = "tests/fixtures/smoke_train.bin";
    CHECK(config_validate(c, &err), "%s", err.c_str());
    return c;
}

}  // namespace

TEST(compare_identical_files_pass_with_zero_error) {
    const TensorFile a = make_file(9.21), b = make_file(9.21);
    const CompareResult r = compare_tensor_files(a, b, 1e-4, 1e-3);
    EXPECT_TRUE(r.pass);
    EXPECT_EQ(r.rows.size(), size_t(5));
    for (const CompareRow& x : r.rows) {
        EXPECT_TRUE(x.pass);
        EXPECT_EQ(x.value, 0.0);
    }
    ASSERT_TRUE(row(r, "loss") && row(r, "grad.w") && row(r, "tokens"));
    EXPECT_EQ(row(r, "loss")->metric, std::string("rel"));
    EXPECT_EQ(row(r, "grad.w")->metric, std::string("rel-L2"));
    EXPECT_EQ(row(r, "tokens")->metric, std::string("exact"));
    EXPECT_TRUE(format_compare_result(r).find("5 tensors, 0 failed") != std::string::npos);
}

TEST(compare_loss_rel_bound) {
    const TensorFile a = make_file(10.0);
    EXPECT_TRUE(compare_tensor_files(a, make_file(10.0 * (1 + 0.9e-4)), 1e-4, 1e-3).pass);
    const CompareResult r = compare_tensor_files(a, make_file(10.0 * (1 + 1.1e-4)), 1e-4, 1e-3);
    EXPECT_TRUE(!r.pass);
    ASSERT_TRUE(row(r, "loss") != nullptr);
    EXPECT_NEAR(row(r, "loss")->value, 1.1e-4, 1e-9);
    EXPECT_TRUE(!row(r, "loss")->pass);
    EXPECT_TRUE(row(r, "grad.w")->pass);
}

TEST(compare_grad_rel_l2_bound) {
    // Scaling a tensor by (1 + e) gives rel-L2 = e exactly.
    const TensorFile a = make_file(1.0);
    EXPECT_TRUE(compare_tensor_files(a, make_file(1.0, 1 + 0.9e-3), 1e-4, 1e-3).pass);
    const CompareResult r = compare_tensor_files(a, make_file(1.0, 1 + 1.1e-3), 1e-4, 1e-3);
    EXPECT_TRUE(!r.pass);
    EXPECT_NEAR(row(r, "grad.w")->value, 1.1e-3, 1e-12);
    EXPECT_TRUE(!row(r, "grad.w")->pass);
    EXPECT_TRUE(row(r, "grad.b")->pass);
    EXPECT_TRUE(format_compare_result(r).find("worst gradient rel-L2 1.100e-03 (grad.w)") != std::string::npos);
}

TEST(compare_other_tensors_must_be_identical) {
    const TensorFile a = make_file(1.0);
    TensorFile b = make_file(1.0);
    b.tensors[1].data[0] ^= 1;  // one bit of the tokens
    const CompareResult r = compare_tensor_files(a, b, 1e-4, 1e-3);
    EXPECT_TRUE(!r.pass);
    EXPECT_TRUE(!row(r, "tokens")->pass);
    EXPECT_TRUE(row(r, "config")->pass);
}

TEST(compare_missing_extra_shape_and_nan_fail) {
    const TensorFile a = make_file(1.0);
    TensorFile b = make_file(1.0);
    b.tensors.pop_back();  // grad.b missing
    CompareResult r = compare_tensor_files(a, b, 1e-4, 1e-3);
    EXPECT_TRUE(!r.pass);
    EXPECT_EQ(row(r, "grad.b")->metric, std::string("missing"));

    r = compare_tensor_files(b, a, 1e-4, 1e-3);  // extra name in the second file
    EXPECT_TRUE(!r.pass);
    EXPECT_EQ(row(r, "grad.b")->metric, std::string("missing"));

    b = make_file(1.0);
    b.tensors[3].dims = {100};  // same elements, different shape
    r = compare_tensor_files(a, b, 1e-4, 1e-3);
    EXPECT_TRUE(!r.pass);
    EXPECT_EQ(row(r, "grad.w")->metric, std::string("shape"));

    TensorFile c = make_file(std::numeric_limits<double>::quiet_NaN());
    r = compare_tensor_files(a, c, 1e-4, 1e-3);
    EXPECT_TRUE(!r.pass && !row(r, "loss")->pass);
    r = compare_tensor_files(c, c, 1e-4, 1e-3);  // NaN never passes, even against itself
    EXPECT_TRUE(!r.pass);

    EXPECT_TRUE(!compare_tensor_files(TensorFile(), TensorFile(), 1e-4, 1e-3).pass);  // nothing compared
}

TEST(dump_step_is_deterministic_and_matches_a_direct_step) {
    test::ensure_comm();  // dump_step is a collective (M2.3); world 1 here
    const Config c = smoke_cfg();
    const std::string p1 = test::tmp_dir() + "/dump_a.tsgd", p2 = test::tmp_dir() + "/dump_b.tsgd";
    std::string err;
    ASSERT_TRUE(save_tensor_file(p1, dump_step(c), &err));
    ASSERT_TRUE(save_tensor_file(p2, dump_step(c), &err));
    EXPECT_TRUE(test::read_file(p1) == test::read_file(p2));  // byte-identical files

    TensorFile tf;
    ASSERT_TRUE(load_tensor_file(p1, &tf, &err));
    const int B = c.train.batch_size, T = c.train.seq_len;
    const size_t ntok = size_t(B) * T;
    const double loss = tf.get("loss").f(0);
    std::printf("    smoke step-0 loss %.6f (ln V = %.4f)\n", loss, std::log(10000.0));
    EXPECT_NEAR(loss, std::log(10000.0), 0.15);

    // Reference: the same step written out by hand.
    DataLoader loader;
    ASSERT_TRUE(loader.open(c.train.train_data, B, T, c.train.seed, 0, 1, &err));
    std::vector<int32_t> x(ntok), y(ntok);
    loader.next_batch(x.data(), y.data());
    const NamedTensor& tok = tf.get("tokens");
    ASSERT_EQ(tok.numel(), uint64_t(ntok));
    bool same_batch = true;
    for (size_t i = 0; i < ntok; ++i) same_batch = same_batch && tok.i(i) == x[i] && tf.get("targets").i(i) == y[i];
    EXPECT_TRUE(same_batch);

    Model* m = model_create(c.model, B, T);
    model_init_weights(m, c.train.seed);
    test::DevBuf<int32_t> dx(x), dy(y);
    dev_memset(m->grads, 0, model_param_bytes(m));
    const double loss_ref = model_forward(m, dx.ptr(), dy.ptr(), B, T);
    model_backward(m);
    EXPECT_EQ(loss, loss_ref);
    const std::vector<real_t> g = test::to_host(m->grads, m->params_layout.num_params_padded);
    size_t ngrad = 0;
    bool grads_equal = true;
    for (const TensorDesc& t : m->params_layout.tensors) {
        const NamedTensor* nt = tf.find("grad." + t.name);
        EXPECT_TRUE(nt != nullptr);
        if (!nt) continue;
        ++ngrad;
        grads_equal = grads_equal && nt->numel() == uint64_t(t.numel);
        for (size_t k = 0; grads_equal && k < t.numel; ++k) grads_equal = nt->f(k) == double(g[t.offset + k]);
    }
    EXPECT_TRUE(grads_equal);
    EXPECT_EQ(ngrad, m->params_layout.tensors.size());
    EXPECT_EQ(tf.tensors.size(), ngrad + 5);  // config, seed, tokens, targets, loss
    model_free(m);

    // And the dump compares as identical with itself through the §10 rules.
    TensorFile tf2;
    ASSERT_TRUE(load_tensor_file(p2, &tf2, &err));
    const CompareResult r = compare_tensor_files(tf, tf2, 1e-4, 1e-3);
    EXPECT_TRUE(r.pass);
    double worst = 0;
    for (const CompareRow& x2 : r.rows) worst = x2.value > worst ? x2.value : worst;
    EXPECT_EQ(worst, 0.0);
}

TEST(dump_step_rejects_vocab_mismatch) {
    test::ensure_comm();
    Config c = smoke_cfg();
    c.model.vocab_size = 32;  // the fixture has vocab 10000
    std::string out;
    EXPECT_TRUE(test::dies_with_abort([&c] { dump_step(c); }, &out));
    EXPECT_TRUE(out.find("vocab_size") != std::string::npos);
}

TEST_MAIN()
