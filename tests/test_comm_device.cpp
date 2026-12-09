// test_comm_device.cpp: device-pointer readiness of comm.h (ROADMAP_CUDA.md
// B7.1, §9). Runs in every build.
//
// This file DEFINES the comm.h functions itself: a fake 1-rank comm that
// records every call. Because every comm_* symbol is defined here, the linker
// never pulls src/comm/comm_serial.o out of libtslm.a, and the library's
// training code (train_step, train_run, run_bench) calls this fake instead.
//
// The fake has three modes:
//   PASS    leaves the data alone, like comm_serial.cpp;
//   STAGED  the Phase D host-staging path in miniature (docs/DECISIONS.md,
//           B7.1): copy_d2h into ONE host buffer allocated at first use, the
//           1-rank "reduction" (x / 1), copy_h2d back;
//   HALVE   STAGED with a phantom second rank whose gradients are 0, so
//           allreduce_avg halves the buffer (exact in floating point).
//
// Checks:
//   step_allreduces_device_grads  train_step makes exactly one
//       comm_allreduce_avg, on model->grads with num_params_padded elements,
//       after backward (grads non-zero) and before AdamW (params unchanged),
//       plus one comm_allreduce_sum_double on a host double.
//   staged_identity_is_bit_exact  5 steps through the STAGED fake give the
//       same params bits as 5 steps through PASS.
//   clip_reads_the_reduced_grads  under HALVE the step's pre-clip grad norm
//       is exactly half of PASS's, so clip and AdamW consume the buffer the
//       collective wrote.
//   train_run_and_bench_broadcast_device_params  train_run and run_bench
//       broadcast once, from root 0, before any allreduce, num_params_padded
//       elements whose contents are the seed's initial weights; train_run then
//       allreduces once per step.
// "Device pointer" means: in the CUDA build, cudaPointerGetAttributes reports
// cudaMemoryTypeDevice; in CPU builds the backend's "device" is host memory,
// so the identity and contents checks carry the test there. The loss
// collective (comm_allreduce_sum_double) must get a host pointer.
#include "devbuf.h"
#include "test.h"
#include "test_util.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(TSLM_BACKEND_CUDA)
#include <cuda_runtime_api.h>
#endif

#include "tslm/backend.h"
#include "tslm/bench.h"
#include "tslm/comm.h"
#include "tslm/config.h"
#include "tslm/dataset.h"
#include "tslm/model.h"
#include "tslm/timer.h"
#include "tslm/token_file.h"
#include "tslm/train.h"

using namespace tslm;
using test::tmp_dir;

namespace {

enum class Mode { PASS, STAGED, HALVE };
enum class Kind { BROADCAST, ALLREDUCE_AVG, ALLREDUCE_SUM_DOUBLE };

struct Call {
    Kind kind;
    const void* ptr;
    size_t n;
    int root;
    bool device;  // CUDA: cudaMemoryTypeDevice; CPU builds: always true
    bool host;    // CUDA: plain host memory;    CPU builds: always true
};

Mode g_mode = Mode::PASS;
bool g_active = false;
std::vector<Call> g_calls;
std::vector<real_t> g_stage;  // the one staging buffer
int g_stage_allocs = 0;
// What the allreduce sees: the params buffer (if watched) and the grads.
const real_t* g_watch_params = nullptr;
std::vector<real_t> g_params_at_allreduce, g_grads_at_allreduce, g_broadcast_contents;

void classify(const void* p, bool* device, bool* host) {
#if defined(TSLM_BACKEND_CUDA)
    cudaPointerAttributes a;
    const cudaError_t e = cudaPointerGetAttributes(&a, p);
    if (e != cudaSuccess) {  // older runtimes: an unregistered host pointer is an error
        (void)cudaGetLastError();
        *device = false;
        *host = true;
        return;
    }
    *device = a.type == cudaMemoryTypeDevice;
    *host = a.type == cudaMemoryTypeUnregistered || a.type == cudaMemoryTypeHost;
#else
    (void)p;
    *device = true;
    *host = true;
#endif
}

void record(Kind kind, const void* p, size_t n, int root) {
    Call c{kind, p, n, root, false, false};
    classify(p, &c.device, &c.host);
    g_calls.push_back(c);
}

std::vector<real_t> download(const real_t* dev, size_t n) {
    std::vector<real_t> h(n);
    if (n) copy_d2h(h.data(), dev, n * sizeof(real_t));
    return h;
}

// Phase D staging: the buffer is allocated at the first collective and
// reused; a larger request would be a design error (one flat buffer).
real_t* stage(size_t n) {
    if (g_stage.empty()) {
        g_stage.resize(n);
        ++g_stage_allocs;
    }
    CHECK(n <= g_stage.size(), "fake comm: staging request %zu > buffer %zu", n, g_stage.size());
    return g_stage.data();
}

Call only_call(Kind kind) {
    int count = 0;
    Call found{};
    for (const Call& c : g_calls)
        if (c.kind == kind) found = c, ++count;
    CHECK(count == 1, "expected exactly one call of kind %d, got %d", int(kind), count);
    return found;
}

int count_calls(Kind kind) {
    int n = 0;
    for (const Call& c : g_calls) n += c.kind == kind;
    return n;
}

void reset_fake(Mode mode) {
    g_mode = mode;
    g_calls.clear();
    g_stage.clear();
    g_stage.shrink_to_fit();
    g_stage_allocs = 0;
    g_watch_params = nullptr;
    g_params_at_allreduce.clear();
    g_grads_at_allreduce.clear();
    g_broadcast_contents.clear();
}

}  // namespace

// ---- the fake comm.h (rank 0 of 1) -----------------------------------------
namespace tslm {

void comm_init(int* argc, char*** argv) {
    (void)argc;
    (void)argv;
    g_active = true;
}
int comm_rank() { return 0; }
int comm_size() { return 1; }
int comm_local_rank() { return 0; }

void comm_broadcast(real_t* data, size_t n, int root) {
    CHECK(g_active, "comm_broadcast before comm_init");
    record(Kind::BROADCAST, data, n, root);
    g_broadcast_contents = download(data, n);
    if (g_mode != Mode::PASS && n) {
        real_t* h = stage(n);
        copy_d2h(h, data, n * sizeof(real_t));  // root's data; one rank, so nothing arrives
        copy_h2d(data, h, n * sizeof(real_t));
    }
}

void comm_allreduce_avg(real_t* data, size_t n) {
    CHECK(g_active, "comm_allreduce_avg before comm_init");
    record(Kind::ALLREDUCE_AVG, data, n, -1);
    g_grads_at_allreduce = download(data, n);
    if (g_watch_params) g_params_at_allreduce = download(g_watch_params, n);
    if (g_mode != Mode::PASS && n) {
        real_t* h = stage(n);
        copy_d2h(h, data, n * sizeof(real_t));
        // Sum over ranks / world: 1 rank (x / 1), or a phantom rank of zeros
        // ((x + 0) / 2), which is exact.
        const real_t world = g_mode == Mode::HALVE ? real_t(2) : real_t(1);
        for (size_t i = 0; i < n; ++i) h[i] = (h[i] + real_t(0)) / world;
        copy_h2d(data, h, n * sizeof(real_t));
    }
}

void comm_allreduce_sum_double(double* data, int n) {
    CHECK(g_active, "comm_allreduce_sum_double before comm_init");
    record(Kind::ALLREDUCE_SUM_DOUBLE, data, size_t(n), -1);
}

void comm_barrier() {}
void comm_finalize() { g_active = false; }

}  // namespace tslm

// ---- tests ------------------------------------------------------------------
namespace {

std::string write_tokens(const std::string& name, uint64_t n, uint32_t vocab) {
    const std::string path = tmp_dir() + "/" + name;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f, "cannot write %s", path.c_str());
    TokenFileHeader h;
    h.vocab_size = vocab;
    h.num_tokens = n;
    unsigned char hdr[TOKEN_FILE_HEADER_BYTES];
    encode_token_header(h, hdr);
    std::fwrite(hdr, 1, sizeof(hdr), f);
    for (uint64_t p = 0; p < n; ++p) {
        const uint32_t v = static_cast<uint32_t>((p * 5) % 13);
        const unsigned char b[2] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8)};
        std::fwrite(b, 1, 2, f);
    }
    std::fclose(f);
    return path;
}

Config tiny_config(const std::string& run_name) {
    Config c;
    c.model.vocab_size = 32;
    c.model.max_seq_len = 16;
    c.model.n_layer = 1;
    c.model.n_embd = 16;
    c.model.n_head = 2;
    c.train.run_name = run_name;
    c.train.out_dir = tmp_dir() + "/comm_runs";
    c.train.train_data = write_tokens("comm_train.bin", 1 + 8 * 400, 32);
    c.train.val_data = write_tokens("comm_val.bin", 1 + 8 * 40, 32);
    c.train.val_batches = 2;
    c.train.eval_every = 100;  // > max_steps: validation at the last step only
    c.train.ckpt_every = 0;
    c.train.batch_size = 2;
    c.train.seq_len = 8;
    c.train.max_steps = 5;
    c.train.warmup_steps = 2;
    c.train.lr = 1e-2;
    c.train.log_every = 1;
    // A clip threshold far above the norm, so HALVE's halved gradients are
    // not clipped differently from PASS's (only grad_norm is compared).
    c.train.grad_clip = 1e6;
    return c;
}

// A model and loader at the config's seed, stepped by train_step.
struct Rig {
    Model* model = nullptr;
    DataLoader loader;
    std::vector<int32_t> xh, yh;
    test::DevBuf<int32_t> xd, yd;
    explicit Rig(const Config& c)
        : xh(size_t(c.train.batch_size) * c.train.seq_len),
          yh(xh.size()),
          xd(xh.size()),
          yd(xh.size()) {
        std::string err;
        CHECK(loader.open(c.train.train_data, c.train.batch_size, c.train.seq_len, c.train.seed, 0, 1, &err), "%s",
              err.c_str());
        model = model_create(c.model, c.train.batch_size, c.train.seq_len);
        model_init_weights(model, c.train.seed);
    }
    ~Rig() { model_free(model); }
    StepResult step(const TrainConfig& tc, int s) {
        PhaseTimer timer;
        const StepBuffers buf{xh.data(), yh.data(), xd.ptr(), yd.ptr()};
        return train_step(model, &loader, tc, s, buf, &timer);
    }
    size_t n() const { return model->params_layout.num_params_padded; }
};

bool any_nonzero(const std::vector<real_t>& v) {
    for (real_t x : v)
        if (x != real_t(0)) return true;
    return false;
}

}  // namespace

TEST(step_allreduces_device_grads) {
    test::ensure_comm();
    const Config c = tiny_config("comm_step");
    Rig rig(c);
    const std::vector<real_t> params_before = download(rig.model->params, rig.n());
    reset_fake(Mode::STAGED);
    g_watch_params = rig.model->params;
    rig.step(c.train, 1);

    ASSERT_EQ(g_calls.size(), size_t(2));  // grads, then the loss
    EXPECT_TRUE(g_calls[0].kind == Kind::ALLREDUCE_AVG && g_calls[1].kind == Kind::ALLREDUCE_SUM_DOUBLE);
    const Call g = only_call(Kind::ALLREDUCE_AVG);
    EXPECT_TRUE(g.ptr == rig.model->grads);
    EXPECT_EQ(g.n, rig.n());
    EXPECT_TRUE(g.device);
    const Call l = only_call(Kind::ALLREDUCE_SUM_DOUBLE);
    EXPECT_EQ(l.n, size_t(1));
    EXPECT_TRUE(l.host);
#if defined(TSLM_BACKEND_CUDA)
    EXPECT_TRUE(!l.device);
#endif
    // After backward, before the optimizer.
    EXPECT_TRUE(any_nonzero(g_grads_at_allreduce));
    EXPECT_TRUE(std::memcmp(g_params_at_allreduce.data(), params_before.data(), rig.n() * sizeof(real_t)) == 0);
    const std::vector<real_t> params_after = download(rig.model->params, rig.n());
    EXPECT_TRUE(std::memcmp(params_after.data(), params_before.data(), rig.n() * sizeof(real_t)) != 0);
    EXPECT_EQ(g_stage_allocs, 1);
}

TEST(staged_identity_is_bit_exact) {
    test::ensure_comm();
    const Config c = tiny_config("comm_identity");
    std::vector<real_t> p[2];
    std::vector<double> loss[2];
    const Mode modes[2] = {Mode::PASS, Mode::STAGED};
    for (int i = 0; i < 2; ++i) {
        reset_fake(modes[i]);
        Rig rig(c);
        for (int s = 1; s <= 5; ++s) loss[i].push_back(rig.step(c.train, s).loss);
        p[i] = download(rig.model->params, rig.n());
        EXPECT_EQ(count_calls(Kind::ALLREDUCE_AVG), 5);
        EXPECT_EQ(g_stage_allocs, i == 0 ? 0 : 1);  // one buffer for all 5 steps
    }
    EXPECT_TRUE(p[0].size() == p[1].size() &&
                std::memcmp(p[0].data(), p[1].data(), p[0].size() * sizeof(real_t)) == 0);
    EXPECT_TRUE(loss[0] == loss[1]);
}

TEST(clip_reads_the_reduced_grads) {
    test::ensure_comm();
    const Config c = tiny_config("comm_halve");
    double norm[2];
    const Mode modes[2] = {Mode::PASS, Mode::HALVE};
    for (int i = 0; i < 2; ++i) {
        reset_fake(modes[i]);
        Rig rig(c);
        norm[i] = rig.step(c.train, 1).grad_norm;
    }
    EXPECT_TRUE(norm[0] > 0);
    EXPECT_EQ(norm[1], 0.5 * norm[0]);  // exact: every element scaled by 2^-1
}

TEST(train_run_and_bench_broadcast_device_params) {
    test::ensure_comm();
    const Config c = tiny_config("comm_run");
    Rig ref(c);  // the seed's initial weights, for the contents check
    const std::vector<real_t> init = download(ref.model->params, ref.n());

    for (int which = 0; which < 2; ++which) {
        reset_fake(Mode::STAGED);
        if (which == 0) {
            const TrainSummary s = train_run(c);
            EXPECT_EQ(s.steps, c.train.max_steps);
            EXPECT_EQ(count_calls(Kind::ALLREDUCE_AVG), c.train.max_steps);
        } else {
            BenchOptions opt;
            opt.prewarm = false;
            run_bench(c, &opt);
            EXPECT_EQ(count_calls(Kind::ALLREDUCE_AVG), c.train.max_steps);
        }
        const Call b = only_call(Kind::BROADCAST);
        EXPECT_EQ(b.root, 0);
        EXPECT_EQ(b.n, ref.n());
        EXPECT_TRUE(b.device);
        // The broadcast comes before any step. In train_run it is preceded
        // only by the data-hash exchange (one comm_allreduce_sum_double of 4
        // host doubles: two 32-bit halves of each token file's hash; the
        // checkpoint data hashes, docs/DECISIONS.md 2026-12-04).
        const size_t bi = which == 0 ? 1 : 0;
        ASSERT_TRUE(g_calls.size() > bi);
        if (which == 0)
            EXPECT_TRUE(g_calls[0].kind == Kind::ALLREDUCE_SUM_DOUBLE && g_calls[0].n == 4 && g_calls[0].host);
        EXPECT_TRUE(g_calls[bi].kind == Kind::BROADCAST);
        EXPECT_TRUE(g_broadcast_contents.size() == init.size() &&
                    std::memcmp(g_broadcast_contents.data(), init.data(), init.size() * sizeof(real_t)) == 0);
        for (const Call& k : g_calls)
            if (k.kind == Kind::ALLREDUCE_AVG) EXPECT_TRUE(k.device && k.n == ref.n());
        EXPECT_EQ(g_stage_allocs, 1);  // broadcast and every allreduce share it
    }
}

TEST_MAIN()
