// test_mpi_dump_step.cpp: the multi-rank dump_step (ROADMAP_MPI.md §6.3,
// M2.3), run by `make COMM=mpi test-mpi` at np 2 and 4.
//
// dump_step at `world` ranks with batch B = gB / world must write what a
// single process at batch gB computes: the same config (with gB), seed,
// tokens and targets bit for bit, the loss within rel 1e-4 and every
// gradient within rel-L2 1e-3 (compare_tensor_files, the bounds that
// scripts/equiv.sh applies with EQUIV_B=mpi).
//
// Workload: configs/smoke.cfg's model and seed on the committed fixture
// tests/fixtures/smoke_train.bin, T = 32, gB = 8. The reference is built by
// every rank without any comm call (model at batch gB, loader rank 0 of
// world 1, zero grads, forward, backward: dump_step's world-1 path), since
// dump_step itself is a collective and cannot run at world 1 inside a
// multi-rank launch.
//
// Cases:
//   matches_a_single_process_dump: rank 0 compares its dump with the
//     reference and prints the loss rel and the worst gradient rel-L2.
//   every_rank_returns_the_same_dump: the fnv1a64 of each rank's loss and
//     gradients, gathered, equals rank 0's (the allreduce leaves every rank
//     with the same bits).
#include "mpi_test.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "mpi_train_util.h"
#include "tslm/backend.h"
#include "tslm/config.h"
#include "tslm/dataset.h"
#include "tslm/dump_step.h"
#include "tslm/model.h"
#include "tslm/tensor_compare.h"
#include "tslm/token_file.h"

using namespace tslm;

namespace {

constexpr int GLOBAL_BATCH = 8;

}  // namespace

MPI_TEST_REQUIRE(GLOBAL_BATCH % comm_size() == 0);

namespace {

Config smoke_config(int batch) {
    Config c;
    std::string err;
    CHECK(config_load_file("configs/smoke.cfg", &c, &err), "%s", err.c_str());
    c.train.train_data = "tests/fixtures/smoke_train.bin";
    c.train.val_data = "tests/fixtures/smoke_val.bin";
    c.train.batch_size = batch;
    return c;
}

// dump_step's world-1 computation at batch gB, with no comm call.
TensorFile reference_dump(const Config& c) {
    const ModelConfig& mc = c.model;
    const int B = c.train.batch_size, T = c.train.seq_len;
    const size_t ntok = size_t(B) * size_t(T);
    std::string err;
    DataLoader loader;
    CHECK(loader.open(c.train.train_data, B, T, c.train.seed, 0, 1, &err), "%s", err.c_str());
    std::vector<int32_t> x(ntok), y(ntok);
    loader.next_batch(x.data(), y.data());
    Model* m = model_create(mc, B, T);
    model_init_weights(m, c.train.seed);
    int32_t* xd = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    int32_t* yd = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    copy_h2d(xd, x.data(), ntok * sizeof(int32_t));
    copy_h2d(yd, y.data(), ntok * sizeof(int32_t));
    dev_memset(m->grads, 0, model_param_bytes(m));
    const double loss = model_forward(m, xd, yd, B, T);
    model_backward(m);
    const ParamLayout& L = m->params_layout;
    std::vector<real_t> g(L.num_params_padded);
    copy_d2h(g.data(), m->grads, g.size() * sizeof(real_t));

    TensorFile tf;
    const int32_t conf[8] = {mc.vocab_size, mc.max_seq_len, mc.n_layer, mc.n_embd, mc.n_head, mc.tie_embeddings, B, T};
    tf.add_i32("config", {8}, conf);
    const int64_t seed = static_cast<int64_t>(c.train.seed);
    tf.add_i64("seed", {1}, &seed);
    tf.add_i32("tokens", {uint64_t(B), uint64_t(T)}, x.data());
    tf.add_i32("targets", {uint64_t(B), uint64_t(T)}, y.data());
    tf.add_f64("loss", {1}, &loss);
    for (const TensorDesc& t : L.tensors) {
        std::vector<double> v(t.numel);
        for (size_t k = 0; k < t.numel; ++k) v[k] = static_cast<double>(g[t.offset + k]);
        std::vector<uint64_t> dims;
        for (int d = 0; d < t.ndim; ++d) dims.push_back(uint64_t(t.shape[d]));
        tf.add_f64("grad." + t.name, dims, v.data());
    }
    dev_free(xd);
    dev_free(yd);
    model_free(m);
    return tf;
}

// fnv1a64 of the loss and every gradient tensor's values, masked to 52 bits
// (exact in a double).
double dump_hash(const TensorFile& tf) {
    uint64_t h = FNV1A64_INIT;
    for (const auto& t : tf.tensors) {
        if (t.name != "loss" && t.name.compare(0, 5, "grad.") != 0) continue;
        for (size_t k = 0; k < t.numel(); ++k) {
            const double v = t.f(k);
            h = fnv1a64(h, &v, sizeof(v));
        }
    }
    return static_cast<double>(h & ((uint64_t(1) << 52) - 1));
}

}  // namespace

MPI_TEST_CASE(matches_a_single_process_dump) {
    const TensorFile mine = dump_step(smoke_config(GLOBAL_BATCH / comm_size()));
    const TensorFile ref = reference_dump(smoke_config(GLOBAL_BATCH));
    if (comm_rank() == 0) {
        const CompareResult r = compare_tensor_files(ref, mine, 1e-4, 1e-3);
        MPI_EXPECT(r.pass, "dump at %d ranks x B %d vs single process at gB %d:\n%s", comm_size(),
                   GLOBAL_BATCH / comm_size(), GLOBAL_BATCH, format_compare_result(r).c_str());
        double loss_rel = 0, worst = 0;
        std::string worst_name;
        for (const CompareRow& row : r.rows) {
            if (row.name == "loss") loss_rel = row.value;
            if (row.metric == "rel-L2" && row.value >= worst) {
                worst = row.value;
                worst_name = row.name;
            }
        }
        std::printf("    %d ranks x B %d vs gB %d: loss rel %.3e (tol 1e-4), worst grad rel-L2 %.3e %s (tol 1e-3)\n",
                    comm_size(), GLOBAL_BATCH / comm_size(), GLOBAL_BATCH, loss_rel, worst, worst_name.c_str());
        std::fflush(stdout);
    }
}

MPI_TEST_CASE(every_rank_returns_the_same_dump) {
    const TensorFile mine = dump_step(smoke_config(GLOBAL_BATCH / comm_size()));
    const double h = dump_hash(mine);
    const std::vector<double> all = mpitest::gather_world(h);
    for (int r = 1; r < comm_size(); ++r)
        MPI_EXPECT(all[size_t(r)] == all[0], "rank %d's dump hash %.0f differs from rank 0's %.0f", r,
                   all[size_t(r)], all[0]);
}

MPI_TEST_MAIN()
