// test_mpi_shard.cpp: sharding equivalence (ROADMAP_MPI.md §6.2, M2.1; ROADMAP
// §4.5, §10; D-M3), run by `make COMM=mpi test-mpi` at np 2 and 4.
//
// A single process with global batch gB must see the same data and compute
// the same loss and gradients as `world` ranks with micro-batch B = gB/world
// whose gradients are averaged by comm_allreduce_avg and whose losses are
// averaged by comm_allreduce_sum_double / world (the train_step path).
//
// Workload: configs/smoke.cfg's model and seed on the committed fixture
// tests/fixtures/smoke_train.bin, T = 32, gB = 8 (B = 4 at np 2, 2 at np 4).
// Every rank builds the single-process reference itself (model with batch gB,
// loader with rank 0 of world 1, no comm calls), so every rank can compare
// without rank-dependent collectives.
//
// Cases:
//   loader_rows_match_the_single_process_batch: each rank's x and y rows,
//     hashed per row and gathered into a gB-slot vector by
//     comm_allreduce_sum_double, equal the reference rows, for the first two
//     steps and for the two steps across the first epoch boundary.
//   loss_and_grads_match_the_single_process_step: one zero-grad, forward,
//     backward, allreduce step; loss rel < 1e-4 and every parameter
//     tensor's gradient rel-L2 < 1e-3 against the reference (ROADMAP §10).
//     Rank 0 prints the worst values. On the CPU the differences are
//     rounding-level (the batch is summed in a different order).
#include "mpi_test.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "tslm/backend.h"
#include "tslm/config.h"
#include "tslm/dataset.h"
#include "tslm/model.h"
#include "tslm/token_file.h"

using namespace tslm;

namespace {

constexpr int GLOBAL_BATCH = 8;
constexpr const char* FIXTURE = "tests/fixtures/smoke_train.bin";

}  // namespace

MPI_TEST_REQUIRE(GLOBAL_BATCH % comm_size() == 0);

namespace {

Config smoke_config() {
    Config c;
    std::string err;
    CHECK(config_load_file("configs/smoke.cfg", &c, &err), "%s", err.c_str());
    return c;
}

// fnv1a64 of n int32s, masked to 52 bits (exact in a double).
double row_hash(const int32_t* p, size_t n) {
    const uint64_t h = fnv1a64(FNV1A64_INIT, p, n * sizeof(int32_t));
    return static_cast<double>(h & ((uint64_t(1) << 52) - 1));
}

// One step's rows: reference hashes of all gB rows, and each rank's rows
// placed at their global slots and summed over ranks.
void compare_rows(DataLoader* ref, DataLoader* mine, const char* label) {
    const int T = ref->seq_len(), gB = ref->batch_size(), B = mine->batch_size(), rank = comm_rank();
    std::vector<int32_t> rx(size_t(gB) * T), ry(size_t(gB) * T), x(size_t(B) * T), y(size_t(B) * T);
    ref->next_batch(rx.data(), ry.data());
    mine->next_batch(x.data(), y.data());
    std::vector<double> got(2 * size_t(gB), 0.0);
    for (int i = 0; i < B; ++i) {
        const size_t g = size_t(rank) * B + i;
        got[2 * g] = row_hash(&x[size_t(i) * T], size_t(T));
        got[2 * g + 1] = row_hash(&y[size_t(i) * T], size_t(T));
    }
    comm_allreduce_sum_double(got.data(), 2 * gB);
    for (int g = 0; g < gB; ++g) {
        MPI_EXPECT(got[2 * size_t(g)] == row_hash(&rx[size_t(g) * T], size_t(T)),
                   "%s: global row %d (rank %d's row %d): x differs from the single-process batch", label, g, g / B,
                   g % B);
        MPI_EXPECT(got[2 * size_t(g) + 1] == row_hash(&ry[size_t(g) * T], size_t(T)),
                   "%s: global row %d (rank %d's row %d): y differs from the single-process batch", label, g, g / B,
                   g % B);
    }
}

struct StepOut {
    double loss = 0;
    std::vector<real_t> grads;  // num_params_padded, host copy
};

// zero grads -> forward -> backward on the first batch of `loader`.
StepOut one_step(const Config& c, DataLoader* loader, bool sharded) {
    const int B = loader->batch_size(), T = loader->seq_len();
    Model* m = model_create(c.model, B, T);
    model_init_weights(m, c.train.seed);
    const size_t np = m->params_layout.num_params_padded;
    if (sharded) comm_broadcast(m->params, np, 0);  // as train_run does
    const size_t ntok = size_t(B) * size_t(T);
    std::vector<int32_t> xh(ntok), yh(ntok);
    loader->next_batch(xh.data(), yh.data());
    int32_t* xd = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    int32_t* yd = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    copy_h2d(xd, xh.data(), ntok * sizeof(int32_t));
    copy_h2d(yd, yh.data(), ntok * sizeof(int32_t));
    dev_memset(m->grads, 0, model_param_bytes(m));
    StepOut out;
    out.loss = model_forward(m, xd, yd, B, T);
    model_backward(m);
    if (sharded) {
        comm_allreduce_avg(m->grads, np);
        comm_allreduce_sum_double(&out.loss, 1);
        out.loss /= comm_size();
    }
    out.grads.resize(np);
    copy_d2h(out.grads.data(), m->grads, np * sizeof(real_t));
    dev_free(xd);
    dev_free(yd);
    model_free(m);
    return out;
}

void open_loaders(const Config& c, DataLoader* ref, DataLoader* mine) {
    std::string err;
    const int T = c.train.seq_len, world = comm_size();
    CHECK(ref->open(FIXTURE, GLOBAL_BATCH, T, c.train.seed, 0, 1, &err), "%s", err.c_str());
    CHECK(mine->open(FIXTURE, GLOBAL_BATCH / world, T, c.train.seed, comm_rank(), world, &err), "%s", err.c_str());
}

}  // namespace

MPI_TEST_CASE(loader_rows_match_the_single_process_batch) {
    const Config c = smoke_config();
    DataLoader ref, mine;
    open_loaders(c, &ref, &mine);
    compare_rows(&ref, &mine, "epoch 0 step 0");
    compare_rows(&ref, &mine, "epoch 0 step 1");
    // The last step of epoch 0, then the first of epoch 1 (a new permutation).
    LoaderState s;
    s.epoch = 0;
    s.step = ref.steps_per_epoch() - 1;
    ref.set_state(s);
    mine.set_state(s);
    compare_rows(&ref, &mine, "epoch 0 last step");
    compare_rows(&ref, &mine, "epoch 1 step 0");
    MPI_EXPECT(ref.state().epoch == 1 && mine.state().epoch == 1 && ref.state().step == mine.state().step,
               "loader states differ after the epoch boundary");
}

MPI_TEST_CASE(loss_and_grads_match_the_single_process_step) {
    const Config c = smoke_config();
    DataLoader ref_loader, my_loader;
    open_loaders(c, &ref_loader, &my_loader);
    const StepOut ref = one_step(c, &ref_loader, false);
    const StepOut got = one_step(c, &my_loader, true);

    const double loss_rel = std::fabs(got.loss - ref.loss) / std::fabs(ref.loss);
    MPI_EXPECT(loss_rel < 1e-4, "loss %.9g vs single-process %.9g: rel %.3e >= 1e-4", got.loss, ref.loss, loss_rel);

    Model* probe = model_create(c.model, 1, c.train.seq_len);  // for the tensor list only
    double worst = 0.0;
    std::string worst_name = "-";
    for (const TensorDesc& t : probe->params_layout.tensors) {
        double num = 0.0, den = 0.0;
        for (size_t i = t.offset; i < t.offset + t.numel; ++i) {
            const double d = double(got.grads[i]) - double(ref.grads[i]);
            num += d * d;
            den += double(ref.grads[i]) * double(ref.grads[i]);
        }
        const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        MPI_EXPECT(std::isfinite(rel) && rel < 1e-3, "grad %s: rel-L2 %.3e >= 1e-3", t.name.c_str(), rel);
        if (!(rel <= worst)) {
            worst = rel;
            worst_name = t.name;
        }
    }
    const size_t ntensors = probe->params_layout.tensors.size();
    model_free(probe);
    if (comm_rank() == 0) {
        std::printf("    gB %d = %d ranks x B %d: loss %.9f vs single-process %.9f, rel %.3e (tol 1e-4)\n",
                    GLOBAL_BATCH, comm_size(), GLOBAL_BATCH / comm_size(), got.loss, ref.loss, loss_rel);
        std::printf("    worst grad rel-L2 %.3e in %s over %zu tensors (tol 1e-3)\n", worst, worst_name.c_str(),
                    ntensors);
        std::fflush(stdout);
    }
}

MPI_TEST_MAIN()
