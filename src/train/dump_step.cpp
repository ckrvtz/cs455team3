// dump_step.cpp: step-0 loss and gradients as a tensor file (see
// include/tslm/dump_step.h; ROADMAP §10, ROADMAP_CUDA.md §6.2, B0.5; the
// multi-rank form ROADMAP_MPI.md §6.3, M2.3).
#include "tslm/dump_step.h"

#include "tslm/backend.h"
#include "tslm/comm.h"
#include "tslm/common.h"
#include "tslm/dataset.h"
#include "tslm/model.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace tslm {

TensorFile dump_step(const Config& cfg) {
    std::string err;
    CHECK(config_validate(cfg, &err), "%s", err.c_str());
    const ModelConfig& mc = cfg.model;
    const int B = cfg.train.batch_size, T = cfg.train.seq_len;
    const int rank = comm_rank(), world = comm_size(), gB = B * world;
    const size_t ntok = size_t(B) * size_t(T);

    // The first batch train_run would see: same loader arguments (this rank's
    // B rows of the global batch, ROADMAP §4.5).
    DataLoader loader;
    CHECK(loader.open(cfg.train.train_data, B, T, cfg.train.seed, rank, world, &err), "%s", err.c_str());
    CHECK(loader.vocab_size() == uint32_t(mc.vocab_size), "dump_step: %s has vocab_size %u, the model %d",
          cfg.train.train_data.c_str(), loader.vocab_size(), mc.vocab_size);
    std::vector<int32_t> x(ntok), y(ntok);
    loader.next_batch(x.data(), y.data());

    // The whole global batch [gB, T], read by every rank from the shared file
    // with a world-1 loader (no data is sent between ranks): it goes into the
    // dump, so a serial dump at batch gB has identical tokens/targets. Each
    // rank checks that its own rows are rows [rank*B, (rank+1)*B) of it; the
    // verdict is agreed so every rank fails or passes together.
    const size_t gtok = size_t(gB) * size_t(T);
    std::vector<int32_t> gx(gtok), gy(gtok);
    if (world == 1) {
        gx = x;
        gy = y;
    } else {
        DataLoader whole;
        CHECK(whole.open(cfg.train.train_data, gB, T, cfg.train.seed, 0, 1, &err), "%s", err.c_str());
        whole.next_batch(gx.data(), gy.data());
        const size_t off = size_t(rank) * ntok;
        bool same = true;
        for (size_t i = 0; i < ntok; ++i) same = same && gx[off + i] == x[i] && gy[off + i] == y[i];
        double bad = same ? 0.0 : 1.0;
        comm_allreduce_sum_double(&bad, 1);
        CHECK(bad == 0.0, "dump_step: %d rank(s) read rows that differ from their slice of the global batch "
              "(this rank: %s)", int(bad), same ? "ok" : "differs");
    }

    Model* m = model_create(mc, B, T);
    model_init_weights(m, cfg.train.seed);
    int32_t* x_dev = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    int32_t* y_dev = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    copy_h2d(x_dev, x.data(), ntok * sizeof(int32_t));
    copy_h2d(y_dev, y.data(), ntok * sizeof(int32_t));

    // train_step's order and reductions: the gradient average over ranks,
    // then the loss summed over ranks and divided by the world size.
    const ParamLayout& L = m->params_layout;
    dev_memset(m->grads, 0, model_param_bytes(m));
    double loss = model_forward(m, x_dev, y_dev, B, T);
    model_backward(m);
    comm_allreduce_avg(m->grads, L.num_params_padded);
    comm_allreduce_sum_double(&loss, 1);
    loss /= world;
    CHECK(std::isfinite(loss), "dump_step: non-finite step-0 loss %g", loss);

    std::vector<real_t> grads(L.num_params_padded);
    copy_d2h(grads.data(), m->grads, grads.size() * sizeof(real_t));

    TensorFile tf;
    const int32_t conf[8] = {mc.vocab_size, mc.max_seq_len, mc.n_layer, mc.n_embd, mc.n_head, mc.tie_embeddings, gB, T};
    tf.add_i32("config", {8}, conf);
    const int64_t seed = static_cast<int64_t>(cfg.train.seed);
    tf.add_i64("seed", {1}, &seed);
    tf.add_i32("tokens", {uint64_t(gB), uint64_t(T)}, gx.data());
    tf.add_i32("targets", {uint64_t(gB), uint64_t(T)}, gy.data());
    tf.add_f64("loss", {1}, &loss);
    for (const TensorDesc& t : L.tensors) {
        std::vector<double> v(t.numel);
        for (size_t k = 0; k < t.numel; ++k) v[k] = static_cast<double>(grads[t.offset + k]);
        std::vector<uint64_t> dims;
        for (int d = 0; d < t.ndim; ++d) dims.push_back(uint64_t(t.shape[d]));
        tf.add_f64("grad." + t.name, dims, v.data());
    }

    dev_free(x_dev);
    dev_free(y_dev);
    model_free(m);
    return tf;
}

}  // namespace tslm
