// dump_step.cpp: step-0 loss and gradients as a tensor file (see
// include/tslm/dump_step.h; ROADMAP §10, ROADMAP_CUDA.md §6.2, B0.5).
#include "tslm/dump_step.h"

#include "tslm/backend.h"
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
    const size_t ntok = size_t(B) * size_t(T);

    // The first batch train_run would see: same loader arguments, rank 0 of 1.
    DataLoader loader;
    CHECK(loader.open(cfg.train.train_data, B, T, cfg.train.seed, 0, 1, &err), "%s", err.c_str());
    CHECK(loader.vocab_size() == uint32_t(mc.vocab_size), "dump_step: %s has vocab_size %u, the model %d",
          cfg.train.train_data.c_str(), loader.vocab_size(), mc.vocab_size);
    std::vector<int32_t> x(ntok), y(ntok);
    loader.next_batch(x.data(), y.data());

    Model* m = model_create(mc, B, T);
    model_init_weights(m, cfg.train.seed);
    int32_t* x_dev = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    int32_t* y_dev = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    copy_h2d(x_dev, x.data(), ntok * sizeof(int32_t));
    copy_h2d(y_dev, y.data(), ntok * sizeof(int32_t));

    dev_memset(m->grads, 0, model_param_bytes(m));
    const double loss = model_forward(m, x_dev, y_dev, B, T);
    model_backward(m);
    CHECK(std::isfinite(loss), "dump_step: non-finite step-0 loss %g", loss);

    const ParamLayout& L = m->params_layout;
    std::vector<real_t> grads(L.num_params_padded);
    copy_d2h(grads.data(), m->grads, grads.size() * sizeof(real_t));

    TensorFile tf;
    const int32_t conf[8] = {mc.vocab_size, mc.max_seq_len, mc.n_layer, mc.n_embd, mc.n_head, mc.tie_embeddings, B, T};
    tf.add_i32("config", {8}, conf);
    const int64_t seed = static_cast<int64_t>(cfg.train.seed);
    tf.add_i64("seed", {1}, &seed);
    tf.add_i32("tokens", {uint64_t(B), uint64_t(T)}, x.data());
    tf.add_i32("targets", {uint64_t(B), uint64_t(T)}, y.data());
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
