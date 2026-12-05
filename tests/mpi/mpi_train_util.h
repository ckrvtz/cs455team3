// mpi_train_util.h: shared fixture and reference helpers for the multi-rank
// training tests (tests/mpi/test_mpi_train.cpp, test_mpi_resume.cpp;
// ROADMAP_MPI.md §6.2). Header-only, test code.
//
//   gather_world(x)      every rank's x at its own slot, summed over ranks
//   world_tag()          "np<world>", so np 2 and np 4 runs use separate files
//   fixture_chunks(vb, B) chunks of T = 8 in a fixture token file: 30, or
//                        vb * B * world when that is more, so validation's
//                        vb global batches fit at every world size (30 is
//                        enough up to world 7 with vb = B = 2; world 8 needs
//                        32; M5.2). Worlds up to 7 keep the 30-chunk file
//   tokens_file(prefix)  rank 0 writes a periodic stream of 1 + 8 *
//                        fixture_chunks(2, 2) tokens (vocab 32; 241 tokens,
//                        30 chunks of T = 8, up to world 7) into
//                        TSLM_TEST_TMPDIR; a barrier keeps the others from
//                        opening it early
//   tiny_config(prefix, run)  V=32, C=16, one layer, B = 2 per rank, T = 8,
//                        20 steps, out_dir TSLM_TEST_TMPDIR/<prefix>_runs
//   det_columns(log)     log.csv without the timing columns (step,
//                        tokens_seen, train_loss, val_loss, val_ppl, lr,
//                        grad_norm), for bit-identity checks
//   RefRun               the single-process reference: the same model and
//                        steps as train_run at global batch gB = B * world,
//                        computed by one process with no comm call (loader
//                        rank 0 of world 1): zero grads, forward, backward,
//                        lr_at, clip_grad_norm, adamw_update (train_step's
//                        order without the allreduce), and the validation
//                        mean over the first val_batches fixed batches
//                        (evaluate's definition without the allreduce).
#pragma once

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <string>
#include <vector>

#include "../test_util.h"
#include "tslm/backend.h"
#include "tslm/checkpoint.h"
#include "tslm/comm.h"
#include "tslm/config.h"
#include "tslm/dataset.h"
#include "tslm/model.h"
#include "tslm/optim.h"
#include "tslm/token_file.h"

namespace tslm {
namespace mpitest {

inline std::vector<double> gather_world(double mine) {
    std::vector<double> v(static_cast<size_t>(comm_size()), 0.0);
    v[static_cast<size_t>(comm_rank())] = mine;
    comm_allreduce_sum_double(v.data(), comm_size());
    return v;
}

inline std::string world_tag() { return "np" + std::to_string(comm_size()); }

inline uint64_t fixture_chunks(int val_batches, int batch_size) {
    const uint64_t need = uint64_t(val_batches) * uint64_t(batch_size) * uint64_t(comm_size());
    return need > 30 ? need : 30;
}

inline std::string tokens_file(const std::string& prefix) {
    const std::string path = test::tmp_dir() + "/" + prefix + "_tokens_" + world_tag() + ".bin";
    if (comm_rank() == 0) {
        const uint64_t n = 1 + 8 * fixture_chunks(2, 2);  // tiny_config: val_batches 2, batch_size 2
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f, "cannot write %s", path.c_str());
        TokenFileHeader h;
        h.vocab_size = 32;
        h.num_tokens = n;
        unsigned char hdr[TOKEN_FILE_HEADER_BYTES];
        encode_token_header(h, hdr);
        CHECK(std::fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr), "write %s", path.c_str());
        for (uint64_t p = 0; p < n; ++p) {
            const unsigned char b[2] = {static_cast<unsigned char>((p * 5) % 13), 0};
            CHECK(std::fwrite(b, 1, 2, f) == 2, "write %s", path.c_str());
        }
        CHECK(std::fclose(f) == 0, "close %s", path.c_str());
    }
    comm_barrier();
    return path;
}

inline Config tiny_config(const std::string& prefix, const std::string& run_name) {
    Config c;
    c.model.vocab_size = 32;
    c.model.max_seq_len = 16;
    c.model.n_layer = 1;
    c.model.n_embd = 16;
    c.model.n_head = 2;
    const std::string data = tokens_file(prefix);
    c.train.run_name = run_name + "_" + world_tag();
    c.train.out_dir = test::tmp_dir() + "/" + prefix + "_runs";
    c.train.train_data = data;
    c.train.val_data = data;
    c.train.val_batches = 2;
    c.train.batch_size = 2;
    c.train.seq_len = 8;
    c.train.max_steps = 20;
    c.train.warmup_steps = 3;
    c.train.lr = 1e-2;
    c.train.log_every = 5;
    c.train.eval_every = 10;
    c.train.ckpt_every = 0;
    return c;
}

inline bool file_exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

// Removes the regular files directly inside `dir`, then `dir` itself (run
// directories have no subdirectories). A missing dir is not an error.
inline void remove_run_dir(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return;
    while (const dirent* e = ::readdir(d)) {
        const std::string name = e->d_name;
        if (name == "." || name == "..") continue;
        CHECK(std::remove((dir + "/" + name).c_str()) == 0, "cannot remove %s/%s", dir.c_str(), name.c_str());
    }
    ::closedir(d);
    CHECK(::rmdir(dir.c_str()) == 0, "cannot remove directory %s", dir.c_str());
}

inline std::string det_columns(const std::string& log) {
    std::string out;
    size_t pos = 0;
    while (pos < log.size()) {
        size_t nl = log.find('\n', pos);
        if (nl == std::string::npos) nl = log.size();
        const std::string line = log.substr(pos, nl - pos);
        pos = nl + 1;
        int col = 0;
        std::string f;
        for (size_t i = 0; i <= line.size(); ++i) {
            if (i == line.size() || line[i] == ',') {
                if (col <= 6) out += f + "|";
                f.clear();
                ++col;
            } else {
                f += line[i];
            }
        }
        out += "\n";
    }
    return out;
}

class RefRun {
public:
    explicit RefRun(const Config& c) : c_(c) {
        gB_ = c.train.batch_size * comm_size();
        T_ = c.train.seq_len;
        std::string err;
        CHECK(loader_.open(c.train.train_data, gB_, T_, c.train.seed, 0, 1, &err), "%s", err.c_str());
        CHECK(val_.open(c.train.val_data, gB_, T_, c.train.seed, 0, 1, &err), "%s", err.c_str());
        model_ = model_create(c.model, gB_, T_);
        model_init_weights(model_, c.train.seed);
        const size_t ntok = size_t(gB_) * size_t(T_);
        xh_.resize(ntok);
        yh_.resize(ntok);
        xd_ = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
        yd_ = static_cast<int32_t*>(dev_malloc(ntok * sizeof(int32_t)));
    }
    ~RefRun() {
        dev_free(xd_);
        dev_free(yd_);
        model_free(model_);
    }
    RefRun(const RefRun&) = delete;
    RefRun& operator=(const RefRun&) = delete;

    // Runs steps step_+1 .. last; returns the loss of each.
    std::vector<double> train_to(int last) {
        std::vector<double> losses;
        for (int step = step_ + 1; step <= last; ++step) {
            loader_.next_batch(xh_.data(), yh_.data());
            upload();
            dev_memset(model_->grads, 0, model_param_bytes(model_));
            losses.push_back(model_forward(model_, xd_, yd_, gB_, T_));
            model_backward(model_);
            const double lr = lr_at(c_.train, step);
            clip_grad_norm(model_, c_.train.grad_clip);
            adamw_update(model_, c_.train, step, lr);
            step_ = step;
        }
        return losses;
    }

    double val_loss() {
        double sum = 0.0;
        for (int i = 0; i < c_.train.val_batches; ++i) {
            val_.fixed_batch(static_cast<uint64_t>(i), xh_.data(), yh_.data());
            upload();
            sum += model_forward(model_, xd_, yd_, gB_, T_);
        }
        return sum / c_.train.val_batches;
    }

    // A checkpoint of the reference at its current step (any rank may call;
    // the caller decides which rank writes).
    void save(const std::string& path) const {
        CheckpointInfo ck;
        ck.step = static_cast<uint64_t>(step_);
        ck.tokens_seen = uint64_t(step_) * uint64_t(gB_) * uint64_t(T_);
        ck.loader = loader_.state();
        ck.seed = c_.train.seed;
        ck.global_batch = static_cast<uint32_t>(gB_);
        ck.seq_len = static_cast<uint32_t>(T_);
        // The data hashes, as train_run records them (checkpoint.h).
        ck.train_data_hash = loader_.content_hash();
        DataLoader val;
        std::string err;
        CHECK(val.open(c_.train.val_data, 1, T_, c_.train.seed, 0, 1, &err), "%s", err.c_str());
        ck.val_data_hash = val.content_hash();
        checkpoint_save(path, model_, ck);
    }

    int global_batch() const { return gB_; }

private:
    void upload() {
        copy_h2d(xd_, xh_.data(), xh_.size() * sizeof(int32_t));
        copy_h2d(yd_, yh_.data(), yh_.size() * sizeof(int32_t));
    }

    Config c_;
    int gB_ = 0, T_ = 0, step_ = 0;
    DataLoader loader_, val_;
    Model* model_ = nullptr;
    std::vector<int32_t> xh_, yh_;
    int32_t* xd_ = nullptr;
    int32_t* yd_ = nullptr;
};

}  // namespace mpitest
}  // namespace tslm
