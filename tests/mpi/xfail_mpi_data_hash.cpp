// xfail_mpi_data_hash.cpp: an EXPECTED-FAILURE program (checkpoint data
// hashes, docs/DECISIONS.md 2026-12-04). `make COMM=mpi test-mpi` runs every
// tests/mpi/xfail_mpi_*.cpp at each world size in MPI_TEST_NP and passes it
// only if the launch exits non-zero (a timeout does not count) and its output
// contains the text on the "expect-failure:" line below.
//
// expect-failure: pass --allow_data_change 1 if that is intended
//
// `world` ranks train 4 steps on one token file and checkpoint, then resume
// that checkpoint on a second file of the same size with other tokens. The
// checkpoint's train data hash differs, so train_run must stop. Every rank
// receives rank 0's hashes and reads the same checkpoint, so every rank takes
// the same decision before any further collective (no deadlock: a timeout
// fails this program). If the resume runs, the program reports that and
// exits with status 1 without the expected text, so make reports a failure.
#include "mpi_test.h"

#include <cstdio>
#include <string>

#include "../test_util.h"
#include "tslm/config.h"
#include "tslm/token_file.h"
#include "tslm/train.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

namespace {

// Periodic tokens, vocab 32; `mod` changes the content, not the size. 30
// chunks of T = 8, or as many as validation needs (val_batches 2 x batch_size
// 2 x world) when that is more, so the run also starts at world 8 (M5.2).
std::string write_tokens(const std::string& path, int mod) {
    if (comm_rank() == 0) {
        const uint64_t need = uint64_t(2) * 2 * uint64_t(comm_size());
        const uint64_t n = 1 + 8 * (need > 30 ? need : 30);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f, "cannot write %s", path.c_str());
        TokenFileHeader h;
        h.vocab_size = 32;
        h.num_tokens = n;
        unsigned char hdr[TOKEN_FILE_HEADER_BYTES];
        encode_token_header(h, hdr);
        CHECK(std::fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr), "write %s", path.c_str());
        for (uint64_t p = 0; p < n; ++p) {
            const unsigned char b[2] = {static_cast<unsigned char>((p * 5) % uint64_t(mod)), 0};
            CHECK(std::fwrite(b, 1, 2, f) == 2, "write %s", path.c_str());
        }
        CHECK(std::fclose(f) == 0, "close %s", path.c_str());
    }
    comm_barrier();  // no rank opens the file before rank 0 has written it
    return path;
}

}  // namespace

MPI_TEST_CASE(resume_on_other_data_stops_every_rank) {
    const std::string tag = "np" + std::to_string(comm_size());
    const std::string data = write_tokens(test::tmp_dir() + "/xfail_dh_tokens_" + tag + ".bin", 13);
    const std::string other = write_tokens(test::tmp_dir() + "/xfail_dh_other_" + tag + ".bin", 11);

    Config c;
    c.model.vocab_size = 32;
    c.model.max_seq_len = 16;
    c.model.n_layer = 1;
    c.model.n_embd = 16;
    c.model.n_head = 2;
    c.train.run_name = "xfail_dh_" + tag;
    c.train.out_dir = test::tmp_dir() + "/mpi_train_runs";
    c.train.train_data = data;
    c.train.val_data = data;
    c.train.val_batches = 2;
    c.train.batch_size = 2;
    c.train.seq_len = 8;
    c.train.max_steps = 4;
    c.train.warmup_steps = 2;
    c.train.lr = 1e-2;
    c.train.ckpt_every = 0;  // the final checkpoint only (step 4)
    train_run(c);

    Config r = c;
    r.train.run_name = "xfail_dh_resumed_" + tag;
    r.train.resume = run_dir(c) + "/ckpt_4.bin";
    r.train.train_data = other;
    r.train.max_steps = 8;
    train_run(r);
    MPI_EXPECT(false, "the resume on other train data was not refused");
}

MPI_TEST_MAIN()
