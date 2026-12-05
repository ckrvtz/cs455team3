// xfail_mpi_sync_check.cpp: an EXPECTED-FAILURE program (ROADMAP_MPI.md M1.4,
// D-M11). `make COMM=mpi test-mpi` runs every tests/mpi/xfail_mpi_*.cpp at
// each world size in MPI_TEST_NP and passes it only if the launch exits
// non-zero (a timeout does not count) and its output contains the text on
// the "expect-failure:" line below.
//
// expect-failure: sync check failed after step 1: rank
//
// The last rank trains with twice the learning rate of the others: a
// per-rank perturbation of params planted through the config, with no
// test-only code path in the library. The gradients are averaged as usual,
// so the ranks' params first differ after step 1's AdamW update, and the
// rank-agreement check (sync_check_every = 1) must abort every rank there
// (the check after the initial broadcast passes). If train_run returns, the
// perturbation went unnoticed: the program reports that and exits with
// status 1, and its output lacks the expected text, so make reports a
// failure.
#include "mpi_test.h"

#include <cstdio>
#include <string>

#include "../test_util.h"
#include "tslm/config.h"
#include "tslm/token_file.h"
#include "tslm/train.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

MPI_TEST_CASE(perturbed_last_rank_is_caught) {
    const std::string tag = "np" + std::to_string(comm_size());
    const std::string data = test::tmp_dir() + "/xfail_sync_tokens_" + tag + ".bin";
    if (comm_rank() == 0) {
        // Periodic tokens, vocab 32: 30 chunks of T = 8, or as many as
        // validation needs (val_batches 2 x batch_size 2 x world) when that is
        // more, so the run also starts at world 8 (M5.2).
        const uint64_t need = uint64_t(2) * 2 * uint64_t(comm_size());
        const uint64_t n = 1 + 8 * (need > 30 ? need : 30);
        std::FILE* f = std::fopen(data.c_str(), "wb");
        CHECK(f, "cannot write %s", data.c_str());
        TokenFileHeader h;
        h.vocab_size = 32;
        h.num_tokens = n;
        unsigned char hdr[TOKEN_FILE_HEADER_BYTES];
        encode_token_header(h, hdr);
        CHECK(std::fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr), "write %s", data.c_str());
        for (uint64_t p = 0; p < n; ++p) {
            const unsigned char b[2] = {static_cast<unsigned char>((p * 5) % 13), 0};
            CHECK(std::fwrite(b, 1, 2, f) == 2, "write %s", data.c_str());
        }
        CHECK(std::fclose(f) == 0, "close %s", data.c_str());
    }
    comm_barrier();  // no rank opens the file before rank 0 has written it

    Config c;
    c.model.vocab_size = 32;
    c.model.max_seq_len = 16;
    c.model.n_layer = 1;
    c.model.n_embd = 16;
    c.model.n_head = 2;
    c.train.run_name = "xfail_sync_" + tag;
    c.train.out_dir = test::tmp_dir() + "/mpi_train_runs";
    c.train.train_data = data;
    c.train.val_data = data;
    c.train.val_batches = 2;
    c.train.batch_size = 2;
    c.train.seq_len = 8;
    c.train.max_steps = 5;
    c.train.warmup_steps = 3;
    c.train.lr = comm_rank() == comm_size() - 1 ? 2e-2 : 1e-2;  // the planted perturbation
    c.train.ckpt_every = 0;
    c.train.sync_check_every = 1;
    train_run(c);
    MPI_EXPECT(false, "the perturbed last rank was not caught by the sync check");
}

MPI_TEST_MAIN()
