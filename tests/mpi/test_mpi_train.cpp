// test_mpi_train.cpp: train_run across ranks (ROADMAP_MPI.md §6.2), run by
// `make COMM=mpi test-mpi` at np 2 and 4.
//
// M1.3: case (4), the wall-clock budget (D-M7): with max_minutes > 0, rank
// 0's clock decides and every rank stops at the same step with
// stopped_by_time set; with a budget that is never reached, every rank runs
// to max_steps; and the other ranks' clocks are ignored (simulated with
// per-rank budgets).
// M1.4: case (2), params agree across ranks after every step
// (sync_check_every = 1; a mismatch would abort the program, D-M11), and
// rank 0's manifest.txt records the world size and the key. The planted
// per-rank perturbation that the check must catch is the expected-failure
// program xfail_mpi_sync_check.cpp.
// Later tasks add the other §6.2 cases (determinism, rank-0-only files,
// validation agreement, equivalence with a single process).
//
// Fixture: a tiny model (V=32, C=16, one layer) on a 241-token periodic
// stream written by rank 0 into TSLM_TEST_TMPDIR (which every rank must see),
// with batch_size 2 per rank. Run directories are named after the world size
// so np 2 and np 4 do not share one.
#include "mpi_test.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../test_util.h"
#include "tslm/config.h"
#include "tslm/token_file.h"
#include "tslm/train.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

namespace {

// Every rank's value at its own slot, summed: each rank gets all values.
std::vector<double> gather_world(double mine) {
    std::vector<double> v(static_cast<size_t>(comm_size()), 0.0);
    v[static_cast<size_t>(comm_rank())] = mine;
    comm_allreduce_sum_double(v.data(), comm_size());
    return v;
}

std::string world_tag() { return "np" + std::to_string(comm_size()); }

// Rank 0 writes the token file (1 + 8*30 tokens, vocab 32); the barrier
// keeps the other ranks from opening it before it is complete.
std::string tokens_file() {
    const std::string path = test::tmp_dir() + "/mpi_train_tokens_" + world_tag() + ".bin";
    if (comm_rank() == 0) {
        const uint64_t n = 1 + 8 * 30;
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

Config tiny_config(const std::string& run_name) {
    Config c;
    c.model.vocab_size = 32;
    c.model.max_seq_len = 16;
    c.model.n_layer = 1;
    c.model.n_embd = 16;
    c.model.n_head = 2;
    const std::string data = tokens_file();
    c.train.run_name = run_name + "_" + world_tag();
    c.train.out_dir = test::tmp_dir() + "/mpi_train_runs";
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

// Every rank's summary agrees on steps, stopped_by_time and the final losses.
void expect_summaries_agree(const TrainSummary& s) {
    const std::vector<double> steps = gather_world(s.steps);
    const std::vector<double> timed = gather_world(s.stopped_by_time ? 1.0 : 0.0);
    const std::vector<double> loss = gather_world(s.final_loss);
    const std::vector<double> val = gather_world(s.final_val_loss);
    for (int r = 1; r < comm_size(); ++r) {
        const size_t q = static_cast<size_t>(r);
        MPI_EXPECT(steps[q] == steps[0], "rank %d stopped at step %g, rank 0 at %g", r, steps[q], steps[0]);
        MPI_EXPECT(timed[q] == timed[0], "rank %d stopped_by_time %g, rank 0 %g", r, timed[q], timed[0]);
        MPI_EXPECT(loss[q] == loss[0], "rank %d final loss %.17g, rank 0 %.17g", r, loss[q], loss[0]);
        MPI_EXPECT(val[q] == val[0], "rank %d final val loss %.17g, rank 0 %.17g", r, val[q], val[0]);
    }
}

}  // namespace

// (2) sync_check_every = 1: every rank's params hash equals rank 0's after
// the initial broadcast and after each of the 20 steps (train_run aborts on
// every rank otherwise). Rank 0's manifest.txt records the world size.
MPI_TEST_CASE(params_agree_after_every_step) {
    Config c = tiny_config("sync");
    c.train.sync_check_every = 1;
    const TrainSummary s = train_run(c);
    MPI_EXPECT(s.steps == 20, "stopped at step %d, expected 20", s.steps);
    expect_summaries_agree(s);
    if (comm_rank() == 0) {
        std::ifstream f(run_dir(c) + "/manifest.txt");
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string want = "# world_size: " + std::to_string(comm_size()) + "\n";
        MPI_EXPECT(ss.str().find(want) != std::string::npos, "manifest.txt lacks '# world_size: %d'", comm_size());
        MPI_EXPECT(ss.str().find("sync_check_every=1\n") != std::string::npos,
                   "manifest.txt lacks sync_check_every=1");
    }
}

// (4) A budget of 1e-9 min (60 ns) is spent by the end of step 1 on rank 0:
// every rank stops there, with stopped_by_time and the same final losses.
MPI_TEST_CASE(budget_stops_every_rank_at_the_same_step) {
    Config c = tiny_config("budget");
    c.train.max_minutes = 1e-9;
    const TrainSummary s = train_run(c);
    MPI_EXPECT(s.steps == 1, "stopped at step %d, expected 1", s.steps);
    MPI_EXPECT(s.stopped_by_time, "stopped_by_time is false");
    MPI_EXPECT(s.tokens_seen == uint64_t(16) * uint64_t(comm_size()), "tokens_seen %llu",
               static_cast<unsigned long long>(s.tokens_seen));
    expect_summaries_agree(s);
}

// (4, control) A budget that is never reached: every rank runs all 20 steps
// and none reports stopped_by_time.
MPI_TEST_CASE(unreached_budget_runs_to_max_steps) {
    Config c = tiny_config("budget_ref");
    c.train.max_minutes = 60;
    const TrainSummary s = train_run(c);
    MPI_EXPECT(s.steps == 20, "stopped at step %d, expected 20", s.steps);
    MPI_EXPECT(!s.stopped_by_time, "stopped_by_time is true");
    expect_summaries_agree(s);
}

// (4) Only rank 0's clock counts. Real runs pass the same config to every
// rank; here the ranks get different budgets, which is how clocks that
// disagree look to the loop. Rank 0 spent, the others not: every rank stops
// at step 1. The others spent, rank 0 not: every rank runs all 20 steps.
// (A loop that let each rank read its own clock would split the ranks
// across steps and crash or deadlock in the next collective.)
MPI_TEST_CASE(only_rank_0s_clock_counts) {
    Config a = tiny_config("budget_rank0_spent");
    a.train.max_minutes = comm_rank() == 0 ? 1e-9 : 60.0;
    const TrainSummary sa = train_run(a);
    MPI_EXPECT(sa.steps == 1 && sa.stopped_by_time, "rank 0 spent: stopped at step %d (by time: %d), expected 1",
               sa.steps, int(sa.stopped_by_time));
    expect_summaries_agree(sa);

    Config b = tiny_config("budget_others_spent");
    b.train.max_minutes = comm_rank() == 0 ? 60.0 : 1e-9;
    const TrainSummary sb = train_run(b);
    MPI_EXPECT(sb.steps == 20 && !sb.stopped_by_time,
               "others spent: stopped at step %d (by time: %d), expected 20", sb.steps, int(sb.stopped_by_time));
    expect_summaries_agree(sb);
}

MPI_TEST_MAIN()
