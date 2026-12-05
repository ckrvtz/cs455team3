// test_mpi_train.cpp: train_run across ranks (ROADMAP_MPI.md §6.2), run by
// `make COMM=mpi test-mpi` (np 2 and 4 by default; the cluster also runs np 8).
//
// The §6.2 cases, on the mpi_train_util.h fixture (tiny model, periodic
// stream of 241 tokens up to world 7 and more from world 8, batch_size 2 per
// rank, 20 steps):
//   (1) determinism (D-M10, M2.2): two identical runs give identical log.csv
//       values (timing columns excluded) and identical final checkpoints.
//   (2) rank agreement (D-M11, M1.4): with sync_check_every = 1 params agree
//       after every step (a mismatch aborts; the planted perturbation is
//       xfail_mpi_sync_check.cpp); manifest.txt records world_size.
//   (3) output discipline (D-M9, M2.2): only rank 0 creates log.csv,
//       manifest.txt and checkpoints. Each rank gets its own out_dir, so a
//       file written by any other rank shows up in that rank's directory;
//       the directories are removed at the end.
//   (4) the wall-clock budget (D-M7, M1.3): rank 0's clock decides and every
//       rank stops at the same step with stopped_by_time.
//   (5) validation (M2.2): with validations at steps 5, 10, 15, 20 every
//       rank's validation loss is bit-identical, and rank 0's log rows hold
//       them.
//   (6) single-process equivalence (ROADMAP §10, M2.2): the same run computed
//       by one process at the same global batch (mpi_train_util.h RefRun):
//       step-1 loss rel < 1e-4 and the final validation loss within 1%.
#include "mpi_test.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "mpi_train_util.h"
#include "tslm/train.h"

using namespace tslm;
using mpitest::gather_world;

MPI_TEST_REQUIRE(comm_size() >= 2);

namespace {

Config tiny_config(const std::string& run_name) { return mpitest::tiny_config("mpi_train", run_name); }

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

// (3) Only rank 0 writes run files. It runs first, so that a second
// writer is reported here before it can collide with rank 0 on the shared
// run directory of a later case. Rank r trains with out_dir
// <tmp>/mpi_train_files_np<world>/rank<r>: rank 0's directory must hold
// log.csv, manifest.txt and the checkpoints, and no other rank's directory
// may exist. Each rank then removes its own directory, rank 0 the parent.
MPI_TEST_CASE(only_rank_0_writes_run_files) {
    Config c = tiny_config("files");
    const std::string parent = test::tmp_dir() + "/mpi_train_files_" + mpitest::world_tag();
    c.train.out_dir = parent + "/rank" + std::to_string(comm_rank());
    c.train.ckpt_every = 10;
    mpitest::remove_run_dir(run_dir(c));  // leftovers of an earlier run
    comm_barrier();
    train_run(c);
    const std::string dir = run_dir(c);
    if (comm_rank() == 0) {
        for (const char* f : {"/log.csv", "/manifest.txt", "/ckpt_10.bin", "/ckpt_20.bin", "/ckpt_latest.bin"})
            MPI_EXPECT(mpitest::file_exists(dir + f), "rank 0 did not write %s%s", dir.c_str(), f);
    } else {
        MPI_EXPECT(!mpitest::file_exists(c.train.out_dir), "rank %d created %s", comm_rank(),
                   c.train.out_dir.c_str());
    }
    comm_barrier();  // every rank has looked before anything is removed
    mpitest::remove_run_dir(dir);
    ::rmdir(c.train.out_dir.c_str());
    comm_barrier();
    if (comm_rank() == 0) ::rmdir(parent.c_str());
}

// (1) Two runs with the same seed, build and world size are bit-identical.
MPI_TEST_CASE(two_runs_are_bit_identical) {
    const Config a = tiny_config("det_a");
    const Config b = tiny_config("det_b");
    const TrainSummary sa = train_run(a);
    const TrainSummary sb = train_run(b);
    MPI_EXPECT(sa.final_loss == sb.final_loss && sa.final_val_loss == sb.final_val_loss,
               "final losses differ: %.17g / %.17g vs %.17g / %.17g", sa.final_loss, sa.final_val_loss,
               sb.final_loss, sb.final_val_loss);
    if (comm_rank() == 0) {
        const std::string la = mpitest::det_columns(test::read_file(run_dir(a) + "/log.csv"));
        const std::string lb = mpitest::det_columns(test::read_file(run_dir(b) + "/log.csv"));
        MPI_EXPECT(la == lb, "log.csv values differ between two identical runs");
        MPI_EXPECT(test::read_file(run_dir(a) + "/ckpt_20.bin") == test::read_file(run_dir(b) + "/ckpt_20.bin"),
                   "final checkpoints differ between two identical runs");
    }
}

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

// (5) Validation every 5 steps: the final validation loss is bit-identical on
// every rank, and rank 0's log.csv has a validation value at steps 5, 10, 15
// and 20 whose last one is that loss.
MPI_TEST_CASE(validation_is_identical_on_every_rank) {
    Config c = tiny_config("val");
    c.train.eval_every = 5;
    const TrainSummary s = train_run(c);
    MPI_EXPECT(std::isfinite(s.final_val_loss), "final val loss %g", s.final_val_loss);
    expect_summaries_agree(s);
    if (comm_rank() == 0) {
        const std::string log = test::read_file(run_dir(c) + "/log.csv");
        int with_val = 0;
        std::string last_val;
        std::istringstream in(log);
        std::string line;
        std::getline(in, line);  // header
        while (std::getline(in, line)) {
            std::vector<std::string> cols;
            std::stringstream ls(line);
            for (std::string f; std::getline(ls, f, ',');) cols.push_back(f);
            if (cols.size() > 3 && !cols[3].empty()) {
                ++with_val;
                last_val = cols[3];
            }
        }
        MPI_EXPECT(with_val == 4, "log.csv has %d rows with a validation loss, expected 4", with_val);
        char want[64];
        std::snprintf(want, sizeof(want), "%.9g", s.final_val_loss);
        MPI_EXPECT(last_val == want, "log.csv's last val_loss %s, summary %s", last_val.c_str(), want);
    }
}

// (6) The run matches one process at the same global batch (ROADMAP §10):
// step-1 loss rel < 1e-4, final validation loss within 1%.
MPI_TEST_CASE(matches_a_single_process_run_at_the_same_global_batch) {
    const Config c = tiny_config("vs_single");
    const TrainSummary s = train_run(c);
    mpitest::RefRun ref(c);
    const std::vector<double> losses = ref.train_to(c.train.max_steps);
    const double ref_val = ref.val_loss();
    const double loss_rel = std::fabs(s.first_loss - losses[0]) / std::fabs(losses[0]);
    const double val_rel = std::fabs(s.final_val_loss - ref_val) / std::fabs(ref_val);
    MPI_EXPECT(loss_rel < 1e-4, "step-1 loss %.9g vs single-process %.9g: rel %.3e", s.first_loss, losses[0],
               loss_rel);
    MPI_EXPECT(val_rel < 1e-2, "val after 20 steps %.9g vs single-process %.9g: rel %.3e", s.final_val_loss, ref_val,
               val_rel);
    if (comm_rank() == 0) {
        std::printf("    gB %d = %d ranks x B %d: step-1 loss rel %.3e (tol 1e-4); val after 20 steps %.6f vs "
                    "%.6f, rel %.3e (tol 1e-2); final train loss %.6f vs %.6f\n",
                    ref.global_batch(), comm_size(), c.train.batch_size, loss_rel, s.final_val_loss, ref_val,
                    val_rel, s.final_loss, losses.back());
        std::fflush(stdout);
    }
}

MPI_TEST_MAIN()
