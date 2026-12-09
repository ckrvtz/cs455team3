// test_allreduce_bench.cpp: bin/bench_allreduce's library side
// (ROADMAP_MPI.md §7 item 3, M2.4; include/tslm/allreduce_bench.h), as a
// singleton (world 1; the multi-rank form is tests/mpi/test_mpi_allreduce_bench.cpp).
//
//   preset sizes   preset_num_params_padded equals make_param_layout's
//                  num_params_padded and is >= the exact parameter counts of
//                  CLAUDE.md §6 (smoke, small, base, tied)
//   tiny run       fills every field; at world 1 algbw is 0 and the
//                  collective is a no-op, so the buffer check passes
//   bad arguments  n = 0 or reps = 0 abort
//   CSV            header written once, rows appended, a foreign file refused
#include "test.h"
#include "test_util.h"

#include "tslm/allreduce_bench.h"
#include "tslm/config.h"
#include "tslm/layout.h"

#include <cstdio>
#include <string>

using namespace tslm;

TEST(preset_sizes_match_the_layout) {
    struct P {
        const char* name;
        size_t exact;
    };
    const P presets[] = {{"smoke", 0}, {"small", 1709568}, {"base", 5785088}};
    for (const P& p : presets) {
        const std::string path = std::string("configs/") + p.name + ".cfg";
        Config c;
        std::string err;
        ASSERT_TRUE(config_load_file(path, &c, &err));
        const ParamLayout L = make_param_layout(c.model);
        EXPECT_EQ(preset_num_params_padded(path), L.num_params_padded);
        EXPECT_TRUE(L.num_params_padded >= L.num_params);
        if (p.exact) EXPECT_EQ(L.num_params, p.exact);
    }
}

TEST(tiny_run_fills_the_row) {
    test::ensure_comm();
    const AllreduceBenchRow r = run_allreduce_bench("tiny", 1000, 2, 5);
    EXPECT_EQ(r.preset, std::string("tiny"));
    EXPECT_EQ(r.num_params_padded, size_t(1000));
    EXPECT_EQ(r.bytes, size_t(1000) * sizeof(real_t));
    EXPECT_EQ(r.ranks, 1);
    EXPECT_EQ(r.warmup, 2);
    EXPECT_EQ(r.reps, 5);
    EXPECT_TRUE(r.min_ms >= 0 && r.min_ms <= r.median_ms && r.median_ms <= r.max_ms);
    EXPECT_EQ(r.algbw_GBps, 0.0);  // world 1: nothing is sent
}

TEST(bad_arguments_abort) {
    test::ensure_comm();
    std::string out;
    EXPECT_TRUE(test::dies_with_abort([] { run_allreduce_bench("x", 0, 1, 1); }, &out));
    EXPECT_TRUE(out.find("run_allreduce_bench") != std::string::npos);
    EXPECT_TRUE(test::dies_with_abort([] { run_allreduce_bench("x", 10, 1, 0); }, &out));
    EXPECT_TRUE(test::dies_with_abort([] { preset_num_params_padded("configs/no_such_preset.cfg"); }, &out));
}

TEST(csv_header_append_and_refusal) {
    const std::string path = test::tmp_dir() + "/allreduce_bench.csv";
    std::remove(path.c_str());
    AllreduceBenchRow r;
    r.version = "mpi";
    r.preset = "small";
    r.machine_id = "test";
    r.git_hash = "abc";
    r.num_params_padded = 3, r.bytes = 12, r.ranks = 2, r.warmup = 1, r.reps = 2;
    r.median_ms = 1, r.min_ms = 0.5, r.max_ms = 2, r.algbw_GBps = 0.25;
    std::string err;
    ASSERT_TRUE(append_allreduce_bench_row(path, r, &err));
    ASSERT_TRUE(append_allreduce_bench_row(path, r, &err));
    const std::string row = format_allreduce_bench_row(r);
    EXPECT_EQ(row, std::string("mpi,small,3,12,2,1,2,1.0000,0.5000,2.0000,0.250,test,abc"));
    EXPECT_EQ(test::read_file(path), std::string(ALLREDUCE_BENCH_CSV_HEADER) + "\n" + row + "\n" + row + "\n");

    const std::string other = test::tmp_dir() + "/allreduce_other.csv";
    std::FILE* f = std::fopen(other.c_str(), "w");
    ASSERT_TRUE(f != nullptr);
    std::fputs("version,preset\nx,y\n", f);
    std::fclose(f);
    EXPECT_TRUE(!append_allreduce_bench_row(other, r, &err));
    EXPECT_TRUE(err.find("refusing") != std::string::npos);
    EXPECT_EQ(test::read_file(other), std::string("version,preset\nx,y\n"));
}

TEST_MAIN()
