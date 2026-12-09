// test_attention_bench.cpp: bin/bench_attention's library side (ROADMAP_CUDA.md
// B6.3; include/tslm/attention_bench.h): a tiny timed run fills every field,
// and the CSV is created with its header, appended to, and never appended to
// when its first line is some other header; --impl causal runs in the CUDA
// build and is refused elsewhere. Runs in every build.
#include "test.h"
#include "test_util.h"

#include "tslm/attention_bench.h"

#include <cstdio>
#include <string>

using namespace tslm;

TEST(tiny_run_fills_the_row) {
    const AttentionBenchRow r = run_attention_bench(2, 9, 16, 2, 1, 3, 5);
    EXPECT_EQ(r.B, 2);
    EXPECT_EQ(r.T, 9);
    EXPECT_EQ(r.C, 16);
    EXPECT_EQ(r.NH, 2);
    EXPECT_EQ(r.warmup, 1);
    EXPECT_EQ(r.reps, 3);
    EXPECT_TRUE(r.fwd_median_ms > 0 && r.bwd_median_ms > 0);
}

// use_causal (bench_attention --impl causal, B6.3): timed in the CUDA build,
// refused in every other build.
TEST(causal_impl) {
#if defined(TSLM_BACKEND_CUDA)
    const AttentionBenchRow r = run_attention_bench(2, 9, 16, 2, 1, 3, 5, true);
    EXPECT_EQ(r.T, 9);
    EXPECT_TRUE(r.fwd_median_ms > 0 && r.bwd_median_ms > 0);
#else
    std::string out;
    EXPECT_TRUE(test::dies_with_abort([] { run_attention_bench(2, 9, 16, 2, 1, 3, 5, true); }, &out));
    EXPECT_TRUE(out.find("only in the CUDA build") != std::string::npos);
#endif
}

TEST(bad_shape_aborts) {
    std::string out;
    EXPECT_TRUE(test::dies_with_abort([] { run_attention_bench(2, 9, 16, 3, 1, 3, 5); }, &out));
    EXPECT_TRUE(out.find("C % NH == 0") != std::string::npos);
}

TEST(csv_header_append_and_refusal) {
    const std::string path = test::tmp_dir() + "/attention_bench.csv";
    std::remove(path.c_str());
    AttentionBenchRow r;
    r.version = "serial";
    r.device = "cpu";
    r.machine_id = "test";
    r.git_hash = "abc";
    r.B = 1, r.T = 2, r.C = 4, r.NH = 2, r.reps = 1, r.fwd_median_ms = 1.5, r.bwd_median_ms = 3;
    std::string err;
    ASSERT_TRUE(append_attention_bench_row(path, r, &err));
    ASSERT_TRUE(append_attention_bench_row(path, r, &err));
    const std::string row = format_attention_bench_row(r);
    EXPECT_EQ(row, std::string("serial,cpu,test,abc,1,2,4,2,0,1,1.5000,3.0000"));
    EXPECT_EQ(test::read_file(path), std::string(ATTENTION_BENCH_CSV_HEADER) + "\n" + row + "\n" + row + "\n");

    const std::string other = test::tmp_dir() + "/other_attention.csv";
    std::FILE* f = std::fopen(other.c_str(), "w");
    ASSERT_TRUE(f != nullptr);
    std::fputs("version,preset\nx,y\n", f);
    std::fclose(f);
    EXPECT_TRUE(!append_attention_bench_row(other, r, &err));
    EXPECT_TRUE(err.find("refusing") != std::string::npos);
    EXPECT_EQ(test::read_file(other), std::string("version,preset\nx,y\n"));
    std::remove(path.c_str());
    std::remove(other.c_str());
}

TEST_MAIN()
