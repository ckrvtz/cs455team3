// test_matmul_bench.cpp: bin/bench_matmul's library side (ROADMAP_CUDA.md
// B2.2; include/tslm/matmul_bench.h): a tiny timed run fills every field, and
// the CSV is created with its header, appended to, and never appended to
// when its first line is some other header; --impl tiled runs in the CUDA
// build and is refused elsewhere (B2.3). Runs in every build.
#include "test.h"
#include "test_util.h"

#include "tslm/matmul_bench.h"

#include <cmath>
#include <cstdio>
#include <string>

using namespace tslm;

TEST(tiny_run_fills_the_row) {
    const MatmulBenchRow r = run_matmul_bench(7, 16, 10, true, 1, 3, 5);
    EXPECT_EQ(r.N, 7);
    EXPECT_EQ(r.C, 16);
    EXPECT_EQ(r.OC, 10);
    EXPECT_EQ(r.bias, 1);
    EXPECT_EQ(r.reps, 3);
    EXPECT_TRUE(r.fwd_median_ms > 0 && std::isfinite(r.fwd_gflops) && r.fwd_gflops > 0);
    EXPECT_TRUE(r.bwd_median_ms > 0 && std::isfinite(r.bwd_gflops) && r.bwd_gflops > 0);
    // GFLOP/s = 2 N C OC / t (forward), twice that for backward.
    EXPECT_NEAR(r.fwd_gflops, 2.0 * 7 * 16 * 10 / (r.fwd_median_ms * 1e-3) / 1e9, 1e-9 * r.fwd_gflops);
    EXPECT_NEAR(r.bwd_gflops, 4.0 * 7 * 16 * 10 / (r.bwd_median_ms * 1e-3) / 1e9, 1e-9 * r.bwd_gflops);
}

// use_tiled (bench_matmul --impl tiled, B2.3): timed in the CUDA build, refused
// in every other build.
TEST(tiled_impl) {
#if defined(TSLM_BACKEND_CUDA)
    const MatmulBenchRow r = run_matmul_bench(7, 16, 10, true, 1, 3, 5, true);
    EXPECT_EQ(r.N, 7);
    EXPECT_TRUE(r.fwd_median_ms > 0 && r.fwd_gflops > 0 && r.bwd_median_ms > 0 && r.bwd_gflops > 0);
#else
    std::string out;
    EXPECT_TRUE(test::dies_with_abort([] { run_matmul_bench(7, 16, 10, true, 1, 3, 5, true); }, &out));
    EXPECT_TRUE(out.find("only in the CUDA build") != std::string::npos);
#endif
}

TEST(csv_header_append_and_refusal) {
    const std::string path = test::tmp_dir() + "/matmul_bench.csv";
    std::remove(path.c_str());
    MatmulBenchRow r;
    r.version = "serial";
    r.device = "cpu";
    r.machine_id = "test";
    r.git_hash = "abc";
    r.N = 1, r.C = 2, r.OC = 3, r.reps = 1, r.fwd_median_ms = 1, r.fwd_gflops = 2, r.bwd_median_ms = 3,
    r.bwd_gflops = 4;
    std::string err;
    ASSERT_TRUE(append_matmul_bench_row(path, r, &err));
    ASSERT_TRUE(append_matmul_bench_row(path, r, &err));
    const std::string row = format_matmul_bench_row(r);
    EXPECT_EQ(test::read_file(path), std::string(MATMUL_BENCH_CSV_HEADER) + "\n" + row + "\n" + row + "\n");

    const std::string other = test::tmp_dir() + "/other.csv";
    std::FILE* f = std::fopen(other.c_str(), "w");
    ASSERT_TRUE(f != nullptr);
    std::fputs("version,preset\nx,y\n", f);
    std::fclose(f);
    EXPECT_TRUE(!append_matmul_bench_row(other, r, &err));
    EXPECT_TRUE(err.find("refusing") != std::string::npos);
    EXPECT_EQ(test::read_file(other), std::string("version,preset\nx,y\n"));
}

TEST_MAIN()
