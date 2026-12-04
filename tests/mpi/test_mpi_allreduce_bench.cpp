// test_mpi_allreduce_bench.cpp: bin/bench_allreduce's library side at
// world > 1 (ROADMAP_MPI.md §7 item 3, M2.4), run by `make COMM=mpi
// test-mpi` at np 2 and 4.
//
//   the row: ranks = world, n and bytes as asked, 0 < min <= median <= max,
//            algbw = bytes / median > 0; run_allreduce_bench itself CHECKs
//            that the buffer is unchanged on every rank (an allreduce that
//            summed without dividing, or dropped a rank, would fail it)
//   agreement: every rank returns the same median, min and max (the times
//            are gathered, so rank 0's table speaks for all)
// No timing is asserted beyond positivity; container times are never
// results (CLAUDE.md §2). The small-preset case runs first: in the CUDA +
// MPI build the first device collective sizes comm's staging buffer (D-M12).
#include "mpi_test.h"

#include <string>
#include <vector>

#include "mpi_train_util.h"
#include "tslm/allreduce_bench.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

MPI_TEST_CASE(every_rank_reports_the_same_times) {
    const AllreduceBenchRow r = run_allreduce_bench("small", preset_num_params_padded("configs/small.cfg"), 1, 5);
    const double v[3] = {r.median_ms, r.min_ms, r.max_ms};
    for (int k = 0; k < 3; ++k) {
        const std::vector<double> all = mpitest::gather_world(v[k]);
        for (int q = 1; q < comm_size(); ++q)
            MPI_EXPECT(all[size_t(q)] == all[0], "time %d: rank %d has %.6f ms, rank 0 %.6f ms", k, q,
                       all[size_t(q)], all[0]);
    }
}

MPI_TEST_CASE(row_is_filled_and_consistent) {
    const size_t n = 4099;  // odd size: no reliance on a multiple of anything
    const AllreduceBenchRow r = run_allreduce_bench("tiny", n, 2, 7);
    MPI_EXPECT(r.ranks == comm_size(), "ranks %d, world %d", r.ranks, comm_size());
    MPI_EXPECT(r.num_params_padded == n && r.bytes == n * sizeof(real_t) && r.warmup == 2 && r.reps == 7,
               "n %zu bytes %zu warmup %d reps %d", r.num_params_padded, r.bytes, r.warmup, r.reps);
    MPI_EXPECT(r.min_ms > 0 && r.min_ms <= r.median_ms && r.median_ms <= r.max_ms, "min %g median %g max %g",
               r.min_ms, r.median_ms, r.max_ms);
    MPI_EXPECT(r.algbw_GBps > 0, "algbw %g", r.algbw_GBps);
}

MPI_TEST_MAIN()
