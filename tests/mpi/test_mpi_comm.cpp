// test_mpi_comm.cpp: comm.h across ranks (ROADMAP_MPI.md §6.2), run by
// `make COMM=mpi test-mpi` at np 2 and 4.
//
// M0.4: rank/size sanity, and comm_allreduce_sum_double (implemented in M0.4
// because the harness agrees on pass/fail through it). Later tasks add
// local_rank (M1.1), broadcast and allreduce_avg (M1.2).
//
// Every expectation below is exact: the summed values are small integers and
// halves, so double sums are exact in any order and every rank must hold the
// same bits.
#include "mpi_test.h"

#include <cstring>
#include <vector>

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

// ---- rank / size ----------------------------------------------------------

MPI_TEST_CASE(rank_in_range) {
    MPI_EXPECT(comm_size() >= 2, "size %d", comm_size());
    MPI_EXPECT(comm_rank() >= 0 && comm_rank() < comm_size(), "rank %d of %d", comm_rank(), comm_size());
}

MPI_TEST_CASE(size_agrees_on_every_rank) {
    // Each rank contributes its own view of the size at its own slot.
    const int world = comm_size();
    std::vector<double> sizes(static_cast<size_t>(world), 0.0);
    sizes[static_cast<size_t>(comm_rank())] = static_cast<double>(world);
    comm_allreduce_sum_double(sizes.data(), world);
    for (int r = 0; r < world; ++r)
        MPI_EXPECT(sizes[static_cast<size_t>(r)] == world, "rank %d sees size %g, this rank %d", r,
                   sizes[static_cast<size_t>(r)], world);
}

MPI_TEST_CASE(ranks_are_distinct_and_cover_the_world) {
    // Count how many ranks claim each id: exactly one each.
    const int world = comm_size();
    std::vector<double> claims(static_cast<size_t>(world), 0.0);
    claims[static_cast<size_t>(comm_rank())] = 1.0;
    comm_allreduce_sum_double(claims.data(), world);
    for (int r = 0; r < world; ++r)
        MPI_EXPECT(claims[static_cast<size_t>(r)] == 1.0, "rank id %d claimed %g times", r,
                   claims[static_cast<size_t>(r)]);
}

// ---- comm_allreduce_sum_double ---------------------------------------------

MPI_TEST_CASE(sum_double_n1) {
    const int world = comm_size();
    double x = comm_rank() + 1.0;  // sum over ranks: world (world + 1) / 2
    comm_allreduce_sum_double(&x, 1);
    MPI_EXPECT(x == world * (world + 1) / 2.0, "sum %.17g, expected %.17g", x, world * (world + 1) / 2.0);
}

MPI_TEST_CASE(sum_double_n3_rank_dependent) {
    const int world = comm_size();
    const double r = comm_rank();
    double v[3] = {r, -0.5 * r, (r == 0 ? 1000.0 : 0.25)};
    comm_allreduce_sum_double(v, 3);
    const double s = world * (world - 1) / 2.0;  // sum of ranks
    const double want[3] = {s, -0.5 * s, 1000.0 + 0.25 * (world - 1)};
    for (int i = 0; i < 3; ++i) MPI_EXPECT(v[i] == want[i], "v[%d] = %.17g, expected %.17g", i, v[i], want[i]);
    // Every rank holds the same bits: compare against rank-0's bits summed in.
    std::vector<double> bits(3 * static_cast<size_t>(world), 0.0);
    for (int i = 0; i < 3; ++i) bits[3 * static_cast<size_t>(comm_rank()) + i] = v[i];
    comm_allreduce_sum_double(bits.data(), 3 * world);
    for (int q = 1; q < world; ++q)
        MPI_EXPECT(std::memcmp(&bits[3 * static_cast<size_t>(q)], &bits[0], 3 * sizeof(double)) == 0,
                   "rank %d's result differs from rank 0's", q);
}

MPI_TEST_CASE(sum_double_n0_is_a_noop) {
    double sentinel = 42.0 + comm_rank();
    comm_allreduce_sum_double(&sentinel, 0);
    MPI_EXPECT(sentinel == 42.0 + comm_rank(), "n=0 changed the buffer to %.17g", sentinel);
    comm_allreduce_sum_double(nullptr, 0);  // allowed: nothing to read or write
}

MPI_TEST_MAIN()
