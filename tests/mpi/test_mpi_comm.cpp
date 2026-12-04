// test_mpi_comm.cpp: comm.h across ranks (ROADMAP_MPI.md §6.2), run by
// `make COMM=mpi test-mpi` at np 2 and 4.
//
// M0.4: rank/size sanity, and comm_allreduce_sum_double (implemented in M0.4
// because the harness agrees on pass/fail through it).
// M1.1: comm_local_rank (§4.4: within [0, ranks on the node), distinct per
// node, ordered by world rank, equal to the world rank when every rank is on
// one node) and comm_barrier (no rank leaves before every rank has entered).
// Later tasks add broadcast and allreduce_avg (M1.2).
//
// Nodes are told apart by gethostname() (POSIX, not MPI), hashed to a
// 52-bit integer so it travels exactly in a double. No host name is printed.
//
// Every expectation below is exact: the summed values are small integers and
// halves, so double sums are exact in any order and every rank must hold the
// same bits.
#include "mpi_test.h"

#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "../test_util.h"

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

// ---- comm_local_rank (M1.1, §4.4) ------------------------------------------

namespace {

// Every rank's value at its own slot, summed: each rank gets all values.
std::vector<double> gather_world(double mine) {
    std::vector<double> v(static_cast<size_t>(comm_size()), 0.0);
    v[static_cast<size_t>(comm_rank())] = mine;
    comm_allreduce_sum_double(v.data(), comm_size());
    return v;
}

// FNV-1a of this node's host name, masked to 52 bits (exact in a double).
double host_id() {
    char name[256] = {0};
    CHECK(gethostname(name, sizeof(name) - 1) == 0, "gethostname failed: %s", std::strerror(errno));
    uint64_t h = 1469598103934665603ull;
    for (const char* c = name; *c; ++c) {
        h ^= static_cast<unsigned char>(*c);
        h *= 1099511628211ull;
    }
    return static_cast<double>(h & ((uint64_t(1) << 52) - 1));
}

}  // namespace

MPI_TEST_CASE(local_rank_in_range) {
    const int lr = comm_local_rank();
    MPI_EXPECT(lr >= 0 && lr < comm_size(), "local rank %d, world %d", lr, comm_size());
    MPI_EXPECT(comm_local_rank() == lr, "local rank changed between calls: %d then %d", lr, comm_local_rank());
}

MPI_TEST_CASE(local_ranks_number_each_node_in_world_order) {
    // comm_init splits with key = world rank, so on each node the local ranks
    // are 0, 1, 2, ... in world-rank order: distinct, covering [0, ranks on
    // the node), with no gap.
    const std::vector<double> hosts = gather_world(host_id());
    const std::vector<double> local = gather_world(static_cast<double>(comm_local_rank()));
    const int world = comm_size();
    for (int q = 0; q < world; ++q) {
        int before = 0;  // ranks on q's node with a lower world rank
        for (int p = 0; p < q; ++p)
            if (hosts[static_cast<size_t>(p)] == hosts[static_cast<size_t>(q)]) ++before;
        MPI_EXPECT(local[static_cast<size_t>(q)] == before, "rank %d has local rank %g, expected %d", q,
                   local[static_cast<size_t>(q)], before);
    }
}

MPI_TEST_CASE(single_node_local_rank_equals_rank) {
    // §4.4: in a single-node run (the container, or one cluster node) the
    // local rank is the world rank. Multi-node runs check the case above only.
    const std::vector<double> hosts = gather_world(host_id());
    bool one_node = true;
    for (double h : hosts) one_node = one_node && h == hosts[0];
    if (one_node)
        MPI_EXPECT(comm_local_rank() == comm_rank(), "single node: local rank %d, rank %d", comm_local_rank(),
                   comm_rank());
}

// ---- comm_barrier (M1.1) ---------------------------------------------------

namespace {

void sleep_ms(long ms) {
    timespec t{ms / 1000, (ms % 1000) * 1000000L};
    while (nanosleep(&t, &t) != 0 && errno == EINTR) {
    }
}

bool file_exists(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

}  // namespace

MPI_TEST_CASE(barrier_waits_for_the_last_rank) {
    // Each rank creates a marker file, the last rank only after a delay; after
    // comm_barrier every rank must see every marker. Without a barrier the
    // other ranks look before the last rank has written its file. The file
    // names carry rank 0's pid (shared through the sum) so concurrent runs do
    // not collide; TSLM_TEST_TMPDIR must be on a filesystem every rank sees.
    const int world = comm_size(), rank = comm_rank();
    const std::vector<double> pid = gather_world(rank == 0 ? static_cast<double>(getpid()) : 0.0);
    const std::string base = test::tmp_dir() + "/mpi_barrier_" + std::to_string(static_cast<long long>(pid[0])) + "_r";
    const std::string mine = base + std::to_string(rank);
    if (rank == world - 1) sleep_ms(500);
    std::FILE* f = std::fopen(mine.c_str(), "wb");
    MPI_EXPECT(f != nullptr, "cannot create %s", mine.c_str());
    if (f) std::fclose(f);
    comm_barrier();
    for (int r = 0; r < world; ++r)
        MPI_EXPECT(file_exists(base + std::to_string(r)), "after the barrier, rank %d's marker is missing", r);
    comm_barrier();  // nobody removes its marker before every rank has looked
    std::remove(mine.c_str());
}

MPI_TEST_CASE(barrier_repeated) {
    // Many barriers in a row neither hang nor fall out of step with the
    // collective that follows.
    for (int i = 0; i < 200; ++i) comm_barrier();
    double one = 1.0;
    comm_allreduce_sum_double(&one, 1);
    MPI_EXPECT(one == comm_size(), "sum after 200 barriers %g, world %d", one, comm_size());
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
