// xfail_mpi_staging_cuda.cpp: an EXPECTED-FAILURE program for the CUDA + MPI
// staging buffer (ROADMAP_MPI.md §4.3, §6.2 test_mpi_device, D-M12, M3.1).
// `make BACKEND=cuda COMM=mpi test-mpi` passes it only if the launch exits
// non-zero before MPI_TEST_TIMEOUT with the text on the "expect-failure:"
// line in the output. CUDA builds only (the _cuda suffix).
//
// expect-failure: request of 17 reals exceeds the staging buffer of 16 reals
//
// The first device collective (16 reals) sizes comm's one host staging
// buffer; a later, larger request (17 reals) must CHECK-fail on every rank
// rather than reallocate. If it did not, the second allreduce would succeed
// and the program would report that and exit 1 without the expected text.
#include "mpi_test.h"

#include <vector>

#include "../devbuf.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

MPI_TEST_CASE(a_larger_second_request_aborts) {
    test::DevBuf<real_t> small(std::vector<real_t>(16, real_t(1)));
    comm_allreduce_avg(small.ptr(), 16);  // sizes the staging buffer: 16 reals
    test::DevBuf<real_t> large(std::vector<real_t>(17, real_t(1)));
    comm_allreduce_avg(large.ptr(), 17);  // must CHECK-fail (D-M12)
    MPI_EXPECT(false, "a request of 17 reals after one of 16 did not abort");
}

MPI_TEST_MAIN()
