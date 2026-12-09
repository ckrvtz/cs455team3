// xfail_mpi_abort.cpp: the §6.2 abort test (ROADMAP_MPI.md M2.2, D-M8), an
// EXPECTED-FAILURE program: `make COMM=mpi test-mpi` passes it only if the
// launch exits non-zero before MPI_TEST_TIMEOUT (a timeout fails it) with the
// text on the "expect-failure:" line in the output.
//
// expect-failure: planted CHECK failure on rank 1 after comm_init
//
// Rank 1 CHECK-fails (abort) right after comm_init while every other rank
// waits in comm_barrier, which can never complete. The job ends only if the
// launcher kills the waiting ranks when one rank dies abnormally (OpenMPI's
// mpirun, Slurm's srun): a hang becomes a TIMEOUT and fails the target. If
// rank 1 did not abort, the barrier would complete and the program would
// report that and exit 1 without the expected text, which also fails.
#include "mpi_test.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

MPI_TEST_CASE(rank_1_aborts_and_the_job_ends) {
    if (comm_rank() == 1) CHECK(false, "planted CHECK failure on rank 1 after comm_init (D-M8)");
    comm_barrier();  // the other ranks wait here for rank 1, which never comes
    MPI_EXPECT(false, "every rank passed the barrier: rank 1 did not abort");
}

MPI_TEST_MAIN()
