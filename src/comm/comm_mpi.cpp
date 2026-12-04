// comm_mpi.cpp: MPI implementation of include/tslm/comm.h (COMM=mpi;
// ROADMAP_MPI.md §4.3, D-M4, D-M5, D-M8). The only file that includes
// <mpi.h> (CLAUDE.md §1.7, §4.4).
//
// State (file-static, cached once in comm_init; no MPI call per query):
//   g_state   uninitialised -> active -> finalized (the same lifecycle
//             CHECKs as comm_serial.cpp)
//   g_rank, g_size              rank and size in MPI_COMM_WORLD
//   g_local_rank, g_local_size  rank and size within this node, from
//             MPI_Comm_split_type(MPI_COMM_TYPE_SHARED); the split
//             communicator is freed at once
//
// Calls:
//   comm_init(&argc, &argv)  MPI_Init; MPI_ERRORS_RETURN on MPI_COMM_WORLD,
//                            so every failure comes back to MPI_CHECK.
//                            Must come before dev_init in every app
//                            (dev_init(comm_local_rank()), CLAUDE.md §4.13).
//   comm_rank/size/local_rank  the cached values.
//   comm_broadcast(p, n, root)       root's p[0..n) to every rank.
//   comm_allreduce_avg(p, n)         p[i] := (sum over ranks) / size: one
//                                    in-place MPI_Allreduce SUM, then the
//                                    division by size on the host, in index
//                                    order (the same in the CPU and CUDA
//                                    builds).
//   comm_allreduce_sum_double(p, n)  in-place MPI_Allreduce SUM of host
//                                    doubles; never staged (B7.1).
//   comm_barrier()                   MPI_Barrier.
//   comm_finalize()                  MPI_Finalize.
// Size-1 short-circuit: with one rank every collective and the barrier
// return after their argument CHECKs without calling MPI (no copy, no
// division), so a singleton run is bit-identical to the serial build.
// MPI counts are int: CHECK(n <= INT_MAX) before any MPI call; chunking is
// not implemented. The datatype follows real_t (MPI_FLOAT / MPI_DOUBLE).
// Device buffers (BACKEND=cuda) are staged through one host buffer of
// num_params_padded reals, allocated on the first device collective and
// never reallocated (B7.1, D-M12).
//
// Status: init, rank, size, local rank, barrier, finalize and the size-1
// short-circuit are real (M0.3; multi-rank tests of local rank and barrier
// in M1.1); comm_allreduce_sum_double is real at any size (M0.4: the
// multi-rank test harness agrees on pass/fail through it).
// comm_broadcast and comm_allreduce_avg with more than one rank abort with
// "not implemented" until M1.2 (host memory) and M3.1 (CUDA staging).

// Only the C API is used. OpenMPI's deprecated C++ bindings (pulled in by
// <mpi.h> otherwise) do not compile warning-free under -Wextra
// (-Wcast-function-type; docs/DECISIONS.md, M0.1). MPICH honours its own
// macro for the same purpose.
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

#include <climits>

#include "tslm/comm.h"

namespace tslm {

namespace {

enum class State { Uninit, Active, Finalized };
State g_state = State::Uninit;
int g_rank = 0;
int g_size = 1;
int g_local_rank = 0;
int g_local_size = 1;

// D-M8: evaluate an MPI call once; on failure abort through check_fail with
// the call text, the MPI error string and this process's world rank (-1
// before MPI_Comm_rank has run).
#define MPI_CHECK(call)                                                                    \
    do {                                                                                   \
        const int tslm_mpi_err_ = (call);                                                  \
        if (tslm_mpi_err_ != MPI_SUCCESS) {                                                \
            char tslm_mpi_msg_[MPI_MAX_ERROR_STRING];                                      \
            int tslm_mpi_len_ = 0;                                                         \
            if (MPI_Error_string(tslm_mpi_err_, tslm_mpi_msg_, &tslm_mpi_len_) != MPI_SUCCESS) \
                tslm_mpi_len_ = 0;                                                         \
            tslm_mpi_msg_[tslm_mpi_len_] = '\0';                                           \
            ::tslm::check_fail(__FILE__, __LINE__, #call, "MPI error %d on rank %d: %s",   \
                               tslm_mpi_err_, g_state == State::Active ? g_rank : -1,      \
                               tslm_mpi_msg_);                                             \
        }                                                                                  \
    } while (0)

void require_active(const char* fn) {
    CHECK(g_state == State::Active, "%s called %s", fn,
          g_state == State::Uninit ? "before comm_init" : "after comm_finalize");
}

// Shared argument CHECKs of the real_t collectives (as in comm_serial.cpp,
// plus the MPI int count limit).
void check_real_args(const char* fn, const real_t* data, size_t n) {
    require_active(fn);
    CHECK(n == 0 || data != nullptr, "%s: null data with n=%zu", fn, n);
    CHECK(n <= size_t(INT_MAX), "%s: n=%zu exceeds INT_MAX (MPI counts are int; chunking is not implemented)",
          fn, n);
}

}  // namespace

void comm_init(int* argc, char*** argv) {
    CHECK(g_state == State::Uninit, "comm_init called twice");
    int already = 0;
    CHECK(MPI_Initialized(&already) == MPI_SUCCESS && !already, "comm_init: MPI is already initialised");
    CHECK(MPI_Init(argc, argv) == MPI_SUCCESS, "comm_init: MPI_Init failed");
    g_state = State::Active;
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &g_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &g_size));
    // Node-local rank (D-M5): ranks that share memory form one communicator;
    // the key g_rank keeps their world order.
    MPI_Comm node = MPI_COMM_NULL;
    MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, g_rank, MPI_INFO_NULL, &node));
    MPI_CHECK(MPI_Comm_rank(node, &g_local_rank));
    MPI_CHECK(MPI_Comm_size(node, &g_local_size));
    MPI_CHECK(MPI_Comm_free(&node));
    CHECK(g_size >= 1 && g_rank >= 0 && g_rank < g_size, "comm_init: rank %d of size %d", g_rank, g_size);
    CHECK(g_local_size >= 1 && g_local_rank >= 0 && g_local_rank < g_local_size,
          "comm_init: local rank %d of local size %d", g_local_rank, g_local_size);
}

int comm_rank() {
    require_active("comm_rank");
    return g_rank;
}

int comm_size() {
    require_active("comm_size");
    return g_size;
}

int comm_local_rank() {
    require_active("comm_local_rank");
    return g_local_rank;
}

void comm_broadcast(real_t* data, size_t n, int root) {
    check_real_args("comm_broadcast", data, n);
    CHECK(root >= 0 && root < g_size, "comm_broadcast: root %d out of range for size %d", root, g_size);
    if (g_size == 1) return;
    CHECK(false, "not implemented: comm_broadcast with %d ranks (M1.2)", g_size);
}

void comm_allreduce_avg(real_t* data, size_t n) {
    check_real_args("comm_allreduce_avg", data, n);
    if (g_size == 1) return;
    CHECK(false, "not implemented: comm_allreduce_avg with %d ranks (M1.2)", g_size);
}

void comm_allreduce_sum_double(double* data, int n) {
    require_active("comm_allreduce_sum_double");
    CHECK(n >= 0, "comm_allreduce_sum_double: negative n=%d", n);
    CHECK(n == 0 || data != nullptr, "comm_allreduce_sum_double: null data with n=%d", n);
    if (g_size == 1 || n == 0) return;
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, data, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
}

void comm_barrier() {
    require_active("comm_barrier");
    if (g_size == 1) return;
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

void comm_finalize() {
    require_active("comm_finalize");
    MPI_CHECK(MPI_Finalize());
    g_state = State::Finalized;
}

}  // namespace tslm
