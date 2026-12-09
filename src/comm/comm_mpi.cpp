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
// division), so a singleton run is bit-identical to the serial build. An
// empty buffer (n == 0, the same on every rank) likewise returns without an
// MPI call.
// MPI counts are int: CHECK(n <= INT_MAX) before any MPI call; chunking is
// not implemented. The datatype follows real_t (MPI_FLOAT / MPI_DOUBLE).
//
// Device buffers (BACKEND=cuda; B7.1, D-M12, ROADMAP_MPI §4.3, M3.1): in a
// CUDA build every real_t pointer given to comm_broadcast and
// comm_allreduce_avg is device memory, staged through ONE host buffer:
//   broadcast:  root copy_d2h(staging <- p); MPI_Bcast(staging);
//               every other rank copy_h2d(p <- staging)
//   allreduce:  copy_d2h(staging <- p); MPI_Allreduce(IN_PLACE, staging,
//               SUM); staging[i] /= size on the host, in index order (the
//               CPU build's division); copy_h2d(p <- staging)
//   - The buffer is a std::vector<real_t> sized by the FIRST device
//     collective with more than one rank and n > 0 (in the apps: the
//     broadcast of num_params_padded params). It is never reallocated and
//     never allocated per step: a later request larger than it is a CHECK
//     failure naming both sizes. comm_finalize frees it.
//   - copy_d2h/copy_h2d are synchronous cudaMemcpy on the default stream,
//     where every kernel runs, so the d2h waits for backward and the clip
//     sees the reduced values; no dev_sync is needed.
//   - Host pointers are not accepted in a CUDA build (the copies would fail
//     with a CUDA error). comm_allreduce_sum_double is always host doubles
//     and never staged.
// The size-1 and n == 0 short-circuits come first, so a singleton CUDA run
// never touches the staging buffer.
//
// Status: init ... finalize M0.3 (across ranks M1.1); sum_double M0.4;
// broadcast and allreduce_avg on host memory M1.2; device staging M3.1.

// Only the C API is used. OpenMPI's deprecated C++ bindings (pulled in by
// <mpi.h> otherwise) do not compile warning-free under -Wextra
// (-Wcast-function-type; docs/DECISIONS.md, M0.1). MPICH honours its own
// macro for the same purpose.
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

#include <climits>
#include <type_traits>
#include <vector>

#include "tslm/backend.h"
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

// MPI datatype of real_t (D-M4). OpenMPI's MPI_FLOAT/MPI_DOUBLE are casts of
// object addresses, not constant expressions, so the choice is made with
// if constexpr inside a function rather than as a constexpr variable.
static_assert(std::is_same<real_t, float>::value || std::is_same<real_t, double>::value,
              "real_t must be float or double for the MPI datatype mapping");
MPI_Datatype mpi_real_t() {
    if constexpr (std::is_same<real_t, double>::value)
        return MPI_DOUBLE;
    else
        return MPI_FLOAT;
}

#if defined(TSLM_BACKEND_CUDA)
// D-M12: the one host staging buffer of the CUDA build (see the header).
std::vector<real_t> g_staging;

// The staging buffer for a request of n > 0 reals; the first request fixes
// its size for the rest of the run.
real_t* staging_for(const char* fn, size_t n) {
    if (g_staging.empty()) g_staging.resize(n);
    CHECK(n <= g_staging.size(),
          "%s: request of %zu reals exceeds the staging buffer of %zu reals, which the first device collective "
          "sized (D-M12: one buffer, never reallocated)",
          fn, n, g_staging.size());
    return g_staging.data();
}
#endif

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
    if (g_size == 1 || n == 0) return;
#if defined(TSLM_BACKEND_CUDA)
    real_t* host = staging_for("comm_broadcast", n);
    if (g_rank == root) copy_d2h(host, data, n * sizeof(real_t));
    MPI_CHECK(MPI_Bcast(host, static_cast<int>(n), mpi_real_t(), root, MPI_COMM_WORLD));
    if (g_rank != root) copy_h2d(data, host, n * sizeof(real_t));
#else
    MPI_CHECK(MPI_Bcast(data, static_cast<int>(n), mpi_real_t(), root, MPI_COMM_WORLD));
#endif
}

void comm_allreduce_avg(real_t* data, size_t n) {
    check_real_args("comm_allreduce_avg", data, n);
    if (g_size == 1 || n == 0) return;
#if defined(TSLM_BACKEND_CUDA)
    real_t* host = staging_for("comm_allreduce_avg", n);
    copy_d2h(host, data, n * sizeof(real_t));
#else
    real_t* host = data;
#endif
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, host, static_cast<int>(n), mpi_real_t(), MPI_SUM, MPI_COMM_WORLD));
    // D-M4: divide on the host, in index order, by the world size (a true
    // division, not a multiplication by 1/size), identically on every rank
    // and in both builds.
    const real_t world = static_cast<real_t>(g_size);
    for (size_t i = 0; i < n; ++i) host[i] = host[i] / world;
#if defined(TSLM_BACKEND_CUDA)
    copy_h2d(data, host, n * sizeof(real_t));
#endif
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
#if defined(TSLM_BACKEND_CUDA)
    std::vector<real_t>().swap(g_staging);  // free the staging buffer (D-M12)
#endif
    MPI_CHECK(MPI_Finalize());
    g_state = State::Finalized;
}

}  // namespace tslm
