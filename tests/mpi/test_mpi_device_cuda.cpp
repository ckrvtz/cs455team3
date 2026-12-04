// test_mpi_device_cuda.cpp: the CUDA + MPI host staging of device buffers
// (ROADMAP_MPI.md §4.3, §6.2 test_mpi_device, D-M12, M3.1). Built and run by
// `make BACKEND=cuda COMM=mpi test-mpi` only (the _cuda suffix keeps it out of
// CPU builds); np 2 shares one GPU between the two ranks.
//
// Cases, in this order (the first device collective sizes comm's one staging
// buffer, which never grows, so the largest request comes first):
//   model_buffers_are_device_memory_and_round_trip: a smoke-sized model on
//     every rank (num_params_padded reals). params and grads are device
//     pointers (cudaPointerGetAttributes, as in tests/test_comm_device.cpp).
//     Every rank initialises its params from seed + rank; after
//     comm_broadcast(params, 0) every rank holds exactly a seed-initialised
//     model's params (rank 0's), bit for bit. Then grads hold rank-dependent
//     small values whose average is exact; comm_allreduce_avg(grads) gives
//     the hand-computed result on every rank.
//   staged_allreduce_matches_a_host_reduction: inexact rank-dependent values
//     (n = 4099). Every rank rebuilds all ranks' inputs on the host and
//     reduces them itself in rank order, then divides by the world size as
//     comm does. At world 2 the device result must equal it bit for bit
//     (a + b = b + a exactly, so the order MPI uses cannot matter); at larger
//     worlds MPI's summation order is unknown, so the result must be within
//     rel 1e-6 of a double-precision reference instead. All ranks always
//     hold identical bits.
//   smaller_requests_reuse_the_buffer: after the large first request,
//     broadcasts and averages of 1 and 37 reals still work.
// The CHECK on a request larger than the first is the expected-failure
// program tests/mpi/xfail_mpi_staging_cuda.cpp.
#include "mpi_test.h"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "../devbuf.h"
#include "mpi_train_util.h"
#include "tslm/backend.h"
#include "tslm/config.h"
#include "tslm/model.h"
#include "tslm/token_file.h"

using namespace tslm;

MPI_TEST_REQUIRE(comm_size() >= 2);

namespace {

bool is_device_pointer(const void* p) {
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeDevice;
}

double hash52(const void* p, size_t bytes) {
    return static_cast<double>(fnv1a64(FNV1A64_INIT, p, bytes) & ((uint64_t(1) << 52) - 1));
}

bool same_bits_on_every_rank(const std::vector<real_t>& v) {
    const std::vector<double> h = mpitest::gather_world(hash52(v.data(), v.size() * sizeof(real_t)));
    for (double x : h)
        if (x != h[0]) return false;
    return true;
}

Config smoke_config() {
    Config c;
    std::string err;
    CHECK(config_load_file("configs/smoke.cfg", &c, &err), "%s", err.c_str());
    return c;
}

// Inexact rank-dependent input of the second case.
real_t inexact_value(int rank, size_t i) {
    return real_t(0.1) * static_cast<real_t>(rank + 1) +
           real_t(1e-3) * static_cast<real_t>((i * 37) % 101) / static_cast<real_t>(rank + 3);
}

}  // namespace

MPI_TEST_CASE(model_buffers_are_device_memory_and_round_trip) {
    const Config c = smoke_config();
    const int rank = comm_rank(), world = comm_size();
    Model* m = model_create(c.model, 2, c.train.seq_len);
    const size_t np = m->params_layout.num_params_padded;
    MPI_EXPECT(is_device_pointer(m->params), "model params are not device memory");
    MPI_EXPECT(is_device_pointer(m->grads), "model grads are not device memory");

    // Broadcast: every rank ends with rank 0's (seed-initialised) params.
    model_init_weights(m, c.train.seed + static_cast<uint64_t>(rank));
    comm_broadcast(m->params, np, 0);
    const std::vector<real_t> got = test::to_host(m->params, np);
    Model* ref = model_create(c.model, 2, c.train.seq_len);
    model_init_weights(ref, c.train.seed);
    const std::vector<real_t> want = test::to_host(ref->params, np);
    model_free(ref);
    MPI_EXPECT(std::memcmp(got.data(), want.data(), np * sizeof(real_t)) == 0,
               "rank %d's params after the broadcast differ from a seed-initialised model's", rank);
    MPI_EXPECT(same_bits_on_every_rank(got), "ranks disagree on the broadcast params");

    // Allreduce: grads[i] = (i % 61) + rank; average (i % 61) + (world - 1) / 2,
    // exact in float.
    std::vector<real_t> g(np);
    for (size_t i = 0; i < np; ++i) g[i] = static_cast<real_t>(i % 61) + static_cast<real_t>(rank);
    test::upload(m->grads, g);
    comm_allreduce_avg(m->grads, np);
    g = test::to_host(m->grads, np);
    size_t bad = 0, first = np;
    for (size_t i = 0; i < np; ++i)
        if (g[i] != static_cast<real_t>(i % 61) + static_cast<real_t>(world - 1) / real_t(2)) {
            if (bad++ == 0) first = i;
        }
    MPI_EXPECT(bad == 0, "allreduce_avg of %zu device reals: %zu wrong, first at %zu (%.9g)", np, bad, first,
               bad ? double(g[first]) : 0.0);
    model_free(m);
}

MPI_TEST_CASE(staged_allreduce_matches_a_host_reduction) {
    const int rank = comm_rank(), world = comm_size();
    const size_t n = 4099;
    std::vector<real_t> mine(n);
    for (size_t i = 0; i < n; ++i) mine[i] = inexact_value(rank, i);
    test::DevBuf<real_t> d(mine);
    comm_allreduce_avg(d.ptr(), n);
    const std::vector<real_t> got = d.to_host();
    MPI_EXPECT(same_bits_on_every_rank(got), "ranks disagree on the staged average");

    size_t bad = 0, first = n;
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        real_t sum = 0;  // rank order 0..world-1 in real_t, then comm's division
        double dsum = 0;
        for (int r = 0; r < world; ++r) {
            sum += inexact_value(r, i);
            dsum += static_cast<double>(inexact_value(r, i));
        }
        const real_t host = sum / static_cast<real_t>(world);
        if (world == 2 && got[i] != host) {
            if (bad++ == 0) first = i;
        }
        const double ref = dsum / world;
        worst = std::fmax(worst, std::fabs(double(got[i]) - ref) / std::fabs(ref));
    }
    MPI_EXPECT(bad == 0, "world 2: %zu of %zu staged averages differ from the host reduction, first at %zu", bad, n,
               first);
    MPI_EXPECT(worst < 1e-6, "staged average vs double reference: worst rel %.3e", worst);
}

MPI_TEST_CASE(smaller_requests_reuse_the_buffer) {
    const int rank = comm_rank(), world = comm_size();
    for (size_t n : {size_t(1), size_t(37)}) {
        std::vector<real_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<real_t>(10 * rank + static_cast<int>(i));
        test::DevBuf<real_t> d(v);
        comm_broadcast(d.ptr(), n, world - 1);
        std::vector<real_t> b = d.to_host();
        for (size_t i = 0; i < n; ++i)
            MPI_EXPECT(b[i] == static_cast<real_t>(10 * (world - 1) + static_cast<int>(i)), "bcast n=%zu v[%zu]=%g",
                       n, i, double(b[i]));
        d.upload(v);
        comm_allreduce_avg(d.ptr(), n);
        b = d.to_host();
        // mean over r of 10 r + i = 5 (world - 1) + i, exact
        for (size_t i = 0; i < n; ++i)
            MPI_EXPECT(b[i] == static_cast<real_t>(5 * (world - 1) + static_cast<int>(i)), "avg n=%zu v[%zu]=%g", n,
                       i, double(b[i]));
    }
}

MPI_TEST_MAIN()
