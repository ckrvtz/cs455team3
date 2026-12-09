// mpi_test.h: harness for the multi-rank test programs tests/mpi/test_mpi_*.cpp
// (ROADMAP_MPI.md §6.2, D-M15; run by `make COMM=mpi test-mpi` under
// $(MPIRUN) -np N for each N in MPI_TEST_NP).
//
// Usage (one program per tests/mpi/test_mpi_*.cpp):
//   #include "mpi_test.h"
//   MPI_TEST_REQUIRE(tslm::comm_size() >= 2);   // world sizes this program supports
//   MPI_TEST_CASE(rank_in_range) {
//       MPI_EXPECT(tslm::comm_rank() < tslm::comm_size(), "rank %d", tslm::comm_rank());
//   }
//   MPI_TEST_MAIN()
//
// Rules (the reason this is not test.h):
// - Every case runs on every rank, in definition order. A case may call
//   collectives, so it must call the same ones on every rank (CLAUDE.md §4.16).
// - MPI_EXPECT(cond, fmt, ...) is evaluated on each rank; a failure is
//   recorded on that rank and printed to stderr with the rank, file and line.
//   It never returns early or exits (a rank leaving a case early would
//   deadlock the others in their next collective).
// - After each case the per-rank failure counts are combined with one
//   comm_allreduce_sum_double over a world-sized vector, so every rank knows
//   which ranks failed and agrees on pass/fail. Rank 0 prints one line per
//   case ("  [ ok ] name" / "  [FAIL] name (failures on rank r: n, ...)") and
//   the summary "N cases, M failed (world W)". Every rank exits with the same
//   status; a rank other than 0 also prints one line to stderr when the
//   program failed, so each rank's failure is visible in the launcher output.
// - MPI_TEST_REQUIRE(cond) states a world size (or other) precondition; it is
//   checked on every rank before any case, and if it fails anywhere the
//   program reports the unsupported configuration and fails (never passes
//   silently).
// - Only comm.h is used (never <mpi.h>): the harness tests the contract.
// - test.h's run_in_child refuses to fork once comm_size() > 1 (MPI_TEST_MAIN
//   registers comm_size as its hook): no death tests under mpirun.
// A CHECK failure (abort) on any rank ends the whole job through the launcher
// (D-M8); the Makefile's timeout catches a deadlock.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

#include "../test.h"
#include "tslm/comm.h"

namespace tslm {
namespace mpitest {

struct Case {
    const char* name;
    void (*fn)();
};

struct Requirement {
    const char* text;
    bool (*fn)();
};

inline std::vector<Case>& cases() {
    static std::vector<Case> v;
    return v;
}

inline std::vector<Requirement>& requirements() {
    static std::vector<Requirement> v;
    return v;
}

inline int& local_failures() {
    static int n = 0;
    return n;
}

struct CaseRegistrar {
    CaseRegistrar(const char* name, void (*fn)()) { cases().push_back({name, fn}); }
};

struct RequireRegistrar {
    RequireRegistrar(const char* text, bool (*fn)()) { requirements().push_back({text, fn}); }
};

#if defined(__GNUC__)
__attribute__((format(printf, 5, 6)))
#endif
inline void expect(bool ok, const char* cond, const char* file, int line, const char* fmt, ...) {
    if (ok) return;
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "  [rank %d] FAIL %s:%d: %s  (%s)\n", comm_rank(), file, line, cond, msg);
    std::fflush(stderr);
    ++local_failures();
}

// Sums `mine` (this rank's count) into a world-sized vector; every rank gets
// the per-rank counts. One collective, called by every rank.
inline std::vector<double> gather_counts(int mine) {
    std::vector<double> v(static_cast<size_t>(comm_size()), 0.0);
    v[static_cast<size_t>(comm_rank())] = static_cast<double>(mine);
    comm_allreduce_sum_double(v.data(), comm_size());
    return v;
}

inline std::string describe(const std::vector<double>& counts) {
    std::string s;
    for (size_t r = 0; r < counts.size(); ++r) {
        if (counts[r] == 0.0) continue;
        s += (s.empty() ? "" : ", ") + std::to_string(r) + ": " + std::to_string(static_cast<long long>(counts[r]));
    }
    return s;
}

inline int run_all(int argc, char** argv) {
    comm_init(&argc, &argv);
    test::comm_size_hook() = &comm_size;
    const int rank = comm_rank(), world = comm_size();
    int failed = 0;

    // Preconditions first: a configuration the program does not support fails.
    int unmet = 0;
    for (const Requirement& q : requirements())
        if (!q.fn()) {
            ++unmet;
            if (rank == 0) std::printf("  [FAIL] requirement %s does not hold at world %d\n", q.text, world);
        }
    const std::vector<double> unmet_counts = gather_counts(unmet);
    double unmet_total = 0.0;
    for (double c : unmet_counts) unmet_total += c;

    size_t run = 0;
    if (unmet_total != 0.0) {
        if (rank == 0) std::printf("unsupported configuration (world %d): no cases run\n", world);
        failed = 1;
    } else {
        for (const Case& c : cases()) {
            local_failures() = 0;
            c.fn();
            const std::vector<double> counts = gather_counts(local_failures());
            const std::string who = describe(counts);
            ++run;
            if (!who.empty()) ++failed;
            if (rank == 0) {
                if (who.empty())
                    std::printf("  [ ok ] %s\n", c.name);
                else
                    std::printf("  [FAIL] %s (failures on rank %s)\n", c.name, who.c_str());
                std::fflush(stdout);
            }
        }
        if (rank == 0) std::printf("%zu cases, %d failed (world %d)\n", run, failed, world);
    }
    if (failed != 0 && rank != 0)
        std::fprintf(stderr, "  [rank %d] program failed (%d failing case(s) or requirement)\n", rank, failed);
    std::fflush(nullptr);
    test::comm_size_hook() = nullptr;
    comm_finalize();
    return failed == 0 ? 0 : 1;
}

}  // namespace mpitest
}  // namespace tslm

#define MPI_TEST_CASE(name)                                                                       \
    static void tslm_mpi_case_##name();                                                           \
    static const ::tslm::mpitest::CaseRegistrar tslm_mpi_case_reg_##name(#name, tslm_mpi_case_##name); \
    static void tslm_mpi_case_##name()

#define MPI_TEST_REQUIRE_CAT2(a, b) a##b
#define MPI_TEST_REQUIRE_CAT(a, b) MPI_TEST_REQUIRE_CAT2(a, b)
#define MPI_TEST_REQUIRE(cond)                                                                    \
    static bool MPI_TEST_REQUIRE_CAT(tslm_mpi_req_, __LINE__)() { return static_cast<bool>(cond); } \
    static const ::tslm::mpitest::RequireRegistrar MPI_TEST_REQUIRE_CAT(tslm_mpi_req_reg_, __LINE__)( \
        #cond, MPI_TEST_REQUIRE_CAT(tslm_mpi_req_, __LINE__))

// The format string is part of __VA_ARGS__, so MPI_EXPECT(c, "text") is valid
// ISO C++17.
#define MPI_EXPECT(cond, ...) \
    ::tslm::mpitest::expect(static_cast<bool>(cond), #cond, __FILE__, __LINE__, __VA_ARGS__)

#define MPI_TEST_MAIN() \
    int main(int argc, char** argv) { return ::tslm::mpitest::run_all(argc, argv); }
