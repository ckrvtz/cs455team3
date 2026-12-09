// test.h: minimal bespoke unit-test harness (ROADMAP P0.3).
//
// Usage (one test executable per tests/test_*.cpp):
//   #include "test.h"
//   TEST(adds) { ASSERT_EQ(1 + 1, 2); EXPECT_NEAR(0.1 + 0.2, 0.3, 1e-12); }
//   TEST_MAIN()
//
// EXPECT_* records a failure and continues; ASSERT_* records a failure and
// returns from the current TEST body. Each failure prints file:line, the
// expression, and both values. TEST_MAIN runs every test in definition
// order, prints one line per test plus a summary, and exits nonzero if any
// test failed. `make test` relies on that exit code.
//
// Comparisons: *_EQ uses ==. *_NEAR passes iff |a - b| <= tol, so NaN always
// fails. *_TRUE takes a condition.
//
// dies_with_abort(fn, &stderr_text) runs fn in a child process and reports
// whether it ended with SIGABRT (i.e. a CHECK fired), capturing its stderr.
// run_in_child(fn, &stderr_text) runs fn in a child process and returns its
// wait status. Children are fork + exec of this binary (see "child processes").
// POSIX-only, as are all target platforms (Linux workstations and cluster).
//
// MPI (ROADMAP_MPI.md §2.2 item 4, M0.4): a child is always a singleton. Its
// environment is scrubbed of the launcher's variables (OMPI_*, PMIX_*, PMI_*,
// SLURM_STEP_*), so an exec'd child never tries to join the parent's MPI job,
// and run_in_child refuses (CHECK) to start one at all when the process is
// one rank of a multi-rank job: a program that has called comm_init registers
// comm_size through comm_size_hook() (tests/mpi/mpi_test.h does), and
// run_in_child aborts if it reports more than one rank. Death tests therefore
// never run under mpirun (CLAUDE.md §10).
#pragma once

#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tslm/check.h"

namespace tslm {
namespace test {

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

inline int& current_failures() {
    static int n = 0;
    return n;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

// Value formatting for failure messages.
template <typename T>
std::string show(const T& v) {
    char buf[64];
    if constexpr (std::is_same_v<T, bool>) {
        return v ? "true" : "false";
    } else if constexpr (std::is_enum_v<T>) {
        return show(static_cast<std::underlying_type_t<T>>(v));
    } else if constexpr (std::is_floating_point_v<T>) {
        std::snprintf(buf, sizeof(buf), "%.17g", static_cast<double>(v));
        return buf;
    } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
        return buf;
    } else if constexpr (std::is_integral_v<T>) {
        std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
        return buf;
    } else if constexpr (std::is_convertible_v<T, std::string>) {
        return "\"" + std::string(v) + "\"";
    } else if constexpr (std::is_pointer_v<T>) {
        std::snprintf(buf, sizeof(buf), "%p", static_cast<const void*>(v));
        return buf;
    } else {
        return "<unprintable>";
    }
}

inline void report(const char* file, int line, const std::string& msg) {
    std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, msg.c_str());
    ++current_failures();
}

template <typename A, typename B>
bool check_eq(const A& a, const B& b, const char* ea, const char* eb, const char* file, int line) {
    if (a == b) return true;
    report(file, line, std::string(ea) + " == " + eb + "  (" + show(a) + " vs " + show(b) + ")");
    return false;
}

inline bool check_near(double a, double b, double tol, const char* ea, const char* eb,
                       const char* file, int line) {
    if (std::fabs(a - b) <= tol) return true;
    report(file, line,
           std::string(ea) + " ~= " + eb + "  (" + show(a) + " vs " + show(b) +
               ", |diff|=" + show(std::fabs(a - b)) + ", tol=" + show(tol) + ")");
    return false;
}

inline bool check_true(bool c, const char* expr, const char* file, int line) {
    if (c) return true;
    report(file, line, std::string(expr) + " is false");
    return false;
}

// ---- child processes (fork + exec) -------------------------------------------
//
// A test that needs a separate process (a death test, or a run that must start
// from a fresh process) calls run_in_child(fn). The child is NOT a plain fork:
// after fork the child execs this same test binary (/proc/self/exe) with
//   TSLM_TEST_CHILD_CASE=<test name>  TSLM_TEST_CHILD_INDEX=<k>
// where k counts the run_in_child calls of the current test case (0, 1, ...).
// The exec'd binary runs only that test case, from the start. Its first k
// run_in_child calls return at once without running fn (the parent already
// handled them); call k runs fn in-process and then _exit(0). Until call k the
// child's stdout and stderr go to /dev/null, so the parent sees (and captures)
// only fn's output, exactly as with the earlier plain fork.
//
// Why exec (B0.3; DECISIONS 2026-12-03): a CUDA context created by the parent
// cannot be used in a forked child (cudaErrorInitializationError, or a hang
// under compute-sanitizer). The exec'd child is a fresh process with its own
// context; re-running the test body up to call k rebuilds any state fn uses.
// Test bodies must therefore be deterministic up to each child call. A child
// that finishes the test body without reaching call k exits with
// CHILD_NOT_REACHED and the parent reports it as a failure.

constexpr int CHILD_NOT_REACHED = 97;  // exec'd child never reached call k
constexpr int CHILD_NO_CASE = 98;      // exec'd child: unknown test case name
constexpr int CHILD_EXEC_FAILED = 127;
constexpr int CHILD_SKIPPED = -2;      // run_in_child in a child, before call k

struct ChildState {
    const char* case_name = nullptr;  // test case being run (parent and child)
    int next_index = 0;               // run_in_child calls so far in this case
    int target = -1;                  // child: the call to run; -1 in the parent
    int saved_stdout = -1, saved_stderr = -1;  // child: fds restored at call k
};

inline ChildState& child_state() {
    static ChildState s;
    return s;
}

// Set by a program that has called comm_init (tests/mpi/mpi_test.h sets it to
// comm_size); nullptr means "not an MPI-aware test program". test.h itself
// never calls comm.h, so it works in programs that never call comm_init.
using CommSizeFn = int (*)();
inline CommSizeFn& comm_size_hook() {
    static CommSizeFn f = nullptr;
    return f;
}

// Environment variables an exec'd child must not inherit: the MPI launcher's
// (OpenMPI, PMIx, PMI, Slurm job step) and the harness's own child markers.
inline bool scrubbed_from_child(const std::string& kv) {
    static const char* const prefixes[] = {"TSLM_TEST_CHILD_", "OMPI_", "PMIX_", "PMI_", "SLURM_STEP_"};
    for (const char* p : prefixes)
        if (kv.rfind(p, 0) == 0) return true;
    return false;
}

// Parent side: fork, point the child's stderr at a pipe (when capturing) and
// exec this binary into test case `name`, call `index`. Returns the wait
// status, or -1 if the child could not be started.
inline int exec_child(const char* name, int index, std::string* captured_stderr) {
    // Everything the child needs is built before fork: after fork in a
    // multi-threaded process (the CUDA runtime starts threads) the child may
    // only call async-signal-safe functions (dup2, close, execve, _exit).
    std::vector<std::string> env_store;
    for (char** e = ::environ; *e; ++e) {
        const std::string kv(*e);
        if (!scrubbed_from_child(kv)) env_store.push_back(kv);
    }
    env_store.push_back(std::string("TSLM_TEST_CHILD_CASE=") + name);
    env_store.push_back("TSLM_TEST_CHILD_INDEX=" + std::to_string(index));
    std::vector<char*> envp;
    for (std::string& s : env_store) envp.push_back(&s[0]);
    envp.push_back(nullptr);
    char exe[] = "/proc/self/exe";
    char* argv[] = {exe, nullptr};

    int pipefd[2] = {-1, -1};
    if (captured_stderr && pipe(pipefd) != 0) return -1;
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid < 0) {
        if (captured_stderr) {
            close(pipefd[0]);
            close(pipefd[1]);
        }
        return -1;
    }
    if (pid == 0) {
        if (captured_stderr) {
            dup2(pipefd[1], STDERR_FILENO);
            close(pipefd[0]);
            close(pipefd[1]);
        }
        execve(exe, argv, envp.data());
        _exit(CHILD_EXEC_FAILED);
    }
    if (captured_stderr) {
        close(pipefd[1]);
        char buf[512];
        ssize_t n;
        while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) captured_stderr->append(buf, static_cast<size_t>(n));
        close(pipefd[0]);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return -1;
    return status;
}

// Runs fn in a child process (see above). Returns the child's wait status, -1
// if it could not be started, or CHILD_SKIPPED inside an exec'd child for a
// call the parent already handled. Exit statuses CHILD_NOT_REACHED,
// CHILD_NO_CASE and CHILD_EXEC_FAILED are reported here as test failures.
template <typename Fn>
int run_in_child(Fn fn, std::string* captured_stderr) {
    const CommSizeFn world = comm_size_hook();
    CHECK(world == nullptr || world() == 1,
          "run_in_child: refusing to fork in a multi-rank MPI job (world size %d); death tests and child "
          "processes run only in singleton tests (CLAUDE.md §10)",
          world ? world() : 0);
    ChildState& cs = child_state();
    const int index = cs.next_index++;
    if (cs.target >= 0) {  // inside an exec'd child
        if (index < cs.target) return CHILD_SKIPPED;
        std::fflush(nullptr);
        dup2(cs.saved_stdout, STDOUT_FILENO);
        dup2(cs.saved_stderr, STDERR_FILENO);
        fn();
        std::fflush(nullptr);
        _exit(0);  // fn returned normally
    }
    const int status = exec_child(cs.case_name ? cs.case_name : "", index, captured_stderr);
    if (status == -1) {
        report(__FILE__, __LINE__, "could not start a child process");
    } else if (WIFEXITED(status)) {
        const int code = WEXITSTATUS(status);
        const char* why = code == CHILD_NOT_REACHED ? "the test body did not reach the call (is it deterministic?)"
                          : code == CHILD_NO_CASE   ? "unknown test case"
                          : code == CHILD_EXEC_FAILED ? "exec of /proc/self/exe failed"
                                                      : nullptr;
        if (why)
            report(__FILE__, __LINE__,
                   std::string("child process for run_in_child call ") + std::to_string(index) + " of test " +
                       (cs.case_name ? cs.case_name : "?") + ": " + why);
    }
    return status;
}

// Runs fn in a child process (run_in_child) and returns whether it ended with
// SIGABRT (i.e. a CHECK fired), appending the child's stderr to
// *captured_stderr. Inside an exec'd child, calls before the target return
// true without running fn.
template <typename Fn>
bool dies_with_abort(Fn fn, std::string* captured_stderr) {
    const int status = run_in_child(fn, captured_stderr);
    if (status == CHILD_SKIPPED) return true;
    return status != -1 && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

// Exec'd child (TSLM_TEST_CHILD_CASE set): run only that test case, with
// stdout/stderr silenced until its target run_in_child call. Never returns.
inline void run_child_case(const char* name, const char* index_str) {
    ChildState& cs = child_state();
    cs.target = std::atoi(index_str ? index_str : "0");
    std::fflush(nullptr);
    cs.saved_stdout = dup(STDOUT_FILENO);
    cs.saved_stderr = dup(STDERR_FILENO);
    const int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
        dup2(devnull, STDOUT_FILENO);
        dup2(devnull, STDERR_FILENO);
        close(devnull);
    }
    for (const TestCase& t : registry()) {
        if (std::strcmp(t.name, name) != 0) continue;
        cs.case_name = t.name;
        cs.next_index = 0;
        t.fn();
        std::fflush(nullptr);
        _exit(CHILD_NOT_REACHED);
    }
    _exit(CHILD_NO_CASE);
}

inline int run_all() {
    if (const char* child_case = std::getenv("TSLM_TEST_CHILD_CASE"))
        run_child_case(child_case, std::getenv("TSLM_TEST_CHILD_INDEX"));
    int failed_tests = 0;
    const auto& tests = registry();
    for (const TestCase& t : tests) {
        current_failures() = 0;
        child_state().case_name = t.name;
        child_state().next_index = 0;
        t.fn();
        const bool ok = current_failures() == 0;
        if (!ok) ++failed_tests;
        std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", t.name);
        std::fflush(stdout);
    }
    std::printf("%zu tests, %d failed\n", tests.size(), failed_tests);
    return failed_tests == 0 ? 0 : 1;
}

}  // namespace test
}  // namespace tslm

#define TEST(name)                                                              \
    static void tslm_test_##name();                                             \
    static const ::tslm::test::Registrar tslm_test_registrar_##name(#name, tslm_test_##name); \
    static void tslm_test_##name()

#define TEST_MAIN() \
    int main() { return ::tslm::test::run_all(); }

#define EXPECT_EQ(a, b) ((void)::tslm::test::check_eq((a), (b), #a, #b, __FILE__, __LINE__))
#define EXPECT_NEAR(a, b, tol) \
    ((void)::tslm::test::check_near((a), (b), (tol), #a, #b, __FILE__, __LINE__))
#define EXPECT_TRUE(c) ((void)::tslm::test::check_true(static_cast<bool>(c), #c, __FILE__, __LINE__))

#define ASSERT_EQ(a, b) \
    do { if (!::tslm::test::check_eq((a), (b), #a, #b, __FILE__, __LINE__)) return; } while (0)
#define ASSERT_NEAR(a, b, tol) \
    do { if (!::tslm::test::check_near((a), (b), (tol), #a, #b, __FILE__, __LINE__)) return; } while (0)
#define ASSERT_TRUE(c) \
    do { if (!::tslm::test::check_true(static_cast<bool>(c), #c, __FILE__, __LINE__)) return; } while (0)
