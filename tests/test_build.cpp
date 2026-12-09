// test_build.cpp: checks that the Makefile's BACKEND/COMM/REAL/MODE selection
// reaches the code consistently (ROADMAP P0.1).
#include "test.h"

#include "tslm/build_config.h"

#include <cstdio>
#include <cstring>
#include <string>

TEST(build_description_matches_constants) {
    const std::string desc = tslm::build_description();
    std::printf("    build: %s\n", desc.c_str());

    const std::string want_prefix = std::string("backend=") + tslm::BUILD_BACKEND +
                                    " comm=" + tslm::BUILD_COMM + " real=" + tslm::BUILD_REAL +
                                    " mode=";
    EXPECT_EQ(desc.compare(0, want_prefix.size(), want_prefix), 0);

    // " mode=<mode>", then " attention=<cublas|causal>" in CUDA builds (D-M17).
    std::string rest = desc.substr(want_prefix.size());
    const size_t sp = rest.find(' ');
    const std::string mode = rest.substr(0, sp);
    EXPECT_TRUE(mode == "release" || mode == "debug");
    const std::string tail = sp == std::string::npos ? std::string() : rest.substr(sp);
#if defined(TSLM_BACKEND_CUDA)
    EXPECT_EQ(tail, std::string(" attention=") + tslm::BUILD_ATTENTION);
#else
    EXPECT_EQ(tail, std::string());
#endif
    EXPECT_EQ(tslm::REAL_IS_DOUBLE, std::strcmp(tslm::BUILD_REAL, "double") == 0);
}

// All four builds exist (Phase M removed the COMM=mpi guards, M0.3): the
// backend and comm strings follow the -D macros the Makefile passed.
TEST(backend_and_comm_match_macros) {
    const std::string backend = tslm::BUILD_BACKEND;
#if defined(TSLM_BACKEND_CUDA)
    EXPECT_EQ(backend, std::string("cuda"));
#else
    EXPECT_EQ(backend, std::string("cpu"));
#endif
#if defined(TSLM_COMM_MPI)
    EXPECT_EQ(std::string(tslm::BUILD_COMM), std::string("mpi"));
#else
    EXPECT_EQ(std::string(tslm::BUILD_COMM), std::string("serial"));
#endif
}

// ATTENTION=cublas|causal (D-M17, M3.6) reaches the code: the define exists
// only in CUDA builds, and BUILD_ATTENTION follows it.
TEST(attention_mode_matches_macro) {
    const std::string attention = tslm::BUILD_ATTENTION;
    std::printf("    attention: %s\n", attention.c_str());
#if defined(TSLM_ATTENTION_CAUSAL)
    EXPECT_EQ(attention, std::string("causal"));
#elif defined(TSLM_BACKEND_CUDA)
    EXPECT_EQ(attention, std::string("cublas"));
#else
    EXPECT_EQ(attention, std::string("triangular"));
#endif
}

TEST_MAIN()
