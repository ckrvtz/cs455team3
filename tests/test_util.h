// test_util.h: host-side helpers shared by several tests (moved here in
// B0.3 from the copies in test_bench, test_checkpoint, test_eval,
// test_signoff, test_smoke and test_train; DECISIONS 2026-11-18 cleanup).
//
//   tmp_dir()      $TSLM_TEST_TMPDIR (set by `make test`), else "."
//   ensure_comm()  comm_init once per process (serial: no-op collectives)
//   read_file(p)   whole file as a string; CHECK-fails if it cannot be opened
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

#include "tslm/comm.h"
#include "tslm/common.h"

namespace tslm {
namespace test {

inline std::string tmp_dir() {
    const char* t = std::getenv("TSLM_TEST_TMPDIR");
    return std::string(t ? t : ".");
}

inline void ensure_comm() {
    static bool inited = false;
    if (!inited) {
        int argc = 0;
        char** argv = nullptr;
        comm_init(&argc, &argv);
        inited = true;
    }
}

inline std::string read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    CHECK(f, "cannot read %s", path.c_str());
    std::string s;
    char b[4096];
    size_t n;
    while ((n = std::fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    std::fclose(f);
    return s;
}

}  // namespace test
}  // namespace tslm
