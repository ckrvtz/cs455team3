// compare_tensors: compare two tensor files by the ROADMAP §10 cross-version
// protocol (ROADMAP_CUDA.md §6.2, B0.5). Host-only.
//
//   bin/compare_tensors REF.tsgd OTHER.tsgd [--loss_rel 1e-4] [--grad_rel_l2 1e-3]
//
// REF is the serial dump (bin/dump_step). Prints one row per tensor and a
// summary; exit status 0 iff every tensor passes (rules and defaults:
// include/tslm/tensor_compare.h; the defaults are the §10 bounds).
#include "tslm/common.h"
#include "tslm/tensor_compare.h"
#include "tslm/tensor_file.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace tslm;

namespace {

double parse_positive(const std::string& key, const char* s) {
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    CHECK(errno == 0 && end != s && *end == '\0' && std::isfinite(v) && v > 0, "%s: bad value '%s'", key.c_str(), s);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::string files[2];
    int nfiles = 0;
    double loss_rel = 1e-4, grad_rel_l2 = 1e-3;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--loss_rel" || arg == "--grad_rel_l2") {
            CHECK(i + 1 < argc, "missing value for '%s'", arg.c_str());
            (arg == "--loss_rel" ? loss_rel : grad_rel_l2) = parse_positive(arg, argv[++i]);
        } else {
            CHECK(arg.compare(0, 2, "--") != 0, "unknown option '%s'", arg.c_str());
            CHECK(nfiles < 2, "more than two files given ('%s')", arg.c_str());
            files[nfiles++] = arg;
        }
    }
    CHECK(nfiles == 2, "usage: compare_tensors REF.tsgd OTHER.tsgd [--loss_rel X] [--grad_rel_l2 Y]");
    TensorFile a, b;
    std::string err;
    CHECK(load_tensor_file(files[0], &a, &err), "%s", err.c_str());
    CHECK(load_tensor_file(files[1], &b, &err), "%s", err.c_str());
    const CompareResult r = compare_tensor_files(a, b, loss_rel, grad_rel_l2);
    std::printf("compare_tensors: %s (reference) vs %s\n%s", files[0].c_str(), files[1].c_str(),
                format_compare_result(r).c_str());
    return r.pass ? 0 : 1;
}
