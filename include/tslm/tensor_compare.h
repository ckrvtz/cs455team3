// tensor_compare.h: compare two tensor files (tensor_file.h) by the ROADMAP
// §10 cross-version protocol (ROADMAP_CUDA.md §6.2 item 4, B0.5). Host-only.
//
// Both files must hold the same tensor names, in any order, with the same
// dtype and dims. Each tensor is then checked by its name:
//   "loss"         rel = |a - b| / |a|          must be < loss_rel
//   "grad.*"       rel-L2 = ||a - b||_2 / ||a||_2 (the absolute norm if
//                  ||a|| = 0), in double        must be < grad_rel_l2
//   anything else  (config, seed, tokens, targets, ...) bit-identical: the
//                  two runs must have had the same configuration and input
// "a" is the reference (serial). A NaN or inf anywhere fails. Files without a
// "loss" tensor are allowed; then only the other rules apply.
#pragma once

#include "tslm/tensor_file.h"

#include <string>
#include <vector>

namespace tslm {

struct CompareRow {
    std::string name;
    std::string metric;  // "rel", "rel-L2", "exact", or "missing"/"shape" for a mismatch
    double value = 0;    // the error (exact: 0 if identical, else 1)
    double tol = 0;      // value must be < tol ("exact": value must be 0)
    bool pass = false;
};

struct CompareResult {
    std::vector<CompareRow> rows;  // in the order of file a, then names only in b
    bool pass = false;             // every row passed
};

CompareResult compare_tensor_files(const TensorFile& a, const TensorFile& b, double loss_rel, double grad_rel_l2);

// The rows as an aligned text table, one line per tensor, then a summary line.
std::string format_compare_result(const CompareResult& r);

}  // namespace tslm
