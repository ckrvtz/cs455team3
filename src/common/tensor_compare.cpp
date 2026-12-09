// tensor_compare.cpp: ROADMAP §10 comparison of two tensor files (see
// include/tslm/tensor_compare.h; B0.5).
#include "tslm/tensor_compare.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace tslm {

namespace {

bool starts_with(const std::string& s, const char* p) { return s.compare(0, std::strlen(p), p) == 0; }

bool is_float(DType d) { return d == DType::F32 || d == DType::F64; }

// rel-L2 of b against reference a; inf if either holds a NaN/inf.
double rel_l2(const NamedTensor& a, const NamedTensor& b) {
    double num = 0, den = 0;
    for (uint64_t i = 0; i < a.numel(); ++i) {
        const double x = a.f(i), y = b.f(i);
        if (!std::isfinite(x) || !std::isfinite(y)) return INFINITY;
        num += (y - x) * (y - x);
        den += x * x;
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

CompareRow compare_one(const NamedTensor& a, const NamedTensor& b, double loss_rel, double grad_rel_l2) {
    CompareRow r;
    r.name = a.name;
    if (a.dtype != b.dtype || a.dims != b.dims) {
        r.metric = "shape";
        r.value = 1;
        return r;
    }
    if (a.name == "loss" && is_float(a.dtype) && a.numel() == 1) {
        r.metric = "rel";
        r.tol = loss_rel;
        const double x = a.f(0), y = b.f(0);
        r.value = (std::isfinite(x) && std::isfinite(y)) ? (x != 0 ? std::fabs(y - x) / std::fabs(x) : std::fabs(y))
                                                         : INFINITY;
        r.pass = r.value < r.tol;
    } else if (starts_with(a.name, "grad.") && is_float(a.dtype)) {
        r.metric = "rel-L2";
        r.tol = grad_rel_l2;
        r.value = rel_l2(a, b);
        r.pass = r.value < r.tol;
    } else {
        r.metric = "exact";
        r.value = a.data == b.data ? 0 : 1;
        r.pass = r.value == 0;
    }
    return r;
}

}  // namespace

CompareResult compare_tensor_files(const TensorFile& a, const TensorFile& b, double loss_rel, double grad_rel_l2) {
    CompareResult res;
    for (const NamedTensor& ta : a.tensors) {
        const NamedTensor* tb = b.find(ta.name);
        if (!tb) {
            CompareRow r;
            r.name = ta.name;
            r.metric = "missing";
            r.value = 1;
            res.rows.push_back(r);
            continue;
        }
        res.rows.push_back(compare_one(ta, *tb, loss_rel, grad_rel_l2));
    }
    for (const NamedTensor& tb : b.tensors) {
        if (a.find(tb.name)) continue;
        CompareRow r;
        r.name = tb.name;
        r.metric = "missing";
        r.value = 1;
        res.rows.push_back(r);
    }
    res.pass = !res.rows.empty();
    for (const CompareRow& r : res.rows) res.pass = res.pass && r.pass;
    return res;
}

std::string format_compare_result(const CompareResult& r) {
    size_t w = 6;
    for (const CompareRow& row : r.rows) w = row.name.size() > w ? row.name.size() : w;
    std::string out;
    char line[512];
    std::snprintf(line, sizeof(line), "%-*s  %-7s  %-10s  %-10s  %s\n", int(w), "tensor", "metric", "value", "bound",
                  "result");
    out += line;
    int failed = 0, worst_idx = -1;
    double worst_grad = 0;
    for (size_t i = 0; i < r.rows.size(); ++i) {
        const CompareRow& row = r.rows[i];
        char bound[32];
        if (row.metric == "rel" || row.metric == "rel-L2") std::snprintf(bound, sizeof(bound), "< %.0e", row.tol);
        else std::snprintf(bound, sizeof(bound), "%s", row.metric == "exact" ? "== 0" : "-");
        std::snprintf(line, sizeof(line), "%-*s  %-7s  %-10.3e  %-10s  %s\n", int(w), row.name.c_str(),
                      row.metric.c_str(), row.value, bound, row.pass ? "ok" : "FAIL");
        out += line;
        if (!row.pass) ++failed;
        if (row.metric == "rel-L2" && !(row.value <= worst_grad)) {
            worst_grad = row.value;
            worst_idx = int(i);
        }
    }
    std::snprintf(line, sizeof(line), "%zu tensors, %d failed; worst gradient rel-L2 %.3e%s%s; %s\n", r.rows.size(),
                  failed, worst_grad, worst_idx >= 0 ? " (" : "", worst_idx >= 0 ? (r.rows[worst_idx].name + ")").c_str() : "",
                  r.pass ? "PASS" : "FAIL");
    out += line;
    return out;
}

}  // namespace tslm
