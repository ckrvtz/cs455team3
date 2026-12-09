// devbuf.h: device-memory helpers for tests (ROADMAP_CUDA.md §6.1, task B0.3).
//
// Tests never pass host memory to ops:: or dereference model buffers
// (params, grads, m, v, the activation arena, model_logits). Pointers that
// ops and the model see come from dev_malloc, so the same test runs in every
// build: in the CPU build "device" memory is host memory and these helpers
// are plain copies (results are bit-identical to calling ops on host arrays);
// in the CUDA build they are cudaMalloc/cudaMemcpy through backend.h.
//
//   DevBuf<T> d(n);              n uninitialised elements (dev_malloc)
//   DevBuf<T> d(host_vector);    dev_malloc + copy_h2d
//   DevBuf<T> d(host_ptr, n);    same, from a host array
//   d.ptr(), d.size()            device pointer (nullptr when n == 0), count
//   d.to_host()                  std::vector<T> via copy_d2h
//   d.upload(host_vector)        copy_h2d into the existing buffer (same size)
//
//   to_host(dev_ptr, n)          copy n elements of any device buffer (e.g.
//                                m->params, model_logits(m)) to a vector
//   read_at(dev_ptr, i)          one element of a device buffer
//   write_at(dev_ptr, i, value)  set one element of a device buffer
//   upload(dev_ptr, host_vector) copy a whole vector into a device buffer
//
// DevBuf frees its buffer in the destructor; it is movable, not copyable.
// A temporary DevBuf may be passed straight to an op (DevBuf<T>(v).ptr()):
// it lives until the end of the full expression.
#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "tslm/backend.h"
#include "tslm/common.h"

namespace tslm {
namespace test {

template <typename T>
class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t n) : n_(n), p_(static_cast<T*>(dev_malloc(n * sizeof(T)))) {}
    DevBuf(const T* host, size_t n) : DevBuf(n) {
        if (n) copy_h2d(p_, host, n * sizeof(T));
    }
    explicit DevBuf(const std::vector<T>& host) : DevBuf(host.data(), host.size()) {}
    ~DevBuf() { dev_free(p_); }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : n_(o.n_), p_(o.p_) {
        o.n_ = 0;
        o.p_ = nullptr;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            dev_free(p_);
            n_ = std::exchange(o.n_, size_t(0));
            p_ = std::exchange(o.p_, nullptr);
        }
        return *this;
    }

    T* ptr() { return p_; }
    const T* ptr() const { return p_; }
    size_t size() const { return n_; }

    std::vector<T> to_host() const {
        std::vector<T> h(n_);
        if (n_) copy_d2h(h.data(), p_, n_ * sizeof(T));
        return h;
    }
    void upload(const std::vector<T>& host) {
        CHECK(host.size() == n_, "DevBuf::upload: %zu elements into a buffer of %zu", host.size(), n_);
        if (n_) copy_h2d(p_, host.data(), n_ * sizeof(T));
    }

private:
    size_t n_ = 0;
    T* p_ = nullptr;
};

template <typename T>
std::vector<T> to_host(const T* dev, size_t n) {
    std::vector<T> h(n);
    if (n) copy_d2h(h.data(), dev, n * sizeof(T));
    return h;
}

template <typename T>
T read_at(const T* dev, size_t i) {
    T v;
    copy_d2h(&v, dev + i, sizeof(T));
    return v;
}

template <typename T>
void write_at(T* dev, size_t i, T value) {
    copy_h2d(dev + i, &value, sizeof(T));
}

template <typename T>
void upload(T* dev, const std::vector<T>& host) {
    if (!host.empty()) copy_h2d(dev, host.data(), host.size() * sizeof(T));
}

}  // namespace test
}  // namespace tslm
