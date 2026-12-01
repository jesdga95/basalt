// include/basalt/core/pooled_kv.hpp - a session's per-position caches backed from a model's KV pool (kv_pool.hpp): each cache
// reserves the address range of the whole context (ElasticArray) and maps it as the conversation grows, so kernels, cache
// addresses and captured graphs are those of contiguous caches and a row's bits do not change. The shared piece a model's
// session builds its ModelSession::kv_back / kv_trim / kv_bytes on.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_pool.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// The pool a model's sessions share, and the lock over it: a prompt read on a worker thread backs its cells beside the
/// serving thread's.
struct SharedKvPool {
    KvPool pool;
    std::mutex mu;
};

class PooledKv {
public:
    /// A cache of `per_cell` bytes a position over `cells` positions, reserved on the current device and backed on demand;
    /// its fixed address (null with `err` when the range cannot be reserved).
    void* add(uint64_t per_cell, int64_t cells, std::string& err);
    /// The first `positions` positions of every cache backed from `shared` (new pages zeroed on `stream`). False with nothing
    /// counted when the pool is short (`refused`) or a map failed (`err`).
    bool back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err);
    /// Every cache past `positions` given back to `shared` (the device is synchronised first: ElasticArray::trim).
    void trim(int64_t positions, SharedKvPool& shared);
    bool empty() const { return arrays_.empty(); }
    int64_t backed() const { return backed_; }
    /// The device bytes the caches map now.
    uint64_t backing() const;
    /// One position's bytes across the caches.
    uint64_t position_bytes() const;

private:
    std::vector<std::unique_ptr<ElasticArray>> arrays_;
    std::vector<uint64_t> cell_;
    int64_t backed_ = 0;
};

}  // namespace basalt::core
