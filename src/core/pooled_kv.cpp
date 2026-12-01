// src/core/pooled_kv.cpp - a session's per-position caches backed from a model's KV pool (pooled_kv.hpp).
#include "basalt/core/pooled_kv.hpp"

namespace basalt::core {

void* PooledKv::add(uint64_t per_cell, int64_t cells, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(per_cell * (uint64_t) cells, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(per_cell);
    return p;
}

bool PooledKv::back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err) {
    refused = false;
    if (arrays_.empty() || positions <= backed_) return true;
    const std::lock_guard<std::mutex> lk(shared.mu);
    uint64_t grow = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) grow += arrays_[i]->growth((uint64_t) positions * cell_[i]);
    if (!shared.pool.take(grow)) {
        refused = true;
        err = "the KV pool has no room for " + std::to_string((long long) positions) + " positions (" +
              std::to_string(shared.pool.free() >> 20) + " MiB free, " + std::to_string(grow >> 20) + " MiB needed)";
        return false;
    }
    uint64_t got = 0;
    bool ok = true;
    for (size_t i = 0; i < arrays_.size() && ok; ++i) {
        const uint64_t before = arrays_[i]->backed();
        ok = arrays_[i]->ensure((uint64_t) positions * cell_[i], 0, err, stream);
        got += arrays_[i]->backed() - before;
    }
    if (got < grow) shared.pool.give(grow - got);
    if (!ok) {
        refused = true;
        err = "the KV cells could not be mapped (" + err + ")";
        return false;
    }
    backed_ = positions;
    return true;
}

void PooledKv::trim(int64_t positions, SharedKvPool& shared) {
    if (arrays_.empty() || positions >= backed_) return;
    if (positions < 0) positions = 0;
    const std::lock_guard<std::mutex> lk(shared.mu);
    uint64_t freed = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        const uint64_t before = arrays_[i]->backed();
        arrays_[i]->trim((uint64_t) positions * cell_[i]);
        freed += before - arrays_[i]->backed();
    }
    shared.pool.give(freed);
    backed_ = positions;
}

uint64_t PooledKv::backing() const {
    uint64_t n = 0;
    for (const auto& a : arrays_) n += a->backed();
    return n;
}

uint64_t PooledKv::position_bytes() const {
    uint64_t n = 0;
    for (uint64_t c : cell_) n += c;
    return n;
}

}  // namespace basalt::core
