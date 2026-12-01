// src/core/pooled_kv.cpp - a session's per-position caches backed from a model's KV pool (pooled_kv.hpp).
#include "basalt/core/pooled_kv.hpp"

namespace basalt::core {

void* PooledKv::add(uint64_t per_cell, int64_t cells, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(per_cell * (uint64_t) cells, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(per_cell);
    fixed_.push_back(0);
    return p;
}

bool PooledKv::add_cells(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err) {
    if (stride_ != 0) {
        err = "a session's cells are laid out once";
        return false;
    }
    std::vector<uint64_t> off;
    uint64_t pos = 0;
    for (const uint64_t c : per_cell) {
        off.push_back(pos);
        pos += (c + 15) & ~(uint64_t) 15;
    }
    if (pos == 0) return true;
    uint8_t* base = static_cast<uint8_t*>(add(pos, cells, err));
    if (!base) return false;
    stride_ = (int64_t) pos;
    at.clear();
    for (const uint64_t o : off) at.push_back(base + o);
    return true;
}

void* PooledKv::add_fixed(uint64_t bytes, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(bytes, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(0);
    fixed_.push_back(bytes);
    return p;
}

namespace {
// the bytes array i of a session backing `positions` positions maps
uint64_t want_bytes(uint64_t per_cell, uint64_t fixed, int64_t positions) {
    return positions <= 0 ? 0 : per_cell > 0 ? (uint64_t) positions * per_cell : fixed;
}
}  // namespace

bool PooledKv::back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err) {
    refused = false;
    if (arrays_.empty() || positions <= backed_) return true;
    const std::lock_guard<std::mutex> lk(shared.mu);
    uint64_t grow = backed_ == 0 ? unmapped_ : 0;
    const uint64_t extra = grow;
    for (size_t i = 0; i < arrays_.size(); ++i) grow += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions));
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
        ok = arrays_[i]->ensure(want_bytes(cell_[i], fixed_[i], positions), 0, err, stream);
        got += arrays_[i]->backed() - before;
    }
    if (got + extra < grow) shared.pool.give(grow - got - extra);
    if (!ok) {
        if (backed_ == 0) shared.pool.give(extra);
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
        arrays_[i]->trim(want_bytes(cell_[i], fixed_[i], positions));
        freed += before - arrays_[i]->backed();
    }
    shared.pool.give(freed + (positions == 0 ? unmapped_ : 0));
    backed_ = positions;
}

uint64_t PooledKv::backing() const {
    uint64_t n = 0;
    for (const auto& a : arrays_) n += a->backed();
    return n;
}

uint64_t PooledKv::fixed_bytes() const {
    uint64_t n = 0;
    for (uint64_t f : fixed_) n += f;
    return n;
}

uint64_t PooledKv::least_backing() const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], 1)) + arrays_[i]->backed();
    return n + unmapped_;
}

uint64_t PooledKv::position_bytes() const {
    uint64_t n = 0;
    for (uint64_t c : cell_) n += c;
    return n;
}

}  // namespace basalt::core
