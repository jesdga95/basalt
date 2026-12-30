// The streamed QSA host copy. One fixed address per plane, with the same prefix backed on every layer.
#pragma once

#include "basalt/core/elastic_array.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::core {

class QsaHostKv {
public:
    bool open(int64_t layers, int64_t pages, int64_t page_cells, uint64_t page_bytes, std::string& err);
    uint8_t* plane(int64_t layer, int side) const { return planes_[2 * layer + side].data(); }
    uint64_t backed() const { return planes_[0].backed() * count_; }
    bool usable() const { return usable_; }
    int64_t cells() const { return usable_ ? (int64_t) (planes_[0].backed() / page_bytes_) * page_cells_ : 0; }
    // Grow both ranks as one transaction. An allocation refusal leaves the old prefix intact.
    bool ensure(int64_t cells, QsaHostKv* peer, uint64_t& refused_bytes, std::string& err);
    // The caller has retired the old sequence. Keep the initial mapping for the next one.
    bool trim(int64_t cells);

private:
    uint64_t bytes(int64_t cells) const;
    bool grow(uint64_t target, bool& refused, std::string& err);
    bool shrink(uint64_t target);

    std::unique_ptr<ElasticArray[]> planes_;
    int64_t count_ = 0, page_cells_ = 0, max_cells_ = 0;
    uint64_t page_bytes_ = 0;
    bool usable_ = true;
};

}  // namespace basalt::core
