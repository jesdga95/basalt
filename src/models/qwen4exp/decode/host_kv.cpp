#include "host_kv.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::core {

bool QsaHostKv::open(int64_t layers, int64_t pages, int64_t page_cells, uint64_t page_bytes, std::string& err) {
    if (layers <= 0 || pages <= 0 || page_cells <= 0 || !page_bytes || layers > INT64_MAX / 2 ||
        pages > INT64_MAX / page_cells || (uint64_t) pages > UINT64_MAX / page_bytes) {
        err = "invalid streamed KV host geometry";
        return false;
    }
    max_cells_ = pages * page_cells;
    count_ = 2 * layers;
    page_cells_ = page_cells;
    page_bytes_ = page_bytes;
    planes_ = std::make_unique<ElasticArray[]>(count_);
    for (int64_t i = 0; i < count_; ++i) {
        if (!planes_[i].open(pages * page_bytes, err, 1, false, true)) return false;
        if (!planes_[i].host_vmm()) {
            err = "cannot reserve a host VMM range for streamed KV";
            return false;
        }
    }
    // Grow the first granule separately so even a single large prompt can give back its entire tail.
    uint64_t refused_bytes = 0;
    return ensure(1, nullptr, refused_bytes, err);
}

uint64_t QsaHostKv::bytes(int64_t cells) const {
    return (1 + (std::max<int64_t>(1, cells) - 1) / page_cells_) * page_bytes_;
}

bool QsaHostKv::grow(uint64_t target, bool& refused, std::string& err) {
    for (int64_t i = 0; i < count_; ++i) {
        if (!planes_[i].ensure(target, 0, err)) {
            refused = planes_[i].out_of_memory();
            return false;
        }
    }
    return true;
}

bool QsaHostKv::shrink(uint64_t target) {
    for (int64_t i = 0; i < count_; ++i) {
        planes_[i].trim(target);
        if (!planes_[i].usable()) usable_ = false;
    }
    return usable_;
}

bool QsaHostKv::trim(int64_t cells) {
    const uint64_t keep = bytes(cells);
    return usable_ && (!planes_[0].reclaimable(keep) || shrink(keep));
}

bool QsaHostKv::ensure(int64_t cells, QsaHostKv* peer, uint64_t& refused_bytes, std::string& err) {
    refused_bytes = 0;
    if (!usable_ || (peer && !peer->usable_)) {
        err = "streamed KV host backing is uncertain";
        return false;
    }
    if (cells > max_cells_ || (peer && cells > peer->max_cells_)) {
        err = "streamed KV exceeds its host range";
        return false;
    }
    const uint64_t need = bytes(cells), other = peer ? peer->bytes(cells) : 0;
    const uint64_t prev = planes_[0].backed(), prev_peer = peer ? peer->planes_[0].backed() : 0;
    if (need <= prev && other <= prev_peer) return true;
    // All planes of a rank have identical geometry and grow and trim together.
    const uint64_t extra = count_ * planes_[0].growth(need) +
                           (peer ? peer->count_ * peer->planes_[0].growth(other) : 0);
    bool known = false;
    const uint64_t budget = platform::ram_budget(&known);
    if (known && extra > budget) {
        refused_bytes = extra;
        err = "insufficient pinned RAM to extend streamed KV within the RAM reserve";
        return false;
    }
    bool refused = false;
    if (grow(need, refused, err) && (!peer || peer->grow(other, refused, err))) return true;
    const bool restored = shrink(prev);
    const bool peer_restored = !peer || peer->shrink(prev_peer);
    if (!restored || !peer_restored) {
        err += " (streamed KV host rollback failed)";
    } else if (refused) {
        refused_bytes = extra;
    }
    return false;
}

}  // namespace basalt::core
