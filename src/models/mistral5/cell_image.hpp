// A Mistral 5 conversation's position-indexed buffers for parking and swap.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <vector>

namespace basalt::models::mistral5 {

// The store can cut each buffer at any position. Keep the resident image unchanged. A split image has one
// buffer for the index range and one per layer for its packed K/V, including the optional BF16 draft layer.
// A page boundary or a change in the number of resident positions does not change the image.
struct CellImage {
    uint8_t* cells;
    int64_t stride;
    const std::vector<SdsaCache>& caches;
    const SdsaCache& draft;
    const std::vector<uint8_t*>& mapped;

    bool split() const { return !caches.empty() && caches.front().pages; }
    int format() const { return split() ? 0x4d38 : 0x4d35; }   // reject the old layer-major single buffer
    size_t count() const { return split() ? 1 + caches.size() + (draft.pages ? 1 : 0) : 1; }
    const SdsaCache& layer(size_t i) const { return i == caches.size() ? draft : caches[i]; }
    int64_t row_bytes(size_t part) const {
        if (!split()) return stride;
        return part == 0 ? caches.front().idx_cs : (int64_t) kv_row_bytes(layer(part - 1).fmt);
    }

    void allocate(std::vector<core::ConversationKv>& kv, int64_t positions) const {
        kv.clear();
        kv.resize(count());
        for (size_t i = 0; i < kv.size(); ++i) {
            auto& k = kv[i];
            k.format = format();
            k.page_size = 1;
            k.cells = positions;
            k.head_dim = row_bytes(i);
            k.k.resize_for_overwrite((size_t) positions * (size_t) k.head_dim);
        }
    }

    bool matches(const std::vector<core::ConversationKv>& kv, int64_t positions) const {
        if (kv.size() != count()) return false;
        for (size_t i = 0; i < kv.size(); ++i) {
            const auto& k = kv[i];
            if (k.format != format() || k.page_size != 1 || k.cells != positions || k.head_dim != row_bytes(i) ||
                k.k.size() < (size_t) positions * (size_t) k.head_dim) return false;
        }
        return true;
    }

    template <class Image, class PeerFn = std::nullptr_t>
    bool transfer(Image& kv, int64_t positions, uint8_t* peer_cells = nullptr,
                  const std::vector<SdsaCache>* peer_caches = nullptr, const SdsaCache* peer_draft = nullptr,
                  PeerFn&& run_peer = nullptr) const {
        // Keep the direction independent of capture through the nested visitors.
        static constexpr bool save = !std::is_const_v<Image>;
        const auto device = [&](auto& buf, uint8_t* base, uint8_t* peer_base, size_t bytes, size_t row, int64_t cs) {
            return buf.visit(0, bytes, [&](auto* p, size_t n, size_t at) {
                if (!core::cells_copy(const_cast<uint8_t*>(p), base, at, n, row, cs, save)) return false;
                if constexpr (!save && !std::is_same_v<std::decay_t<PeerFn>, std::nullptr_t>) {
                    if (peer_base) {
                        bool ok1 = false;
                        run_peer([&] {
                            ok1 = core::cells_copy(const_cast<uint8_t*>(p), peer_base, at, n, row, cs, false);
                        });
                        return ok1;
                    }
                }
                return true;
            });
        };
        if (!device(kv[0].k, cells, peer_cells, (size_t) positions * (size_t) row_bytes(0), 1, 0)) return false;
        size_t layer_offset = 0;
        for (size_t part = 1; part < kv.size(); ++part) {
            const auto& c = layer(part - 1);
            uint8_t* peer_kv = nullptr;
            if constexpr (!save) {
                if (peer_caches) {
                    const size_t i = part - 1;
                    peer_kv = (i == caches.size() ? *peer_draft : (*peer_caches)[i]).kv;
                }
            }
            auto& buf = kv[part].k;
            const size_t rb = kv_row_bytes(c.fmt);
            const int64_t prefix = std::min<int64_t>(positions, c.resident);
            if (!device(buf, c.kv, peer_kv, (size_t) prefix * rb, rb, c.cs)) return false;
            for (int64_t pos = prefix; pos < positions; pos += kKvPage) {
                uint8_t* page = mapped[(size_t) (pos - prefix) / kKvPage] + layer_offset;
                const size_t bytes = (size_t) std::min<int64_t>(kKvPage, positions - pos) * rb;
                const size_t offset = (size_t) pos * rb;
                if (!buf.visit(offset, bytes, [&](auto* p, size_t n, size_t at) {
                        if constexpr (save) std::memcpy(p, page + (at - offset), n);
                        else std::memcpy(page + (at - offset), p, n);
                        return true;
                    })) return false;
            }
            layer_offset += kKvPage * rb;
        }
        return true;
    }
};

}  // namespace basalt::models::mistral5
