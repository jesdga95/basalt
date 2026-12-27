// src/core/expert_tier_ext.cpp - mapped extension prefixes and compaction before partial lending.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::count_ext_live() {
    if (ext_phys_.empty() || ext_per_layer_ == 0) {
        ext_live_.clear();
        return;
    }
    ext_live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = ext_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < ext_n(l) && ext_phys_[(size_t) (ext_lo(l) + k)] < mapped) ++k;
        ext_live_[(size_t) l] = k;
    }
}

void ExpertTier::keep_hottest_ext(const std::vector<int64_t>& keep_ext) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held, before_e;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t xlo = nb + ext_lo(l), cur = ext_live_n(l);
        const int64_t kept = std::min(keep_ext[(size_t) l], cur);
        held.clear();
        for (int64_t s = xlo; s < xlo + cur; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        before_e.clear();
        before_e.reserve(held.size());
        for (int32_t s : held) before_e.push_back(owner_[(size_t) s]);
        std::fill(hot.begin(), hot.end(), 0);
        auto move_slot = [&](int32_t src, int32_t dst) {
            const int32_t e = owner_[(size_t) src];
            const int32_t old = owner_[(size_t) dst];
            if (old >= 0 && res_[base + old] == dst) res_[base + old] = -1;
            if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src),
                                                       (size_t) blob_bytes_at(l, e), cudaMemcpyDeviceToDevice, copy_stream_);
                ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier ext keep copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
            }
            owner_[(size_t) dst] = e;
            res_[base + e] = dst;
            owner_[(size_t) src] = -1;
        };
        if (ext_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            int64_t d = xlo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= xlo && src < xlo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                move_slot(src, (int32_t) d);
                ++d;
            }
        } else if (kept > 0) {
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = xlo; s < xlo + kept; ++s) {
                const uint64_t c = slot_cap(l, (int32_t) s);
                auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
                if (it != kcap.end() && *it == c) {
                    ++avail[(size_t) (it - kcap.begin())];
                } else {
                    const size_t pos = (size_t) (it - kcap.begin());
                    kcap.insert(it, c);
                    avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
                }
            }
            std::vector<int32_t> outside_hot;
            for (int32_t src : held) {
                const int e = owner_[(size_t) src];
                const uint64_t sz = blob_bytes_at(l, e);
                size_t pick = kcap.size();
                for (size_t c = 0; c < kcap.size(); ++c) {
                    if (kcap[c] >= sz && avail[c] > 0) { pick = c; break; }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < xlo || src >= xlo + kept) outside_hot.push_back(src);
            }
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(xlo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (xlo + i));
                    if (c >= sz && c < direct_cap) { direct = i; direct_cap = c; }
                }
                if (direct >= 0) { move_slot(src, (int32_t) (xlo + direct)); continue; }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (xlo + i)) >= sz) { parent[(size_t) i] = -1; q.push_back(i); }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (xlo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (xlo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(xlo + v)) { sink = v; break; }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur_i = sink;
                    while (parent[(size_t) cur_i] >= 0) {
                        const int64_t prev = parent[(size_t) cur_i];
                        move_slot((int32_t) (xlo + prev), (int32_t) (xlo + cur_i));
                        cur_i = prev;
                    }
                    move_slot(src, (int32_t) (xlo + cur_i));
                }
            }
        }
        if (recall_.empty()) recall_.resize((size_t) n_layers_);
        std::vector<int32_t>& r = recall_[(size_t) l];
        for (int32_t e : before_e)
            if (e >= 0 && !hot[(size_t) e] && std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e);
        std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
        for (int64_t s = xlo + kept; s < xlo + cur; ++s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier ext keep sync: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
    }
}
}  // namespace basalt::core
