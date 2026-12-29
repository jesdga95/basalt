// src/models/mistral5/tp_decode_copies_state.hpp - Pure CUDA-free eligibility, asymmetric dual-card placement,
// per-layer dual-rank completion barrier, lifecycle, and reclaim state machine for TP=2 whole-layer decode copies.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

constexpr uint64_t kTpDecodeCopiesGuard = 384ull << 20;   // graph capture, lazy tail cache, and eager KV growth

struct TpDecodeCopiesConfig {
    bool automatic = false;
    bool mtp = false;
    int n_layers = 0;
    int n_moe = 0;
    int n_expert = 0;
    uint64_t blob_bytes = 0;
    bool uniform_blobs = false;
};

/// Whether TP=2 whole-layer decode copies may borrow spare VRAM above the tier floor.
inline bool tp_decode_copies_eligible(const TpDecodeCopiesConfig& c) {
    return c.automatic && c.mtp && c.n_moe > 0 && c.n_moe <= 63 && c.n_layers == c.n_moe + 1 &&
           c.n_expert > 0 && c.n_expert <= 512 && c.blob_bytes > 0 && c.blob_bytes % 256 == 0 && c.uniform_blobs;
}

/// Borrowable VRAM on one card above `free_floor + kTpDecodeCopiesGuard`; 0 when failed or slots are still closed.
inline uint64_t tp_decode_copies_room(uint64_t free_bytes, uint64_t free_floor, bool tier_failed,
                                      uint64_t closed_wanted) {
    if (tier_failed || closed_wanted > 0) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t keep = free_floor > kMax - kTpDecodeCopiesGuard ? kMax : free_floor + kTpDecodeCopiesGuard;
    return free_bytes > keep ? free_bytes - keep : 0;
}

enum class TpCopyQuery { Ready, Pending, Error };
enum class TpCopyAlloc { Ok, Oom, Error };

/// Whole-layer dual-card placement plan.
/// Priority order:
///   1. MTP draft layer (`n_moe`), so a B4-capped drafter upgrades back to full residency when VRAM allows.
///   2. Exposed GDP+MoE layers (`!is_sdsa_moe[l]`), lowest current GPU residency first.
///   3. Hidden SDSA+MoE layers (`is_sdsa_moe[l]`), lowest current GPU residency first.
/// A layer is reserved only if BOTH cards together can hold 100% of its missing pinned experts plus `pad`.
struct TpDecodePlan {
    static constexpr int kDelay = 8;

    struct Source {
        bool resident = false;
        const uint8_t* pinned = nullptr;
    };
    struct Copy {
        int layer = 0;
        int expert = 0;
        const uint8_t* src = nullptr;
        uint64_t offset = 0;
    };

    std::vector<Copy> copies[2];
    uint64_t size[2] = {0, 0};
    uint64_t reserved = 0;
    uint64_t ready = 0;
    uint64_t has_rank_mask[2] = {0, 0};
    int age = 0;

    bool due() { return age < kDelay && ++age == kDelay; }
    static bool has(uint64_t mask, int l) { return (unsigned) l < 64 && ((mask >> l) & 1ull) != 0; }

    template <class Locate>
    void build(int n_moe, int n_expert, uint64_t bytes, uint64_t pad, const uint64_t room[2],
               const double h2d_ms[2], const std::vector<uint8_t>& is_sdsa_moe, Locate locate) {
        if (n_moe <= 0 || n_moe > 63 || n_expert <= 0 || bytes == 0) return;

        // Gather current residency counts once so exposed/hidden groups sort by largest missing count first.
        std::vector<int> miss_cnt((size_t) n_moe, 0);
        for (int l = 0; l < n_moe; ++l)
            for (int e = 0; e < n_expert; ++e)
                if (!locate(l, e).resident) ++miss_cnt[(size_t) l];

        std::vector<int> order;
        order.reserve((size_t) n_moe + 1);
        order.push_back(n_moe);   // MTP first
        std::vector<int> gdp, sdsa;
        for (int l = 0; l < n_moe; ++l) {
            const bool is_sdsa = (size_t) l < is_sdsa_moe.size() && is_sdsa_moe[(size_t) l] != 0;
            (is_sdsa ? sdsa : gdp).push_back(l);
        }
        auto by_miss = [&](int a, int b) {
            return miss_cnt[(size_t) a] != miss_cnt[(size_t) b] ? miss_cnt[(size_t) a] > miss_cnt[(size_t) b] : a < b;
        };
        std::sort(gdp.begin(), gdp.end(), by_miss);
        std::sort(sdsa.begin(), sdsa.end(), by_miss);
        order.insert(order.end(), gdp.begin(), gdp.end());
        order.insert(order.end(), sdsa.begin(), sdsa.end());

        // Bias split slightly toward faster PCIe link while keeping decode compute balanced (30..70%) unless VRAM forces it.
        double frac0 = 0.5;
        if (h2d_ms[0] > 0.0 && h2d_ms[1] > 0.0) {
            const double r0 = 1.0 / h2d_ms[0], r1 = 1.0 / h2d_ms[1];
            frac0 = std::clamp(r0 / (r0 + r1), 0.30, 0.70);
        }

        std::vector<std::pair<int, const uint8_t*>> missing;
        missing.reserve((size_t) n_expert);
        for (const int l : order) {
            missing.clear();
            bool all_pinned = true;
            for (int e = 0; e < n_expert; ++e) {
                const Source src = locate(l, e);
                if (src.resident) continue;
                if (!src.pinned) {
                    all_pinned = false;
                    break;
                }
                missing.emplace_back(e, src.pinned);
            }
            if (!all_pinned || missing.empty()) continue;

            uint64_t cap[2] = {0, 0};
            for (int r = 0; r < 2; ++r) {
                const uint64_t left = room[r] > size[r] ? room[r] - size[r] : 0;
                cap[r] = left > pad ? (left - pad) / bytes : 0;
            }
            const size_t m = missing.size();
            if (cap[0] + cap[1] < m) continue;   // whole layer must fit; never partial-copy

            const size_t lo0 = m > cap[1] ? m - (size_t) cap[1] : 0;
            const size_t hi0 = std::min(m, (size_t) cap[0]);
            const size_t want0 = (size_t) std::llround((double) m * frac0);
            const size_t n0 = std::clamp(want0, lo0, hi0);
            const size_t n1 = m - n0;

            size_t k0 = 0, k1 = 0;
            uint64_t end0 = size[0], end1 = size[1];
            for (const auto& [e, src] : missing) {
                const int r = (k0 < n0 && (k1 >= n1 || k0 * n1 <= k1 * n0)) ? 0 : 1;
                if (r == 0) {
                    copies[0].push_back(Copy{l, e, src, end0});
                    end0 += bytes;
                    ++k0;
                } else {
                    copies[1].push_back(Copy{l, e, src, end1});
                    end1 += bytes;
                    ++k1;
                }
            }
            if (n0 > 0) {
                size[0] = end0 + pad;
                has_rank_mask[0] |= (1ull << l);
            }
            if (n1 > 0) {
                size[1] = end1 + pad;
                has_rank_mask[1] |= (1ull << l);
            }
            reserved |= (1ull << l);
        }
    }

    bool end_layer(int r, size_t sent) const {
        const auto& cs = copies[r & 1];
        return sent && sent <= cs.size() && (sent == cs.size() || cs[sent].layer != cs[sent - 1].layer);
    }
};

/// Dual-rank lifecycle state machine for TP=2 whole-layer decode copies.
/// Each rank streams asynchronously on its own low-priority copy stream; a layer publishes ONLY after
/// BOTH ranks finish all of their copies for that layer.
class TpDecodeCopiesState {
    TpDecodePlan plan_;
    int n_moe_ = 0;
    int n_expert_ = 0;
    std::vector<uint8_t> is_sdsa_moe_;
    std::vector<const uint8_t*> table_ptr_;
    std::vector<int8_t> table_rank_;   // -1 = absent, 0/1 = owning rank
    uint8_t* data_[2] = {nullptr, nullptr};
    uint64_t bytes_ = 0;
    uint64_t pad_ = 0;
    size_t sent_[2] = {0, 0};
    bool inflight_[2] = {false, false};
    int inflight_layer_[2] = {-1, -1};
    uint64_t layer_done_[2] = {0, 0};
    int64_t ready_count_[2] = {0, 0};
    uint64_t epoch_ = 0;

    static int batch_limit(double h2d_ms) {
        if (h2d_ms > 0.0) return std::clamp((int) (5.0 / h2d_ms), 4, 32);
        return 16;
    }

    template <class Ops>
    bool start(Ops& ops, std::string& err) {
        ops.settle_tier();
        if (ops.tier_failed() || ops.closed_wanted() > 0) return true;
        uint64_t free_b[2] = {0, 0};
        if (!ops.query_free_vram(free_b)) {
            err = "cannot query memory for tensor-mode decode copies";
            return false;
        }
        const uint64_t floor = ops.free_floor();
        const uint64_t room[2] = {
            tp_decode_copies_room(free_b[0], floor, false, 0),
            tp_decode_copies_room(free_b[1], floor, false, 0),
        };
        if (room[0] == 0 && room[1] == 0) return true;

        const double h2d_ms[2] = {ops.h2d_ms_per_blob(0), ops.h2d_ms_per_blob(1)};
        TpDecodePlan next;
        next.build(n_moe_, n_expert_, bytes_, pad_, room, h2d_ms, is_sdsa_moe_,
                   [&](int l, int e) { return ops.locate(l, e); });
        if (next.reserved == 0) return true;
        if (!ops.ensure_streams(err)) return false;

        uint8_t* ptrs[2] = {nullptr, nullptr};
        const TpCopyAlloc rc = ops.alloc_buffers(next.size, ptrs);
        if (rc == TpCopyAlloc::Oom) return true;
        if (rc != TpCopyAlloc::Ok) {
            err = "cannot allocate tensor-mode decode copies";
            return false;
        }
        data_[0] = ptrs[0];
        data_[1] = ptrs[1];
        const size_t total = (size_t) (n_moe_ + 1) * (size_t) n_expert_;
        table_ptr_.assign(total, nullptr);
        table_rank_.assign(total, -1);
        sent_[0] = sent_[1] = 0;
        inflight_[0] = inflight_[1] = false;
        inflight_layer_[0] = inflight_layer_[1] = -1;
        layer_done_[0] = layer_done_[1] = 0;
        ready_count_[0] = ready_count_[1] = 0;
        plan_ = std::move(next);
        ops.log_started(plan_.copies[0].size(), plan_.copies[1].size(), plan_.size[0], plan_.size[1], plan_.reserved);
        return true;
    }

public:
    void enable(int n_moe, int n_expert, uint64_t blob_bytes, uint64_t pad, std::vector<uint8_t> is_sdsa_moe) {
        n_moe_ = n_moe;
        n_expert_ = n_expert;
        bytes_ = blob_bytes;
        pad_ = pad;
        is_sdsa_moe_ = std::move(is_sdsa_moe);
    }

    bool enabled() const { return bytes_ != 0; }
    bool active() const { return data_[0] != nullptr || data_[1] != nullptr; }
    uint8_t* data(int r) const { return data_[r & 1]; }
    uint64_t size(int r = -1) const { return r < 0 ? plan_.size[0] + plan_.size[1] : plan_.size[r & 1]; }
    int64_t ready_experts(int r) const { return ready_count_[r & 1]; }
    uint64_t epoch() const { return epoch_; }
    int age() const { return plan_.age; }
    uint64_t reserved() const { return plan_.reserved; }
    uint64_t ready() const { return plan_.ready; }
    bool held(int l) const { return TpDecodePlan::has(plan_.reserved, l); }
    bool ready_layer(int l) const { return TpDecodePlan::has(plan_.ready, l); }
    bool inflight(int r) const { return inflight_[r & 1]; }
    size_t sent(int r) const { return sent_[r & 1]; }

    void new_request() {
        if (!active()) plan_.age = 0;
    }
    void rearm() {
        if (!active() && plan_.age >= TpDecodePlan::kDelay) plan_.age = 0;
    }

    const uint8_t* get(int l, int e, int& rank_out) const {
        if (!TpDecodePlan::has(plan_.ready, l)) return nullptr;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        const int8_t r = table_rank_[idx];
        if (r < 0) return nullptr;
        rank_out = r;
        return table_ptr_[idx];
    }

    /// Polls in-flight copy streams and publishes any layer complete on BOTH ranks.
    /// Returns the bitmask of newly published layers in `newly_ready`.
    template <class Ops>
    bool advance(Ops& ops, uint64_t& newly_ready, std::string& err) {
        newly_ready = 0;
        if (!bytes_) return true;
        if (!active()) {
            if (plan_.due() && !start(ops, err)) return false;
            return true;
        }
        if (plan_.reserved == plan_.ready) return true;
        for (int r = 0; r < 2; ++r) {
            if (!inflight_[r]) continue;
            const TpCopyQuery rc = ops.query_copy_stream(r);
            if (rc == TpCopyQuery::Pending) continue;
            if (rc != TpCopyQuery::Ready) {
                err = "tensor-mode decode copy stream failed on rank " + std::to_string(r);
                return false;
            }
            inflight_[r] = false;
            if (inflight_layer_[r] >= 0) {
                layer_done_[r] |= (1ull << inflight_layer_[r]);
                inflight_layer_[r] = -1;
            }
        }
        for (int l = 0; l <= n_moe_; ++l) {
            const uint64_t bit = 1ull << l;
            if ((plan_.reserved & bit) == 0 || (plan_.ready & bit) != 0) continue;
            const bool done0 = (plan_.has_rank_mask[0] & bit) == 0 || (layer_done_[0] & bit) != 0;
            const bool done1 = (plan_.has_rank_mask[1] & bit) == 0 || (layer_done_[1] & bit) != 0;
            if (!done0 || !done1) continue;
            plan_.ready |= bit;
            newly_ready |= bit;
            for (int r = 0; r < 2; ++r)
                for (const auto& c : plan_.copies[r])
                    if (c.layer == l) ++ready_count_[r];
        }
        if (newly_ready != 0) ++epoch_;
        return true;
    }

    /// Submits up to one link-scaled batch per idle rank behind the target window launch.
    /// Each rank stops at a layer boundary so layers publish as soon as both cards finish that layer.
    template <class Ops>
    bool submit(Ops& ops, std::string& err) {
        if (!active() || plan_.reserved == plan_.ready) return true;
        bool go[2] = {false, false};
        for (int r = 0; r < 2; ++r) go[r] = !inflight_[r] && sent_[r] < plan_.copies[r].size();
        if (!go[0] && !go[1]) return true;

        std::string e[2];
        bool ok[2] = {true, true};
        auto submit_rank = [&](int r) {
            if (!go[r]) return;
            const int lim = batch_limit(ops.h2d_ms_per_blob(r));
            const auto& cs = plan_.copies[r];
            for (int i = 0; i < lim && sent_[r] < cs.size(); ++i) {
                const auto& c = cs[sent_[r]++];
                uint8_t* dst = data_[r] + c.offset;
                if (!ops.copy_expert_async(r, dst, c.src, bytes_)) {
                    e[r] = "cannot stage a tensor-mode decode expert";
                    ok[r] = false;
                    return;
                }
                const size_t idx = (size_t) c.layer * (size_t) n_expert_ + (size_t) c.expert;
                table_ptr_[idx] = dst;
                table_rank_[idx] = (int8_t) r;
                if (plan_.end_layer(r, sent_[r])) {
                    if (pad_ > 0 && !ops.zero_pad_async(r, dst + bytes_, pad_)) {
                        e[r] = "cannot pad tensor-mode decode copies";
                        ok[r] = false;
                        return;
                    }
                    inflight_layer_[r] = c.layer;
                    break;
                }
            }
            inflight_[r] = true;
        };
        ops.run_pair(submit_rank);
        if (!ok[0] || !ok[1]) {
            err = ok[0] ? e[1] : e[0];
            return false;
        }
        return true;
    }

    /// Synchronizes both devices, frees copy buffers, resets plan, and outputs the mask of layers to rebuild.
    template <class Ops>
    bool release(Ops& ops, uint64_t& released_mask, std::string& err) {
        released_mask = 0;
        if (!active() && plan_.ready == 0 && plan_.reserved == 0) return true;
        released_mask = plan_.reserved | plan_.ready;
        uint8_t* ptrs[2] = {data_[0], data_[1]};
        if (!ops.sync_and_free(ptrs)) {
            err = "cannot release tensor-mode decode copies";
            return false;
        }
        data_[0] = data_[1] = nullptr;
        table_ptr_.clear();
        table_rank_.clear();
        plan_ = {};
        sent_[0] = sent_[1] = 0;
        inflight_[0] = inflight_[1] = false;
        inflight_layer_[0] = inflight_layer_[1] = -1;
        layer_done_[0] = layer_done_[1] = 0;
        ready_count_[0] = ready_count_[1] = 0;
        ++epoch_;
        return true;
    }
};

}  // namespace basalt::models::mistral5
