// src/models/xing41/session_batch.cpp - Xing4.1-Flash KV residency planning, elastic SharedKvPool, split handoff, and multi-slot decode_batch.
#include "models/xing41/model.hpp"
#include "models/xing41/session.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/forward.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <string>

namespace basalt::models::xing41 {
namespace {

constexpr uint64_t kModuleRoom = 1ull << 28;        // 256 MiB for CUDA modules still to load
constexpr int kScratchReserveMib = 256;             // base reserve beside forward footprint
constexpr uint64_t kWindowMargin = 64ull << 20;
constexpr uint64_t kSplitFetchReserve = 256ull << 20;
constexpr int kMtpExpertsSplit = 16;
constexpr int kAutoExpertExtra = 16;                // keep ~24 experts/layer in VRAM before pinning KV in --kv-resident auto
constexpr uint64_t kKvBackFreeMargin = 32ull << 20;

uint64_t layer_vram_kv_bytes(const Geometry& g, const CacheLayout& cl, int l, uint64_t context, uint64_t gran) {
    uint64_t bytes = core::kv_pages(cl.kv_layer_bytes(context), gran);
    if (g.is_full_indexer(l)) bytes += core::kv_pages(cl.idx_layer_bytes(context), gran);
    return bytes;
}

uint64_t card_kv_vram_bytes(const Geometry& g, const CacheLayout& cl, int l_begin, int l_end, uint64_t context,
                            const std::vector<uint8_t>& host_vmm, bool include_mtp, bool mtp_hv, uint64_t gran) {
    uint64_t total = 0;
    for (int l = l_begin; l < l_end; ++l) {
        if (l < (int) host_vmm.size() && host_vmm[(size_t) l]) continue;
        total += layer_vram_kv_bytes(g, cl, l, context, gran);
    }
    if (include_mtp && !mtp_hv) {
        total += core::kv_pages(cl.kv_layer_bytes(context), gran);
        total += core::kv_pages(cl.idx_layer_bytes(context), gran);
    }
    return total;
}

}  // namespace

// ---- XingModel: KV residency planning (--kv-resident host|auto) & SharedKvPool budgets ----

core::KvFloorShape XingModel::kv_floor_shape(int c, uint64_t gran) const {
    const auto layout = CacheLayout::from_geo(geo(), kv_fp8_);
    core::KvFloorShape shape;
    if (split()) shape.label = "CUDA" + std::to_string(card_device(c));
    shape.plan.slots = num_slots_;
    shape.plan.context = (int64_t) context_;
    shape.plan.conv = [this, layout, c, gran](int64_t pos) {
        return card_kv_vram_bytes(geo(), layout, layer_begin(c), layer_end(c), (uint64_t) pos, layer_host_vmm_,
                                  mtp_enabled() && c == head_card(), mtp_host_vmm_, gran);
    };
    return shape;
}

bool XingModel::plan_kv_residency(uint64_t context, std::string& err, const uint64_t* available) {
    const Geometry& g = geo();
    const CacheLayout cl = CacheLayout::from_geo(g, kv_fp8_);
    layer_host_vmm_.assign((size_t) g.n_layers, 0);
    mtp_host_vmm_ = false;
    kv_host_vmm_ = req_.kv_host_vmm;
    kv_host_vmm_auto_ = req_.kv_host_vmm && req_.kv_host_vmm_auto;

    if (req_.kv_host_vmm) {
        for (int c = 0; c < cards(); ++c) {
            const core::OnDevice here(card_device(c));
            if (core::vmm::host_granularity() == 0) {
                err = "--kv-resident " + std::string(req_.kv_host_vmm_auto ? "auto" : "host") +
                      " requires NVIDIA host NUMA VMM support on CUDA" + std::to_string(card_device(c));
                return false;
            }
        }
    }

    const int win_short = (int) std::min<uint64_t>(kShortPrefillChunk, std::max<uint64_t>(context, 1));
    const uint64_t short_win = xing41_window_bytes(pack_, context, win_short);
    const uint64_t vres = (uint64_t) std::max(req_.vram_reserve_mib, kScratchReserveMib) << 20;
    const uint64_t split_fetch = (split() && wide_windows_asked()) ? kSplitFetchReserve : 0;

    if (kv_host_vmm_ && !kv_host_vmm_auto_) {
        std::fill(layer_host_vmm_.begin(), layer_host_vmm_.end(), (uint8_t) 1);
        mtp_host_vmm_ = true;
    }

    int total_vram_layers = 0;
    int total_host_layers = 0;
    for (int c = 0; c < cards(); ++c) {
        const core::OnDevice here(card_device(c));
        const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 1;
        size_t fb = 0, tb = 0;
        const uint64_t free_b = available ? available[c] :
            (core::gpu_mem_info(&fb, &tb) == cudaSuccess ? (uint64_t) fb : 0);

        uint64_t min_copies = 0;
        uint64_t extra_experts = 0;
        for (int l = layer_begin(c); l < layer_end(c); ++l) {
            if (!has_experts(l)) continue;
            const uint64_t blob = pack_.experts[(size_t) l].blob_bytes;
            min_copies += (uint64_t) g.n_used * blob;
            const int avail_extra = std::max(0, std::min(kAutoExpertExtra, g.n_expert - g.n_used));
            extra_experts += (uint64_t) avail_extra * blob;
        }
        const uint64_t mtp_min =
            (mtp_enabled() && c == head_card()) ? (uint64_t) kMtpExpertsSplit * pack_.mtp.experts.blob_bytes : 0;
        const uint64_t non_kv_floor =
            min_copies + footprint_[c] + short_win + kWindowMargin + kModuleRoom + vres + split_fetch + mtp_min;

        if (kv_host_vmm_auto_) {
            const uint64_t protected_b = non_kv_floor + extra_experts;
            const uint64_t kv_avail = free_b > protected_b ? (free_b - protected_b) : 0;
            const uint64_t slot_factor = (uint64_t) std::min(num_slots_, 2);
            uint64_t used = 0;
            for (int l = layer_begin(c); l < layer_end(c); ++l) {
                const uint64_t need_l = slot_factor * layer_vram_kv_bytes(g, cl, l, context, gran);
                if (used + need_l <= kv_avail) {
                    layer_host_vmm_[(size_t) l] = 0;
                    used += need_l;
                } else {
                    layer_host_vmm_[(size_t) l] = 1;
                }
            }
            if (mtp_enabled() && c == head_card()) {
                const uint64_t mtp_kv = slot_factor * (core::kv_pages(cl.kv_layer_bytes(context), gran) +
                                                       core::kv_pages(cl.idx_layer_bytes(context), gran));
                mtp_host_vmm_ = (used + mtp_kv > kv_avail);
            }
        }

        for (int l = layer_begin(c); l < layer_end(c); ++l) {
            if (layer_host_vmm_[(size_t) l]) ++total_host_layers;
            else ++total_vram_layers;
        }

        const uint64_t one_conv = kv_floor_shape(c, gran).plan.conv((int64_t) context);
        cache_bytes_[c] = one_conv;

        uint64_t kv_budget = 0;
        if (one_conv > 0) {
            if (num_slots_ <= 1) {
                kv_budget = one_conv;
            } else {
                const uint64_t max_pool = free_b > non_kv_floor ? (free_b - non_kv_floor) : one_conv;
                kv_budget = std::max(one_conv, std::min((uint64_t) num_slots_ * one_conv, max_pool));
            }
        }
        kv_pool_[c].pool.set_budget(kv_budget);
    }

    if (kv_host_vmm_ && !planning_) {
        basalt::log::info("basalt xing41",
                          "KV residency (%s): %d/%d layers in host NUMA VMM, %d in VRAM%s (KV VRAM budget %.0f MiB)",
                          kv_host_vmm_auto_ ? "auto" : "host", total_host_layers, g.n_layers, total_vram_layers,
                          (mtp_enabled() ? (mtp_host_vmm_ ? ", MTP=host" : ", MTP=vram") : ""),
                          (double) (kv_pool_[0].pool.budget() + (cards() > 1 ? kv_pool_[1].pool.budget() : 0)) / 1048576.0);
    }
    return true;
}

// ---- XingModel: Split handoff helpers ----

bool XingModel::ensure_handoff_host(int tokens, std::string& err) {
    if (tokens <= handoff_cap_) return true;
    if (h_handoff_x_) { cudaFreeHost(h_handoff_x_); h_handoff_x_ = nullptr; }
    if (h_handoff_sel_) { cudaFreeHost(h_handoff_sel_); h_handoff_sel_ = nullptr; }
    handoff_cap_ = 0;

    const Geometry& g = geo();
    const size_t x_b = (size_t) tokens * (size_t) g.n_embd * sizeof(float);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_handoff_x_), x_b, cudaHostAllocDefault) != cudaSuccess) {
        err = "xing41 split: out of pinned host memory for activation handoff";
        return false;
    }
    if (!g.is_full_indexer(split_at())) {
        const size_t sel_b = (size_t) tokens * (size_t) g.idx_top_k * sizeof(int32_t);
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_handoff_sel_), sel_b, cudaHostAllocDefault) != cudaSuccess) {
            cudaFreeHost(h_handoff_x_);
            h_handoff_x_ = nullptr;
            err = "xing41 split: out of pinned host memory for IndexShare handoff";
            return false;
        }
    }
    handoff_cap_ = tokens;
    return true;
}

bool XingModel::wait_prior_split_handoff(std::string& err) {
    if (!handoff_read_armed_) return true;
    const core::OnDevice on0(card_dev_[0]);
    if (cudaStreamWaitEvent(stream_[0], handoff_read_ev_, 0) != cudaSuccess) {
        err = "xing41 split: wait for prior handoff read failed";
        return false;
    }
    handoff_read_armed_ = false;
    return true;
}

bool XingModel::transfer_split_handoff(int tokens, std::string& err) {
    XingForward* f0 = forward_[0].get();
    XingForward* f1 = forward_[1].get();
    if (!f0 || !f1) {
        err = "xing41 split: forward passes not initialized for handoff";
        return false;
    }
    const Geometry& g = geo();
    const bool need_sel = !g.is_full_indexer(split_at());
    const size_t x_bytes = (size_t) tokens * (size_t) g.n_embd * sizeof(float);
    const size_t sel_bytes = (size_t) tokens * (size_t) g.idx_top_k * sizeof(int32_t);
    const int dev0 = card_dev_[0];
    const int dev1 = card_dev_[1];
    const bool same_dev = (dev0 == dev1);
    const bool p2p = !same_dev && core::can_access_peer(dev0, dev1);

    if (same_dev || p2p) {
        {
            const core::OnDevice on0(dev0);
            if (cudaEventRecord(handoff_ev_, stream_[0]) != cudaSuccess) {
                err = "xing41 split: handoff event record failed";
                return false;
            }
        }
        {
            const core::OnDevice on1(dev1);
            if (cudaStreamWaitEvent(stream_[1], handoff_ev_, 0) != cudaSuccess) {
                err = "xing41 split: handoff event wait failed";
                return false;
            }
            cudaError_t ce1 = same_dev
                                  ? cudaMemcpyAsync(f1->hidden_dev(), f0->hidden_dev(), x_bytes,
                                                    cudaMemcpyDeviceToDevice, stream_[1])
                                  : cudaMemcpyPeerAsync(f1->hidden_dev(), dev1, f0->hidden_dev(), dev0, x_bytes,
                                                        stream_[1]);
            cudaError_t ce2 = cudaSuccess;
            if (ce1 == cudaSuccess && need_sel) {
                ce2 = same_dev ? cudaMemcpyAsync(f1->sel_idx_dev(), f0->sel_idx_dev(), sel_bytes,
                                                 cudaMemcpyDeviceToDevice, stream_[1])
                               : cudaMemcpyPeerAsync(f1->sel_idx_dev(), dev1, f0->sel_idx_dev(), dev0, sel_bytes,
                                                     stream_[1]);
            }
            if (ce1 != cudaSuccess || ce2 != cudaSuccess ||
                cudaEventRecord(handoff_read_ev_, stream_[1]) != cudaSuccess) {
                err = std::string("xing41 split: P2P handoff failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            handoff_read_armed_ = true;
        }
        return true;
    }

    if (!ensure_handoff_host(tokens, err)) return false;
    {
        const core::OnDevice on0(dev0);
        if (cudaMemcpyAsync(h_handoff_x_, f0->hidden_dev(), x_bytes, cudaMemcpyDeviceToHost, stream_[0]) !=
                cudaSuccess ||
            (need_sel && cudaMemcpyAsync(h_handoff_sel_, f0->sel_idx_dev(), sel_bytes, cudaMemcpyDeviceToHost,
                                         stream_[0]) != cudaSuccess) ||
            cudaEventRecord(handoff_ev_, stream_[0]) != cudaSuccess ||
            cudaEventSynchronize(handoff_ev_) != cudaSuccess) {
            err = "xing41 split: staged D2H handoff failed";
            return false;
        }
    }
    {
        const core::OnDevice on1(dev1);
        if (cudaMemcpyAsync(f1->hidden_dev(), h_handoff_x_, x_bytes, cudaMemcpyHostToDevice, stream_[1]) !=
                cudaSuccess ||
            (need_sel && cudaMemcpyAsync(f1->sel_idx_dev(), h_handoff_sel_, sel_bytes, cudaMemcpyHostToDevice,
                                         stream_[1]) != cudaSuccess) ||
            cudaEventRecord(handoff_read_ev_, stream_[1]) != cudaSuccess) {
            err = "xing41 split: staged H2D handoff failed";
            return false;
        }
        handoff_read_armed_ = true;
    }
    return true;
}

// ---- XingSession: Elastic SharedKvPool methods ----

model::Result XingSession::ensure_kv_backed(int64_t positions) {
    if (positions <= 0) return {};
    const int64_t need = std::min<int64_t>(positions, (int64_t) context_);
    bool already = true;
    for (int c = 0; c < cards_; ++c) {
        if (caches_[c].backed() < need) {
            already = false;
            break;
        }
    }
    if (already) return {};
    return kv_back(need);
}

model::Result XingSession::kv_back(int64_t positions) {
    if (positions <= 0) return {};
    if (positions > (int64_t) context_) {
        return {model::Status::Refused, "xing41: positions past context"};
    }

    int64_t prev_backed[2] = {caches_[0].backed(), cards_ > 1 ? caches_[1].backed() : 0};
    for (int c = 0; c < cards_; ++c) {
        const core::OnDevice here(card_dev_[c]);
        const uint64_t growth = caches_[c].growth(positions);
        const uint64_t held = model_.kv_pool(c).reservoir.free_bytes();
        const uint64_t grow = growth > held ? growth - held : 0;
        if (grow > 0) {
            size_t free_now = 0, total_now = 0;
            const uint64_t need_free = grow + kKvBackFreeMargin;
            if (core::gpu_mem_info(&free_now, &total_now) == cudaSuccess && (uint64_t) free_now < need_free) {
                if (core::ExpertTier* t = model_.tier(c)) {
                    if (model_.stream(c)) cudaStreamSynchronize(model_.stream(c));
                    if (t->partial_lend()) {
                        t->lend(need_free);
                    } else {
                        t->shrink();
                    }
                }
            }
        }
        bool refused = false;
        std::string err;
        if (!caches_[c].back(positions, model_.kv_pool(c), model_.stream(c), refused, err)) {
            const bool host_oom = caches_[c].host_out_of_memory();
            // Roll back any earlier card that grew during this call so all cards stay at identical backed positions.
            for (int p = 0; p < c; ++p) {
                const core::OnDevice prev_dev(card_dev_[p]);
                caches_[p].trim(prev_backed[p], model_.kv_pool(p));
            }
            if (refused) {
                model::Result res{model::Status::Refused, "xing41: " + err};
                res.host_pressure = host_oom;
                return res;
            }
            return {model::Status::Error, "xing41: " + err};
        }
    }
    return {};
}

void XingSession::kv_trim(int64_t positions) {
    const int64_t keep = std::max<int64_t>(0, positions);
    for (int c = 0; c < cards_; ++c) {
        const core::OnDevice here(card_dev_[c]);
        if (model_.stream(c)) cudaStreamSynchronize(model_.stream(c));
        caches_[c].trim(keep, model_.kv_pool(c));
    }
    if (keep == 0 || (mtp_state_.keep > 0 && mtp_state_.prev_pos0 + mtp_state_.keep > keep)) {
        if (keep > 0 && keep > mtp_state_.prev_pos0)
            mtp_state_.keep = (int) (keep - mtp_state_.prev_pos0);
        else
            mtp_state_.reset();
        draft_armed_ = false;
    }
    if (keep == 0) {
        last_logit_rows_ = 0;
    }
}

int XingSession::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (positions > (int64_t) context_) return 0;
    const auto* other = dynamic_cast<const XingSession*>(&freed);
    if (!other || &other->model_ != &model_) return -1;
    std::array<core::KvCardNeed, 2> card_needs{};
    for (int c = 0; c < cards_; ++c) {
        const core::SharedKvPool& shared = model_.kv_pool(c);
        const std::lock_guard<std::mutex> lk(shared.mu);
        card_needs[(size_t) c] = {caches_[c].growth(positions), shared.pool.free(), other->caches_[c].pool_held()};
    }
    return core::kv_pool_fits_after(card_needs.data(), (size_t) cards_);
}

std::string XingSession::kv_pool_line() const {
    uint64_t free_sum = 0;
    uint64_t budget_sum = 0;
    uint64_t backed_sum = 0;
    for (int c = 0; c < cards_; ++c) {
        const core::SharedKvPool& shared = model_.kv_pool(c);
        const std::lock_guard<std::mutex> lk(shared.mu);
        free_sum += shared.pool.free();
        budget_sum += shared.pool.budget();
        backed_sum += caches_[c].device_backing();
    }
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB",
                  (double) free_sum / 1048576.0, (double) budget_sum / 1048576.0, (double) backed_sum / 1048576.0);
    return line;
}

std::vector<XingSession::CardKv> XingSession::kv_by_card() const {
    std::vector<CardKv> out;
    out.reserve((size_t) cards_);
    for (int c = 0; c < cards_; ++c) {
        out.push_back({card_dev_[c], caches_[c].device_backing()});
    }
    return out;
}

uint64_t XingSession::kv_room_wanted(int64_t) {
    uint64_t want = 0;
    for (int c = 0; c < cards_; ++c) {
        core::ExpertTier* t = model_.tier(c);
        if (!t) continue;
        const core::OnDevice here(card_dev_[c]);
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
    }
    return want;
}

void XingSession::kv_room_take() {
    std::string e;
    for (int c = 0; c < cards_; ++c) {
        core::ExpertTier* t = model_.tier(c);
        if (!t || t->closed_wanted(0) == 0) continue;
        const core::OnDevice here(card_dev_[c]);
        cudaDeviceSynchronize();
        if (!t->reclaim(e)) basalt::log::warn("basalt xing41", "card %d VRAM expert tier stays closed: %s", c, e.c_str());
        t->grow();
    }
}

// ---- XingSession: Multi-slot continuous batching (decode_batch) ----

model::Result XingSession::decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) {
    if (n <= 0) return {model::Status::Refused, "xing41: empty decode_batch"};
    if (n == 1) return sessions[0]->decode_window(reqs[0]);
    if (n > kExpertRows) {
        return {model::Status::Refused, "xing41: decode_batch group exceeds " + std::to_string(kExpertRows)};
    }
    model_.set_active_batch_slots(n);

    XingSession* slots[kExpertRows]{};
    int want_rows[kExpertRows]{};
    int total_rows = 0;
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<XingSession*>(sessions[i]);
        if (!s || &s->model_ != &model_) {
            return {model::Status::Error, "xing41: decode_batch received foreign session"};
        }
        if (reqs[i].n_tokens <= 0 || reqs[i].pos < 0 ||
            (uint64_t) (reqs[i].pos + reqs[i].n_tokens) > context_) {
            return {model::Status::Refused, "xing41: decode_batch request range invalid"};
        }
        slots[i] = s;
        want_rows[i] = reqs[i].row_tokens ? reqs[i].n_tokens : 1;
        total_rows += reqs[i].n_tokens;
    }
    if (total_rows > kExpertRows) {
        return {model::Status::Refused, "xing41: decode_batch total rows (" + std::to_string(total_rows) +
                                            ") exceed " + std::to_string(kExpertRows)};
    }

    for (int i = 0; i < n; ++i) {
        if (model::Result backed = slots[i]->ensure_kv_backed(reqs[i].pos + reqs[i].n_tokens); !backed.ok()) {
            return backed;
        }
        if (reqs[i].pos == 0) {
            for (int c = 0; c < cards_; ++c) slots[i]->caches_[c].reset(stream(c));
        }
    }

    std::string err;
    for (int c = 0; c < cards_; ++c) {
        if (!forward(c, err)) return {model::Status::Error, err};
        if (core::ExpertTier* t = model_.tier(c)) t->begin_token(total_rows);
    }

    BatchSeg segs0[kExpertRows]{};
    int off = 0;
    for (int i = 0; i < n; ++i) {
        segs0[i].session = slots[i];
        segs0[i].caches = &slots[i]->caches_[0];
        segs0[i].mtp = &slots[i]->mtp_state_;
        segs0[i].tokens = reqs[i].tokens;
        segs0[i].row0 = off;
        segs0[i].n_tokens = reqs[i].n_tokens;
        segs0[i].pos0 = reqs[i].pos;
        segs0[i].want_rows = want_rows[i];
        off += reqs[i].n_tokens;
    }

    XingForward* f0 = forward(0, err);
    if (!f0) return {model::Status::Error, err};
    if (cards_ == 1) {
        if (!f0->run_batch(segs0, n, total_rows, /*want_logits=*/true, err)) {
            return {model::Status::Error, err};
        }
    } else {
        XingForward* f1 = forward(1, err);
        if (!f1) return {model::Status::Error, err};
        BatchSeg segs1[kExpertRows]{};
        for (int i = 0; i < n; ++i) {
            segs1[i] = segs0[i];
            segs1[i].caches = &slots[i]->caches_[1];
        }
        if (!model_.wait_prior_split_handoff(err)) return {model::Status::Error, err};
        if (!f0->run_batch(segs0, n, total_rows, /*want_logits=*/false, err)) return {model::Status::Error, err};
        if (!f1->prepare_split_batch_input(segs1, n, total_rows, err)) return {model::Status::Error, err};
        if (!model_.transfer_split_handoff(total_rows, err)) return {model::Status::Error, err};
        if (!f1->run_batch_from_hidden(segs1, n, total_rows, /*want_logits=*/true, err)) {
            return {model::Status::Error, err};
        }
    }

    // Launch all slots' sampling on the single head stream, then perform ONE host sync for the entire batch.
    for (int i = 0; i < n; ++i) {
        if (model::Result res = slots[i]->launch_sample(reqs[i], want_rows[i]); !res.ok()) return res;
    }
    {
        const core::OnDevice on_head(card_dev_[head_card_]);
        if (core::window_sync::host_sync(stream(head_card_)) != cudaSuccess) {
            return {model::Status::Error, "xing41: decode_batch pick sync failed"};
        }
    }
    for (int i = 0; i < n; ++i) {
        if (model::Result res = slots[i]->finish_sample(reqs[i], want_rows[i]); !res.ok()) return res;
    }
    return {};
}

}  // namespace basalt::models::xing41
