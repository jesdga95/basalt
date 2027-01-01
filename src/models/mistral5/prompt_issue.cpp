// src/models/mistral5/prompt_issue.cpp - PromptPath tier restore, token staging, expert transfer issue, and row planning.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/queued_copy.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/prompt_host.hpp"
#include "models/mistral5/prompt_cpu_plan.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include <bitset>

#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

bool PromptPath::restore_tier(cudaStream_t st, std::string& err, int64_t boundary, bool defer_peer) {
    if (!m_.experts()->release_copies(st, err)) return false;
    core::ExpertTier* tier = m_.tier();
    if (boundary >= 0) {
        if (!tier->reclaim_to(boundary, err)) return false;
        defer_peer = false;
    } else {
        // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
        bool no_room = false;
        if (!tier->reclaim(err, true, &no_room, defer_peer)) {
            if (!no_room) return false;
            basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
            err.clear();
        }
        if (!m_.vram_loan() && !tier->grow(/*live_fit=*/true)) {
            err = "cannot restore the expert tier copies after the prompt";
            return false;
        }
    }
    if (!m_.experts()->prompt_begin(st, err, boundary < 0, nullptr, /*drain_restore=*/!defer_peer)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

static void require_stage(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string("staging prompt experts: ") + cudaGetErrorString(rc));
}

void PromptPath::issue_initial(cudaStream_t st) {
    for (int l = 0; l < std::min(stage_ahead_, m_.geo().n_moe); ++l) issue(l, st);
    first_pending_ = false;
}

void PromptPath::issue(int l, cudaStream_t st) {
    if (l == 0 && !peer_ping_.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_peer_ping_ >= std::chrono::milliseconds(1500)) {
            std::string err;
            if (!ping_direct_peers(err)) throw std::runtime_error(err);
            last_peer_ping_ = now;
        }
    }
    const int b = l % banks_;
    require_stage(cudaStreamWaitEvent(copy_, done_[b], 0));
    const auto& peers = m_.tier()->peers();
    const auto& slots = ram_[(size_t) l];
    std::vector<char> on_card(peers.size(), 0);
    for (const Staged& x : slots)
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // Each peer without a direct link fills its part of the bounce buffer on its own stream.
    for (size_t card = 0; card < peers.size(); ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        core::OnDevice on_peer(peers[card]->device());
        require_stage(cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0));
        for (const Staged& x : slots) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        require_stage(cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]));
    }
    if (file_on_) read_files(l);   // they land while the RAM tier's go over the link
    // Fall back to the mapping when the file ring could not open.
    for (const Staged& x : slots) {
        if (!x.host || (file_on_ && x.file)) continue;
        uint8_t* to = stage_ptr(b, x.k);
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else if (const cudaError_t e = cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_); e != cudaSuccess) {
            pageable_copy_failed(e, on_card);
        }
    }
    // Time a complete RAM batch away from the initial staging overlap.
    const int timed = l == m_.geo().n_moe / 2 && l > 1 && pass_link_ev_[1] && peers.empty() && !file_on_ &&
                      batch_dst_.size() == slots.size() ? (int) slots.size() : 0;
    const bool begun = timed > 0 && cudaEventRecord(pass_link_ev_[0], copy_) == cudaSuccess;
    flush_copies(cudaMemcpyHostToDevice, copy_);   // overlap RAM copies with the peers' outgoing transfers
    if (begun) pass_link_timed_ = cudaEventRecord(pass_link_ev_[1], copy_) == cudaSuccess ? timed : 0;
    for (size_t card = 0; card < peers.size(); ++card) {
        if (!on_card[card]) continue;
        const bool direct = direct_of(card);
        if (!direct) require_stage(cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0));
        for (const Staged& x : slots) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(stage_ptr(b, x.k));
            batch_src_.push_back(direct ? x.peer : bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, copy_);
    }
    if (file_on_) {
        std::string err;
        if (!copy_files(l, st, err)) throw std::runtime_error(err);
    }
    require_stage(cudaEventRecord(copied_[b], copy_));
}

// A selected transfer uses the original slot and device address for every blob. Ranking only
// changes when its bytes travel. A nonempty expert that missed the early batch always follows.
void PromptPath::stage_selected(int l, const int32_t* bounds, bool retry) {
    const int b = l & 1;
    const auto& slots = ram_[(size_t) l];
    const size_t early = std::min(slots.size(), (size_t) prompt_ahead(l, selective_rows_));
    require_stage(cudaStreamWaitEvent(copy_, done_[b], 0));
    for (size_t i = bounds ? early : 0, end = bounds ? slots.size() : early; i < end; ++i) {
        const Staged& x = slots[i];
        if (bounds && bounds[x.expert] == bounds[x.expert + 1]) continue;
        if (bounds && assisted_ && (retry ? !host_->rejected[x.expert] : host_->selected[x.expert])) continue;
        batch_dst_.push_back(stage_ptr(b, x.k));
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
    // Record even for an empty prefix. The reader takes the current generation before
    // this event is recorded again for the layer's remaining transfers.
    require_stage(cudaEventRecord(copied_[b], copy_));
}

// A zero increment removes a whole expert from a grid. Both grids read the original
// sorted bounds, token indices and pair destinations, including across 96-row tiles.
static void split_plans(const int32_t* bounds, const std::bitset<512>& late, int32_t* ready, int32_t* pending) {
    ready[0] = pending[0] = 0;
    for (int e = 0; e < 512; ++e) {
        const int n = bounds[e + 1] - bounds[e];
        const int blocks = (n + mx::kBlockTokensW4 - 1) / mx::kBlockTokensW4;
        ready[e + 1] = ready[e] + (late[e] ? 0 : blocks);
        pending[e + 1] = pending[e] + (late[e] ? blocks : 0);
    }
}

int PromptPath::stage_active(int l, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    // The only chunk's token and position uploads precede this copy on st. Reuse their pinned
    // scratch until the host has consumed the 513 offsets. No additional device allocation.
    if (assisted_) {
        auto* h = host_->data;
        const size_t indices = (size_t) rows * 10 * sizeof(int32_t);
        require_stage(cudaMemcpyAsync(h->act, xq_lat_, (size_t) rows * PromptHost::kAct, cudaMemcpyDeviceToHost, st));
        require_stage(cudaMemcpyAsync(h->tokens, eb_.tok, indices, cudaMemcpyDeviceToHost, st));
        require_stage(cudaMemcpyAsync(h->dest, eb_.dst, indices, cudaMemcpyDeviceToHost, st));
    }
    require_stage(cudaMemcpyAsync(io_h_, eb_.bounds, (size_t) (g.n_expert + 1) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, st));
    require_stage(cudaStreamSynchronize(st));
    if (hold_ || rows != selective_rows_ || io_h_[0] || io_h_[g.n_expert] != rows * g.n_used ||
        !std::is_sorted(io_h_, io_h_ + g.n_expert + 1))
        throw std::runtime_error("invalid prompt routing bounds");
    const auto& slots = ram_[(size_t) l];
    std::bitset<512> late;
    for (size_t i = (size_t) prompt_ahead(l, rows); i < slots.size(); ++i) late.set(slots[i].expert);
    const int n = g.n_expert + 1;
    int32_t* ready = io_h_ + n;
    int32_t* second = ready + n;
    split_plans(io_h_, late, ready, second);
    if (assisted_) {
        host_->launch(rows, io_h_, late, slots, m_.tier()->fmt(l).down_sectors);
        if (host_->count) {
            // Retain the complete table for a possible partial or full retry.
            std::copy_n(second, n, second + n);
            prompt_cpu_omit(host_->selected, second);
        }
    }
    // Keep both block tables across the mixer. Only the scratch for hidden planes is shared.
    require_stage(cudaMemcpyAsync(eb_.split_plan, ready, 2 * n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    require_stage(cudaEventRecord(staged_, st));
    // The prefix event must precede either product even in layer zero. A complete
    // prefix needs no second event behind a transfer to the other bank.
    require_stage(cudaStreamWaitEvent(st, copied_[l & 1], 0));
    if ((size_t) prompt_ahead(l, rows) < slots.size()) stage_selected(l, io_h_);
    // A batch of CPU rows completes during the ordinary late transfers. Keep a place
    // for its results and possible retries ahead of next layer's unrelated traffic.
    if (!(assisted_ && host_->count) && l + 1 >= initial_prompt_layers(rows) && l + 1 < g.n_moe)
        stage_selected(l + 1, nullptr);
    pending_ = l;
    late_blocks_ = second[g.n_expert];
    return ready[g.n_expert];
}

// The odd bank already has the last target layer queued on copy_. The
// preceding even bank has no further readers once its last chunk finishes.
void PromptPath::refill_draft() {
    require_stage(cudaStreamWaitEvent(copy_, done_[0], 0));
    int i = 0;
    for (const uint8_t* src : refill_.host) {
        if (!src) continue;
        batch_dst_.push_back(draft_stage_ + i++ * PromptRefill::bytes);
        batch_src_.push_back(src);
        batch_len_.push_back(PromptRefill::bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
    refill_done_ = true;
}

void PromptPath::start(cudaStream_t st, int solo_rows, bool last) {
    first_pending_ = false;
    refill_done_ = false;
    refill_last_ = last && draft_stage_;
    assisted_ = false;
    selective_rows_ = 0;
    pending_ = -1;
    pass_rows_ = 0;
    if (!staging_ || routed_) return;
    timed_rows_ = 0;
    pass_timed_ = pass_ev_[1] && cudaEventRecord(pass_ev_[0], st) == cudaSuccess;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    if (banks_ == 2 && !core::current_device_unified_memory() && solo_rows > 0 && solo_rows <= rows_ && solo_rows <= kSelectiveRows && m_.slots() == 1 &&
        g.n_expert == 512 &&
        g.n_moe == 28 && g.n_used == 10 && rows_ * g.n_used >= 2 * (g.n_expert + 1) &&
        2 * kMaxChunk >= 3 * (g.n_expert + 1) && m_.stage_slot() == 3342336 && stage_n_ >= 256 &&
        !tier->frozen() && tier->peers().empty() && !tier->spill().experts &&
        std::all_of(ram_.begin(), ram_.end(), [](const auto& layer) {
            return std::all_of(layer.begin(), layer.end(), [](const Staged& x) { return x.batch; });
        })) {
        for (int l = 0; l < g.n_moe; ++l) {
            int rank[512] = {};
            for (int j = 0; j < 512; ++j) rank[tier->ranked(l, j)] = j;
            auto& layer = ram_[(size_t) l];
            std::sort(layer.begin(), layer.end(), [&](const Staged& a, const Staged& b) {
                return rank[a.expert] < rank[b.expert];
            });
        }
        selective_rows_ = solo_rows;
        const auto& pack = m_.pack().experts;
        if (!tier->sparse_down() && solo_rows <= PromptHost::kLimit && g.n_latent == PromptHost::kWidth && g.n_ff_exp == 4096 &&
            g.clamp == 16.f && 2 * kMaxChunk >= 4 * 513 &&
            std::all_of(pack.begin(), pack.end(), [](const ExpertLayer& e) {
                return e.blob_bytes == 3342336 && e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4;
            })) {
            if (!host_) {
                auto h = std::make_unique<PromptHost>();
                if (h->open(tier->pool(), g.clamp, st)) host_ = std::move(h);
            }
            assisted_ = host_ && host_->pool->active_workers() > 1;
        }
        require_stage(cudaEventRecord(done_[0], st));
        require_stage(cudaEventRecord(done_[1], st));
        for (int l = 0; l < initial_prompt_layers(solo_rows); ++l) stage_selected(l, nullptr);
        return;
    }
    for (int b = 0; b < banks_; ++b) require_stage(cudaEventRecord(done_[b], st));
    const int solo_ram_rows = m_.slots() == 1 && !tier->spill().experts && !joined_ && !draft_stage_ ? solo_rows : 0;
    const auto plan = prompt_transfers(banks_, !tier->peers().empty(), solo_ram_rows);
    stage_ahead_ = plan.ahead;
    first_pending_ = plan.at_router;
    if (first_pending_ && solo_rows > kSelectiveRows && m_.slots() == 1 && g.n_embd == 3072 && !m_.adapters()) {
        const auto first = std::find_if(g.blocks.begin(), g.blocks.end(), [](const Block& b) { return b.moe >= 0; });
        if (first != g.blocks.end() && first->kind == Kind::Sdsa) prepare_sdsa_route();
    }
    if (!first_pending_) issue_initial(st);
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (routed_) return experts_routed(l, w_->lat, ids, rows, out, st);
    if (selective_rows_) {
        if (pending_ != -1) throw std::runtime_error("an expert group is still pending");
        bk::moe_sort(ids, rows, g.n_used, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
        const int ready = stage_active(l, rows, st);
        run_group(l, rows, out, eb_.split_plan, ready, st);
        return;
    } else if (staging_) {
        require_stage(cudaStreamWaitEvent(st, copied_[l % banks_], 0));
    }
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, m_.tier()->fmt(l).sparse_down, m_.tier()->fmt(l).down_sectors);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess)
        timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        require_stage(cudaEventRecord(done_[l % banks_], st));
        if (l + stage_ahead_ < g.n_moe) issue(l + stage_ahead_, st);
        else if (refill_last_ && l + banks_ == g.n_moe) refill_draft();
    }
}

void PromptPath::run_group(int l, int rows, float* out, int32_t* plan, int blocks, cudaStream_t st) {
    if (!blocks) return;
    const Geometry& g = m_.geo();
    const size_t offset = (size_t) l * g.n_expert;
    ExpertBufs group = eb_;
    group.blk = plan;
    expert_products(g, group, reinterpret_cast<const unsigned long long*>(up_ptrs_ + offset),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + offset), xq_lat_, rows, nullptr, rows,
                    (int64_t) rows * g.n_used, out, st, m_.tier()->fmt(l).sparse_down, m_.tier()->fmt(l).down_sectors, nullptr, blocks);
}

void PromptPath::finish_experts(int l, int rows, float* out, cudaStream_t st) {
    if (routed_) return cpu_merge(out, st);
    if (!selective_rows_) return;
    if (l != pending_ || rows != selective_rows_) throw std::runtime_error("wrong pending expert group");
    const int n = m_.geo().n_expert + 1;
    const bool proposed = assisted_ && host_->count;
    if (proposed) host_->join();
    const bool collected = proposed && host_->rejected != host_->selected;
    if (proposed && host_->rejected.any()) {
        // Restore only rejected experts. The original group offsets remain unchanged.
        stage_selected(l, io_h_, true);
        auto* restored = io_h_ + 3 * n;
        prompt_cpu_omit(host_->selected & ~host_->rejected, restored);
        late_blocks_ = restored[n - 1];
        require_stage(cudaMemcpyAsync(eb_.split_plan + n, restored, n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        require_stage(cudaEventRecord(staged_, st));
    }
    if (collected) {
        // The bounds readback completed earlier uses of out. The live GPU groups write
        // disjoint rows. Publish the CPU rows before recording the final copy event.
        for (int i = 0; i < host_->count; ++i) {
            if (host_->rejected[host_->jobs[i].expert]) continue;
            batch_dst_.push_back(out + (size_t) host_->jobs[i].dest * PromptHost::kWidth);
            batch_src_.push_back(host_->data->result[i]);
            batch_len_.push_back(PromptHost::kWidth * sizeof(float));
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        require_stage(cudaEventRecord(copied_[l & 1], copy_));
    }
    if (proposed && l + 1 >= initial_prompt_layers(rows) && l + 1 < m_.geo().n_moe)
        stage_selected(l + 1, nullptr);
    // The next bounds readback on st finishes all result transfers before reuse.
    require_stage(cudaStreamWaitEvent(st, copied_[l & 1], 0));
    run_group(l, rows, out, eb_.split_plan + n, late_blocks_, st);
    require_stage(cudaEventRecord(done_[l & 1], st));
    pending_ = -1;
}

}  // namespace basalt::models::mistral5
