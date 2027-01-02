// src/models/mistral5/prompt_issue.cpp - PromptPath tier restore, token staging, expert transfer issue, and row planning.
#include "models/mistral5/prompt.hpp"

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

#include <vector>

namespace basalt::models::mistral5 {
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
    if (!m_.experts()->prompt_begin(st, err, /*drain_restore=*/!defer_peer)) return false;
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

// Copies in turn `l` of the staging: a layer's experts off the card, or a group of them (group()).
bool PromptPath::issue(int l, int rows, cudaStream_t st, std::string& err) {
    if (l == 0 && !peer_ping_.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_peer_ping_ >= std::chrono::milliseconds(1500)) {
            if (!ping_direct_peers(err)) return false;
            last_peer_ping_ = now;
        }
    }
    const int b = l % banks_;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        const core::OnDevice there(m_.tier()->peers()[card]->device());   // back on the main card also when a copy is refused
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    if (file_on_) read_files(l);   // they land while the RAM tier's go over the link
    const bool locked = group_ > 0 && locked_h_;
    if (locked && !through_locked(l, err)) return false;
    for (Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else if (locked && !x.file) {
            // (through_locked() queued it)
        } else if (!x.file || !file_on_) {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            if (const cudaError_t e = cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
                e != cudaSuccess) {
                (void) cudaGetLastError();
                batch_dst_.clear();
                batch_src_.clear();
                batch_len_.clear();
                // A bounced peer's outgoing copies are not yet ordered behind the main device's copy stream.
                const auto join = [](cudaStream_t stream) {
                    if (cudaStreamSynchronize(stream) == cudaSuccess) return true;
                    (void) cudaGetLastError();
                    return cudaDeviceSynchronize() == cudaSuccess;
                };
                const core::OnDevice on_main(m_.device());
                bool drained = on_main.ok() && join(copy_);
                for (size_t card = 0; drained && card < n_cards; ++card) {
                    if (!on_card[card] || direct_of(card)) continue;
                    const core::OnDevice there(m_.tier()->peers()[card]->device());
                    drained = there.ok() && join(bounce_.st[card]);
                }
                if (!drained) {
                    // Cleanup cannot release staging or lender homes while a copy may still use them.
                    platform::arm_hard_exit_deadline(1, core::kEndEngineDeadlineMs);
                    try {
                        basalt::log::error("basalt mistral5", "cannot drain prompt transfers after a pageable expert copy failed: %s",
                                           core::cuda_error_text(e).c_str());
                        core::end_engine(1);
                    } catch (...) {
                        platform::hard_exit(1);
                    }
                }
                require_queued(e, "pageable expert weights");
            }
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (banks_ == 2 && group_ == 0 && l == 0 && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
        cudaStreamWaitEvent(copy_, done_[1], 0);
        for (Staged& x : ram_[1]) {
            if (batch_dst_.size() >= (size_t) stage_n_) break;
            if (x.ready || !x.batch) continue;
            queue(1, x);
            x.ready = true;
        }
    }
    // One layer's copies are timed for routed_pays(), past the first two, whose copies share a batch. The wait for its half is over by then.
    const int timed = l == m_.geo().n_moe / 2 && l > 1 && pass_link_ev_[1] && n_cards == 0 && !file_on_ && batch_dst_.size() == ram_[(size_t) l].size()
                          ? (int) batch_dst_.size() : 0;
    const bool begun = timed > 0 && cudaEventRecord(pass_link_ev_[0], copy_) == cudaSuccess;
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (begun) pass_link_timed_ = cudaEventRecord(pass_link_ev_[1], copy_) == cudaSuccess ? timed : 0;
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card]) continue;
        if (direct_of(card)) {   // one hop: the second card's memory into the staging, on the main card's copy stream
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    if (file_on_ && !copy_files(l, st, err)) return false;
    cudaEventRecord(copied_[b], copy_);
    return true;
}

void PromptPath::start(cudaStream_t st) {
    first_pending_ = staging_ && m_.geo().n_moe > 0 && !routed_;
    pass_rows_ = 0;
    if (staging_ && routed_) {   // the first layer's experts have the blocks before its choices to arrive
        cudaEventRecord(free_ev_[0], st);
        copy_ahead(0);
    }
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
    timed_rows_ = 0;
    pass_timed_ = pass_ev_[1] && cudaEventRecord(pass_ev_[0], st) == cudaSuccess;
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

}  // namespace basalt::models::mistral5
