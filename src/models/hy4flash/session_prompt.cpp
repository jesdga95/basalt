// src/models/hy4flash/session_prompt.cpp - Session prompt path: open and release, chunks, images, embeddings, and the turn report.
#include "models/hy4flash/session_internal.hpp"
#include "basalt/core/cuda_error.hpp"

namespace basalt::models::hy4flash {

// A prompt of `total` rows and the row buffers of a chunk (up to kMaxChunk rows). A short prompt (below kRingRows: an agent
// turn's new messages) keeps the card's expert slots, which its experts are staged from card to card, and makes its buffers
// beside them: first in what the tier left free, then in the slots beside the base arena (shrink: the base keeps its
// experts). A long prompt routes to every expert anyway: the tier lends all its slots for the chunk buffers and the ring.
// With a split the second card opens with the first's row count (forced_rows): the chunk must run on both cards whole.
bool Session::open_prompt(int total, std::string& err, int forced_rows, int max_rows) {
    const double to = now_ms();
    struct L2 { double t; ~L2() { basalt::log::info("basalt hy4flash", "open_prompt %.0f ms", now_ms() - t); } } l2{to};
    // Decode promotions must land before prompt staging calls tier_->locate(): until then, an evicted VRAM home
    // holds neither its device slot nor its RAM slot and falls through to file reads.
    if (tier_) {
        tier_->settle();
        if (tier_->tier_failed()) {
            err = "the VRAM expert tier could not be restored safely";
            return false;
        }
    }
    if (big_.rows) {
        use(big_);
        return true;
    }
    const int floor_R = forced_rows;   // the row count this card must take, or 0: choose one
    cudaStreamSynchronize(stream_);
    n_peer_rows_ = n_cpu_rows_ = n_stage_dev_ = n_stage_bus_ = n_stage_peer_ = n_cpu_exp_ = 0;
    t_cpu_run_ms_ = 0;
    n_stage_file_ = 0;
    t_file_ms_ = 0;
    t_cpu_wait_ms_ = t_peer_wait_ms_ = t_gpu_wait_ms_ = 0;
    t_pre_ms_ = t_moe_ms_ = t_build_ms_ = t_issue_ms_ = t_att_ms_ = t_ffn_ms_ = 0;
    t_eng_ms_ = 0;
    t_eng_read_ms_ = t_eng_norm_ms_ = 0;
    t_ring_ms_ = 0;
    // A paging driver (WDDM) grants every allocation and runs what the card cannot hold from system RAM over the bus, so there
    // each try below is weighed against the free memory first; on the others the allocation itself answers.
    const bool paging = basalt::platform::gpu_memory_pages();
    auto fits = [&](int R, bool with_ring = false, bool last = false) {
        uint64_t need = 0;
        if (paging && !last) {
            Bufs probe;
            std::string pe;
            make_bufs(probe, R, pe, &need);
            if (with_ring) need += expert_ring_bytes(ring_target_cap(R));
        }
        return vram_fits(need, last);
    };
    if (tier_ && total < kRingRows) {
        int want = floor_R ? floor_R : std::max(kMaxWindow, std::min(total, kShortChunk));
        if (!floor_R && max_rows > 0) want = std::min(want, max_rows);
        std::string e;
        // Try the full short chunk first (free VRAM, then spare slots beside the base arena). With partial_lend()
        // available, fall through to a small bounded lend instead of halving R into tiny chunks that re-stream
        // the RAM experts many times over PCIe.
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) tier_->shrink();
            if (fits(want) && make_bufs(big_, want, e)) {
                use(big_);
                lent_ = false;
                return true;
            }
        }
        if (!tier_->partial_lend()) {
            for (int R = floor_R ? want : want / 2; R >= (floor_R ? want : std::min(want, 2 * kMaxWindow)); R /= 2)
                if (fits(R) && make_bufs(big_, R, e)) {
                    use(big_);
                    lent_ = false;
                    return true;
                }
        }
    }
    lent_ = true;
    const bool all_stq = all_card_layers_exl3();
    int want = kMaxWindow;
    if (total < kRingRows) {
        want = std::max(kMaxWindow, total);
    } else {
        // 32k chunks at up to 128k tokens; above that the attention inside a chunk is the cost, and above
        // 262,144 per slot a ~15k-row chunk faults in the NVFP4 moe-down launch (8k there).
        // STQ/EXL3 layers do not use the NVFP4 moe-down launch, so keep the 16k/32k ladder even when
        // --max-context exceeds 262,144 (bounded partial-lend below falls back cleanly when VRAM is tight).
        const int cap = (!all_stq && m_.context() > 262144) ? 8192 : (total > 131072 && !all_stq ? 16384 : kMaxChunk);
        if (all_stq) {
            want = std::min(total, cap);
        } else {
            while (want < total && want < cap) want *= 2;
            want = std::min(want, cap);
        }
    }
    if (floor_R) want = floor_R;   // with a split: the chunk runs on both cards whole, so this card takes the other's size
    else if (max_rows > 0) want = std::min(want, max_rows);
    // When every expert is already on the main card and the prompt reads them zero-copy (MMQ without read-past padding,
    // or STQ which never uses the uniform-stride ring), keep the expert tier intact and skip the ring: zero D2D copies,
    // zero lending, and zero post-prompt restore.
    if (tier_ && tier_->all_on_main() && (all_layers_zero_copy() || all_stq)) {
        for (int R = want; R >= (floor_R ? want : std::min(want, 8192)); R /= 2) {
            std::string e;
            if (fits(R) && make_bufs(big_, R, e)) {
                use(big_);
                lent_ = false;
                return true;
            }
        }
    }
    const bool ringed = total >= kRingRows && tier_ && !ring_ && !all_stq;
    const int rcap = ringed ? ring_target_cap(want) : 0;
    // a bounded lend: the tier gives up only the slots the chunk's buffers and the ring need, and the rest keep their experts
    // (the ring stages those card to card, and the first turn after the prompt finds them); all of them when that is not enough
    if (tier_ && tier_->partial_lend()) {
        Bufs probe;
        uint64_t need = 0;
        std::string e;
        make_bufs(probe, want, e, &need);
        if (ringed) need += expert_ring_bytes(rcap);
        if (m_.kv_host_vmm() && backed_ > 0)
            need += std::min<uint64_t>((uint64_t) backed_ * (uint64_t) sparse_row_bytes(), 128ull << 20) + (64ull << 20);
        const auto lend = [&](uint64_t bytes) {
            if (paging && tier_->free_floor() < core::kPagedRuntimeFloor)
                bytes += core::kPagedRuntimeFloor - tier_->free_floor();
            return tier_->lend(bytes, /*scratch=*/false, 0, 0, /*allow_homes=*/true);
        };
        const auto open = [&](uint64_t bytes) {
            return lend(bytes) && fits(want, ringed) && make_bufs(big_, want, e);
        };
        if (open(need) || open(need + kExpertLendSegment)) {
            if (!ringed || ring_open(rcap, false) ||
                (lend(expert_ring_bytes(rcap) + kExpertLendSegment) && ring_open(rcap, false))) {
                use(big_);
                return true;
            }
            big_.release();
        }
    }
    if (tier_) tier_->lend_all();
    // Prefer a large ringed chunk (>= 8192 rows) over an unringed larger chunk, without shrinking to tiny chunks
    // whose repeated ring copies cost more than per-layer staging.
    const int min_ring_chunk = std::max(floor_R ? floor_R : kRingRows, 8192);
    if (ringed && want >= min_ring_chunk) {
        for (int R = want; R >= min_ring_chunk; R /= 2) {
            std::string e;
            if (!fits(R, /*with_ring=*/true) || !make_bufs(big_, R, e)) continue;
            if (ring_open(ring_target_cap(R), false)) {
                use(big_);
                return true;
            }
            big_.release();
        }
    }
    // Nothing is left to lend: the narrowest chunk is tried whatever the card has free. A split's second card refuses the first's
    // rows instead, and open_prompt_both halves them for both.
    auto next_R = [&](int R) -> int {
        if (all_stq && !floor_R && R > 16384) {
            const int down = ((R - 1) / 4096) * 4096;
            return std::max(16384, down);
        }
        return R / 2;
    };
    for (int R = want; R >= (floor_R ? floor_R : kMaxWindow); R = next_R(R)) {
        if (!fits(R, /*with_ring=*/false, ctxp::last_chunk(R, kMaxWindow, floor_R > 0))) {
            err = "no free device memory for " + std::to_string(R) + " rows";
            continue;
        }
        if (make_bufs(big_, R, err)) {
            use(big_);
            if (paging && R < want)
                basalt::log::info("basalt hy4flash", "prompt chunks of %d rows: the card has no room for %d", R, want);
            if (ringed && !ring_open(ring_target_cap(R), true))
                basalt::log::info("basalt hy4flash", "cannot open the expert ring (%.1f GB): the prompt stages its experts per layer",
                                  (double) expert_ring_bytes(ring_target_cap(R)) / 1e9);
            return true;
        }
    }
    if (tier_) {
        std::string e;
        if (!tier_->reclaim(e) && tier_->tier_failed()) err = e;
        tier_->grow();
    }
    lent_ = false;
    return false;
}

// The prompt's buffers go back; the tier takes its slots again, with the experts they held (most recently used first), so
// the turn's first tokens find the card as the last turn left it rather than refilling it a promotion at a time.
bool Session::open_prompt_both(int total, std::string& err) {
    const bool was_open = big_.rows > 0;
    if (!split_) {
        set_card(0);
        if (!open_prompt(total, err)) return false;
        if (!was_open) prompt_opened_for_ = total;
        open_stq_peers(rows_);   // the second card's STQ prefill workers beside the chunk
        return true;
    }
    // Open the tighter card first (smallest free VRAM + lendable tier bytes) so it picks a chunk width the other
    // card can match on the first pass; if the second card still cannot fit that width, release and halve down to
    // kMaxWindow so both cards agree on a chunk that fits both.
    uint64_t avail[2] = {0, 0};
    for (int c = 0; c < 2; ++c) {
        set_card(c);
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) avail[c] += free_b;
        if (tier_)
            for (const auto& sc : tier_->slots_by_card()) avail[c] += (uint64_t) sc.bytes;
    }
    const int first = avail[1] < avail[0] ? 1 : 0;
    const int second = 1 - first;
    int cap = 0;
    for (;;) {
        set_card(first);
        if (!open_prompt(total, err, /*forced_rows=*/0, cap)) {
            set_card(0);
            return false;
        }
        const int chosen = rows_;
        set_card(second);
        std::string e2;
        const bool ok = open_prompt(total, e2, chosen);
        set_card(0);
        if (ok) {
            if (!was_open) prompt_opened_for_ = total;
            return true;
        }
        release_prompt();   // closes what either card opened
        if (chosen <= kMaxWindow) {
            err = e2.empty() ? ("card " + std::to_string(second) + " cannot take the " + std::to_string(chosen) +
                                "-row chunk: the split is unbalanced")
                             : e2;
            return false;
        }
        cap = std::max(kMaxWindow, chosen / 2);
    }
}

// The second card that computes tier layer `tl`'s peer experts in --gpu-mode peer, or null without one.
StqPeerPrefill* Session::stq_peer_for(int tl) const {
    if (split_ || stq_peers_.empty() || !tier_) return nullptr;
    if (tl < 0 || tl >= tier_n_c_) return nullptr;
    const int idx = tier_->peer_card_index(tl);
    if (idx < 0 || (size_t) idx >= stq_peers_.size()) return nullptr;
    return stq_peers_[(size_t) idx].get();
}

// The second card's STQ prefill workers (a chunk of 64 rows or more, no split): each holds the peer card's buffers
// for one layer's routed experts -- the chunk's activations, the dequant and output rings, and the fused plan's
// staging. A peer that cannot be opened (no VRAM beside its reserve, an older card) is left to the main card.
void Session::open_stq_peers(int rows) {
    if (!m_.has_stq_layers() || split_ || rows < 64 || !tier_ || !tier_->peer() || !stq_peers_.empty()) return;
    uint64_t max_blob = 0;
    for (const ExpertLayer& e : m_.pack().experts) {
        if (!e.present || !layer_is_exl3(e)) continue;
        for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
    }
    stq_peers_.resize(tier_->peers().size());
    for (size_t c = 0; c < tier_->peers().size(); ++c) {
        StqPeerPrefill::Dims dims;
        dims.main_device = m_.card_device(0);
        dims.peer_device = tier_->peers()[c]->device();
        dims.n_embd = g_.n_latent;
        dims.n_ff = g_.n_ff_exp;
        dims.max_tokens = rows;
        dims.max_rows = (int64_t) rows * g_.n_used;
        dims.max_blob_bytes = max_blob;
        dims.peer_reserve_bytes = tier_->peer_reserve_bytes(c);
        dims.tune = !m_.flags().reproducible;
        dims.reduce_on_peer = (stq_out_ != nullptr);
        dims.n_used = g_.n_used;
        dims.pair1_only = m_.all_stq_pair1();
        auto sp = std::make_unique<StqPeerPrefill>();
        std::string pe;
        if (!sp->open(dims, pe)) {
            basalt::log::warn("basalt hy4flash",
                              "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                              dims.peer_device, pe.c_str());
            continue;
        }
        stq_peers_[c] = std::move(sp);
    }
}

void Session::close_stq_peers() {
    for (auto& p : stq_peers_)
        if (p) p->close();
    stq_peers_.clear();
}

void Session::release_prompt() {
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        set_card(c);
        release_prompt_card();
    }
    set_card(0);
    prompt_opened_for_ = 0;
}

bool Session::begin_prompt(int64_t pos, int total, std::string& err) {
    turn_report();
    if (tier_) tier_->forget_use();
    if (split_ && cs_[1].tier) { set_card(1); tier_->forget_use(); set_card(0); }
    const int64_t need = ctxp::prompt_kv_need(pos, total, m_.context());
    return need <= backed_ || ensure_positions(need, err);
}

static void return_prompt_slots(core::ExpertTier& tier, bool lent) {
    std::string err;
    if (lent && !tier.reclaim(err, /*restore=*/true)) {
        if (tier.tier_failed()) {
            basalt::log::error("basalt hy4flash", "%s", err.c_str());
            return;
        }
        basalt::log::warn("basalt hy4flash", "the expert tier stays small: %s", err.c_str());
    }
    tier.grow();   // the slots beside the base arena, if a short prompt took them
}

void Session::release_prompt_card() {
    if (!big_.rows) return;
    ring_join();
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    if (copy_) cudaStreamSynchronize(copy_);
    if (stq_dq_stream_) cudaStreamSynchronize(stq_dq_stream_);
    cudaStreamSynchronize(stream_);
    close_stq_peers();   // the peer's row copies and its worker thread end before the buffers they write
    basalt::log::info("basalt hy4flash", "prompt time: %.0f ms queued ahead of the MoE (attention, dense), "
                      "%.0f ms in the MoE (%.0f ms sorting the pairs, %.0f ms issuing the launches), "
                      "%.0f ms in the Engram's host step (%.0f ms waiting for rows, %.0f ms normalizing); "
                      "host time in attention() %.0f ms, in ffn() %.0f ms, issuing the ring copies %.0f ms; "
                      "expert rows on the second card %lld, on the CPU %lld",
                      t_pre_ms_, t_moe_ms_, t_build_ms_, t_issue_ms_, t_eng_ms_, t_eng_read_ms_, t_eng_norm_ms_,
                      t_att_ms_, t_ffn_ms_, t_ring_ms_.load(), (long long) n_peer_rows_, (long long) n_cpu_rows_);
    basalt::log::info("basalt hy4flash", "prompt experts: staged from the card %lld, from RAM over the bus %lld, from the second card %lld, on the CPU %lld (its thread %.0f ms, waited for %.0f ms), second card's share waited for %.0f ms, the stream after the launches %.0f ms",
                      (long long) n_stage_dev_, (long long) n_stage_bus_, (long long) n_stage_peer_, (long long) n_cpu_exp_, t_cpu_run_ms_.load(), t_cpu_wait_ms_, t_peer_wait_ms_, t_gpu_wait_ms_);
    if (n_stage_file_ > 0)
        basalt::log::info("basalt hy4flash", "prompt experts read from the pack: %lld, waited for %.0f ms", (long long) n_stage_file_.load(), t_file_ms_.load());
    use(sc_->dec);
    ring_close();
    release_kv_stage();
    big_.release();
    if (tier_) return_prompt_slots(*tier_, lent_);
    lent_ = false;
}

void Session::end_prompt() {
    const core::OnDevice on(m_.device());
    release_prompt();
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    const core::OnDevice on(m_.device());
    std::string err;
    struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
    if (!ensure_slot_active(err)) return {model::Status::Error, "hy4flash: " + err};
    lossy_ = nullptr;                       // prompts route as the model does: a decode window's lossy flags end with it
    if (split_) cs_[1].lossy = nullptr;     // ... on both cards, or card 1's layers would keep routing lossy
    dfly_.invalidate();   // DFLY HOOK
    // A continuation can exceed the length announced at the start. Return borrowed homes before growing KV.
    if (big_.rows && r.pos + r.n_tokens > backed_ && tier_ && tier_->main_card_homes() > 0 && !tier_->homes_whole())
        release_prompt();
    const int total = ctxp::prompt_total_rows(r.total_tokens, r.n_tokens);
    if (ctxp::prompt_needs_reopen(big_.rows, prompt_opened_for_, total, kMaxChunk)) release_prompt();
    if (!big_.rows && !begin_prompt(r.pos, total, err))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + err, grow_host_pressure_};
    if (!open_prompt_both(total, err)) return {model::Status::Error, "hy4flash: " + err};
    if (tier_) { turn_h0_ = tier_->hits(); turn_l0_ = tier_->lookups(); }
    const int chunk = m_.diag_rows() > 0 ? std::min(rows_, m_.diag_rows()) : rows_;
    struct NextDrain {
        Session* s;
        ~NextDrain() {
            s->drain_next_engram();
            s->next_chunk_pos0_ = 0;
            s->next_chunk_R_ = 0;
            s->next_chunk_toks_ = nullptr;
        }
    } next_drain{this};
    struct LiveGuard {
        const std::function<void(int)>*& live;
        int& t0;
        int& n;
        ~LiveGuard() { live = nullptr; t0 = 0; n = 0; }
    } live_guard{prefill_live_, prefill_t0_, prefill_n_};
    prefill_live_ = r.live ? &r.live : nullptr;
    for (int t0 = 0; t0 < r.n_tokens; t0 += chunk) {
        if (r.stop && r.stop()) break;
        const int n = std::min(chunk, r.n_tokens - t0);
        prefill_t0_ = t0;
        prefill_n_ = n;
        if (t0 + chunk < r.n_tokens) {
            next_chunk_pos0_ = r.pos + t0 + chunk;
            next_chunk_R_ = std::min(chunk, r.n_tokens - (t0 + chunk));
            next_chunk_toks_ = r.tokens + t0 + chunk;
        } else {
            next_chunk_pos0_ = 0;
            next_chunk_R_ = 0;
            next_chunk_toks_ = nullptr;
        }
        if (!run_rows(r.tokens + t0, n, r.pos + t0, 0, err)) {
            if (split_) { cudaStreamSynchronize(cs_[0].stream); cudaStreamSynchronize(cs_[1].stream); }   // the prompt ends here: leave no part running
            return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + err, grow_host_pressure_};
        }
        core::progress_beat();
        if (r.progress) {
            // a split: hand_off already synced card 0's part, and card 1 runs one chunk behind by design - waiting
            // for it here would stop the pipeline, and this call only reports how far the read has got
            if (!split_) {
                if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
                    return {model::Status::Error,
                            core::cuda_error_message("hy4flash", "the prompt failed before reporting progress", e)};
            }
            r.progress(t0 + n);
        }
    }
    if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
        return {model::Status::Error, core::cuda_error_message("hy4flash", "the prompt failed at the final sync", e)};
    cells_valid_ = (int64_t) hist_.size();
    if (!r.more) {
        release_prompt();
        if (tier_ && tier_->tier_failed()) return {model::Status::Error, "hy4flash: failed to restore the VRAM expert tier"};
    }
    return {};
}

// ---- [vision] images (vision.hpp, vision_encoder.hpp) ------------------------------------------------------------------
// The Engram of an image row: llama.cpp's hy-v4-flash treats an embedding position as a token that cannot be hashed, so its own
// contribution is masked (valid 0) and, to the rows after it, it is a padded history entry. The history therefore holds -1 for
// an image row, which engram_ids reads as "no n-gram" on both counts.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    const core::OnDevice on(m_.device());
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "hy4flash: started without --vision"};
    vision::Image img;
    ImagePlan plan;
    std::string err;
    if (!vision::decode_image(data, bytes, img, err) || !plan_image(img.w, img.h, plan, err)) return {model::Status::Error, "hy4flash: " + err};
    // the encoder's region goes where a short prompt's buffers go (open_prompt): in what the tier left free, then in the
    // slots beside the base arena, then in the fewest base slots that make room for it (a bounded lend), and only then in
    // the room of every slot the tier lends; images_done gives them back with their experts
    for (int step = 0; enc.needs_region(plan); ++step) {
        if (enc.reserve(plan, err)) break;
        if (!tier_ || step == 2) return {model::Status::Error, "hy4flash: " + err};
        cudaStreamSynchronize(stream_);
        if (step == 0) tier_->shrink();
        else {
            if (!tier_->partial_lend() || !tier_->lend(enc.region_bytes(plan), false, 0, 0, /*allow_homes=*/true))
                tier_->lend_all();
            vis_lent_ = true;
        }
        vis_shrunk_ = true;
    }
    if (!enc.encode(img, plan, rows, n_rows, grid, err)) return {model::Status::Error, "hy4flash: " + err};
    if (n_rows <= 0 || rows.size() != (size_t) n_rows * (size_t) g_.n_embd)
        return {model::Status::Error, "hy4flash: the projector's rows are not the model's width"};
    return {};
}

void Session::images_done() {
    const core::OnDevice on(m_.device());
    m_.encoder().release();
    if (!vis_shrunk_) return;
    return_prompt_slots(*tier_, vis_lent_);
    vis_lent_ = vis_shrunk_ = false;
}

// The rows of a picture block (newline rows included) at positions pos..: chunks of the row pass with the rows as the embeddings.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                          const model::PrefillCallbacks& cb) {
    const core::OnDevice on(m_.device());
    if (pos < 0 || n_rows <= 0 || rows == nullptr || grid.nx <= 0 || grid.ny <= 0 || (int64_t) grid.nx * grid.ny != n_rows)
        return {model::Status::Error, "hy4flash: an image block needs its grid"};
    struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
    lossy_ = nullptr;                       // a row pass routes as the model does, like a prompt
    if (split_) cs_[1].lossy = nullptr;
    dfly_.invalidate();   // DFLY HOOK
    sync_rope(pos);
    img_start_ = rope_.next();
    img_nx_ = grid.nx;
    std::string err;
    if (!ensure_slot_active(err)) return {model::Status::Error, "hy4flash: " + err};
    if (big_.rows && pos + n_rows > backed_ && tier_ && tier_->main_card_homes() > 0 && !tier_->homes_whole())
        release_prompt();
    const int total = ctxp::prompt_total_rows(cb.total_tokens, n_rows);
    if (!big_.rows && !begin_prompt(pos, total, err))
        return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + err, grow_host_pressure_};
    if (!open_prompt_both(total, err)) return {model::Status::Error, "hy4flash: " + err};
    const std::vector<int32_t> dead((size_t) std::min(rows_, n_rows), -1);
    for (int at = 0; at < n_rows; at += rows_) {
        const int n = std::min(rows_, n_rows - at);
        emb_rows_ = rows + (size_t) at * (size_t) g_.n_embd;
        img_j_ = at;
        const bool ok = run_rows(dead.data(), n, pos + at, 0, err);
        emb_rows_ = nullptr;
        core::progress_beat();
        if (!ok && grow_failed_) return {model::Status::Refused, "hy4flash: " + err, grow_host_pressure_};
        if (!ok) return {model::Status::Error, "hy4flash: " + err};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "hy4flash: the image rows failed"};
    cells_valid_ = pos + n_rows;
    return {};
}

}  // namespace basalt::models::hy4flash
