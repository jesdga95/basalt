// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/vision_tp2_plan.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/mistral5/decode_copies_state.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/kv_stage_plan.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/prompt_pass.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::mistral5 {

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass

struct LiveTick {
    const model::PrefillCallbacks* callbacks;
    int rows;
};

void CUDART_CB report_live(void* arg) {
    const auto& tick = *static_cast<const LiveTick*>(arg);
    tick.callbacks->live(tick.rows);
}
}

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err,
                           const model::PrefillCallbacks& callbacks, int progress_base, const model::PrefillRequest* request,
                           const model::PrefillImageSpan* images, int n_images, const model::PrefillTextSpan* text, int64_t kv_end) {
    const int E = g_.n_embd;
    const bool grouped = images && n_images > 0;
    const bool tail = !grouped && rows <= chunk_from();
    if (!grouped && !windows && !tail && !prompt_->begin(stream_, rows, windows, err, tokens && !embeds, 0, kv_end > 0 ? kv_end : pos0 + rows)) return false;
    if (windows || tail) {
        prompt_->windows_ran();
        if (prompt_->began() && m_.tier()->ext_lent_bytes() > 0 && !prompt_end(err)) return false;
        // Pair only complete, unscored text windows. The caller enables
        // adaptive copies for a short solo read or a short resumed suffix.
        // Other prompts and all smaller tails keep their original shapes.
        const bool full = request && request->adaptive_copies && tokens && !embeds &&
                          w_.R == kSoloRows && rows >= kSoloRows && pos0 + kSoloRows <= 262144;
        rows = full ? kSoloRows : std::min(kRows, rows);
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int offered = rows;
    const int R = prompt_->chunk_rows();
    // A grouped pass already owns one stream per picture or text span, even when a picture is narrower than R.
    int S = n_images + (text ? 1 : 0);
    if (!grouped) {
        if (prompt_->routed()) rows = std::min(rows, R);   // a chunk at a time: nothing is copied in for more than one
        else if (m_.slots() == 1) rows = prompt_->pass_rows(rows);
        // A window-sized tail uses the window kernels.
        const int fits = pass_chunks(rows, R, prompt_->pass_cap(), prompt_->tail_stream_rows(), kRows);
        S = m_.slots() == 1 ? fits : whole_rest(rows, R, fits, chunk_from());
        rows = std::min(rows, S * R);
    }
    // The caller has backed this whole text request. On a fresh, private
    // read, only positions through this pass can be read or written by the
    // mixer and drafter. Reuse the unfilled tail for another pass's streams.
    // The final pass and its checkpoint captures keep their usual boundaries.
    const int owned = S;
    const int64_t streams = (int64_t) R * kStreams * E * sizeof(float);
    const int64_t bytes = streams + (int64_t) 2 * R * sizeof(int32_t);
    const bool fresh = !prompt_->routed() && request && !request->pos && tokens && !embeds && offered == request->n_tokens - pos0 &&
        g_.n_embd == 3072 && m_.context() == (1 << 20) && m_.slots() == 1 && w_.R == kSoloRows &&
        m_.experts()->off_card() && m_.tier() && m_.tier()->peers().empty() && !m_.tier()->spill().experts &&
        segs_.empty() && !shared_end_ && !win_rows_ && kv_layers_.empty() && cells_ && !caches_.empty() &&
        caches_.front().cs == cs_ &&
        owned == prompt_->pass_cap();
    const int64_t offset = fresh ? prompt_tail_offset(R, S, rows, pos0, request->n_tokens, backed_, cs_, bytes) : 0;
    if (offset) {
        S *= 2;
        rows *= 2;
    }
    // Decode scratch is idle after settle() during a solo staged prompt. No
    // outstanding window and no subsequent step may share that scratch.
    model::PrefillCheckpoint* cp = request && g_.gdp.heads * (1 + g_.gdp.n) % 4 == 0
                                       ? request->captures : nullptr;
    const PromptCapture view = cp ? prompt_capture(cp->pos, request->pos + request->n_tokens, pos0, rows,
                                                   R, g_.gdp.conv - 1, kRows) : PromptCapture{};
    // The first 16 rows of the idle input record hold both convolution
    // histories. The other 16 rows hold the earlier recurrent state.
    const int64_t hist = (int64_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols();
    const int64_t plane = (int64_t) g_.gdp_layers() * kRows * g_.gdp.conv_cols();
    model::PrefillCheckpoint* extra = view.chunk >= 0 && cp && cp->earlier && cp->earlier->pos < cp->pos &&
        m_.slots() == 1 && 2 * hist <= plane && (int64_t) gs_floats_ <= plane ? cp->earlier : nullptr;
    const PromptCapture prior = extra ? prompt_capture(extra->pos, request->pos + request->n_tokens, pos0, rows,
                                                       R, g_.gdp.conv - 1, kRows) : PromptCapture{};
    // The single-session index and logits buffer is idle during a staged
    // pass. MTP history only builds keys. All snapshots leave the device
    // before the next window can consume this scratch.
    model::PrefillCheckpoint* near = extra && cp->nearby && extra->pos < cp->nearby->pos &&
        cp->nearby->pos < cp->pos && w_.R == kSoloRows && w_.scores &&
        w_.score_cap >= (int64_t) gs_floats_ + hist ? cp->nearby : nullptr;
    const PromptCapture nearby = near ? prompt_capture(near->pos, request->pos + request->n_tokens, pos0, rows,
                                                       R, g_.gdp.conv - 1, kRows) : PromptCapture{};
    // The second free plane in window scratch is independent of the three late checkpoints.
    // It is usable only during a complete solo staged pass, and may not exist at shorter contexts.
    const int64_t plane_floats = (int64_t) gs_floats_ + hist;
    // A separate document end uses the main view for its nearest point,
    // leaving the first score plane unused. The second stays independent.
    model::PrefillCheckpoint* middle = extra && prior.chunk >= 0 && cp->interior &&
        (!cp->nearby || near) && cp->interior->pos < extra->pos && w_.R == kSoloRows && w_.scores &&
        w_.score_cap >= 2 * plane_floats ? cp->interior : nullptr;
    const PromptCapture interior = middle ? prompt_capture(middle->pos, request->pos + request->n_tokens, pos0, rows,
                                                           R, g_.gdp.conv - 1, kRows) : PromptCapture{};
    const auto cuts = [&](int s) {
        return SnapshotRows{prior.rows_in(s), view.rows_in(s), nearby.rows_in(s), interior.rows_in(s)};
    };
    Work& w = prompt_->work();
    struct RestoreChunk {
        PromptPath* path;
        ~RestoreChunk() { path->use(0); }
    } restore{prompt_};
    const auto select = [&](int s) {
        if (s < owned) return prompt_->use(s);
        uint8_t* base = cells_ + offset + (s - owned) * bytes;
        w.streams = reinterpret_cast<float*>(base);
        w.io = reinterpret_cast<int32_t*>(base + streams);
    };
    const auto text_stream = [&](int s) { return text && s == 1; };
    const auto image_index = [&](int s) { return text && s > 1 ? s - 1 : s; };
    const auto n_of = [&](int s) {
        return grouped ? (text_stream(s) ? text->n_tokens : images[image_index(s)].n_rows)
                       : std::min(R, rows - s * R);
    };
    const auto at = [&](int s) {
        return grouped ? (text_stream(s) ? text->pos : images[image_index(s)].pos) : pos0 + (int64_t) s * R;
    };
    const auto tokens_of = [&](int s) -> const int32_t* {
        if (grouped) return text_stream(s) ? text->tokens : nullptr;
        return tokens ? tokens + (size_t) s * R : nullptr;
    };
    try {
        for (int s = 0; s < S; ++s) {
            select(s);
            prompt_->stage(tokens_of(s), n_of(s), at(s), stream_);
            const float* source = grouped ? (text_stream(s) ? nullptr : images[image_index(s)].rows)
                                          : embeds ? embeds + (size_t) s * R * E : nullptr;
            if (source) {
                if (cudaMemcpyAsync(w.hn, source, (size_t) n_of(s) * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    throw std::runtime_error("cannot copy the picture's rows");
                replicate_streams(w.hn, n_of(s), E, w.streams, stream_);
            } else {
                embed_streams(m_.embedding(), w.io, n_of(s), E, w.streams, stream_);
            }
        }
        // The pinned offset scratch is safe after the stream's sole token
        // upload. A short restored suffix needs it for only its new rows.
        const bool suffix = request && request->resumed_text && pos0 == request->pos && rows == request->n_tokens &&
                            selective_suffix(pos0, rows, request->total_tokens);
        const bool single_text = S == 1 && tokens && !embeds && (pos0 + rows <= PromptPath::kMaxChunk || suffix);
        const bool last = request && tokens && !embeds &&
            PromptRefill::final_pass(rows, pos0 + rows - request->pos, request->n_tokens, request->total_tokens,
                                     request->more, request->rows_after, request->next_n, chunk_from());
        prompt_->start(stream_, single_text ? rows : 0, last);
        // The next block starts after every chunk of the previous block. Count it once,
        // when the stream gets there, rather than when the host enqueues the work.
        const size_t blocks = m_.blocks().size();
        std::vector<LiveTick> ticks(callbacks.live ? blocks : 0);
        struct Drain {
            cudaStream_t stream;
            bool queued = false;
            ~Drain() { if (queued) cudaStreamSynchronize(stream); }
        } drain{stream_};   // the callbacks borrow ticks, including on an error path
        const auto progress = [&](size_t bi) {
            if (ticks.empty() || !bi || bi % kStopEvery) return;
            ticks[bi] = {&callbacks, progress_base + (int) ((int64_t) rows * bi / blocks)};
            if (cudaLaunchHostFunc(stream_, report_live, &ticks[bi]) != cudaSuccess)
                throw std::runtime_error("cannot enqueue prompt progress");
            drain.queued = true;
        };
        if (!grouped) prompt_->set_kv_pass(pos0 + rows);
        if (S == 1) {
            prompt_->set_kv_chunk(pos0 + rows);
            body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, 0, pos0 + rows, cuts(0), progress);
        }
        bool stopped = false;
        for (int bi = 0; S > 1 && bi < (int) m_.blocks().size(); ++bi) {
            progress(bi);
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % (offset ? kStopEvery / 2 : kStopEvery) == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            for (int s = 0; s < S; ++s) {
                select(s);
                prompt_->hold(s + 1 < S);
                if (grouped) prompt_->set_kv_pass(at(s) + n_of(s));
                prompt_->set_kv_chunk(at(s) + n_of(s));
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, 0, at(s) + n_of(s), cuts(s));
            }
        }
        prompt_->hold(false);
        if (stopped) {   // the next layers' copies may still be on their way to the staging: close the path
            prompt_->use(0);
            rows = 0;
            return prompt_end(err);
        }
        for (int s = 0; s < S; ++s) {
            select(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens_of(s);
            if (S > 1) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            if (!m_.mtp()) continue;
            // Each saved suffix will supply its own first token on restore.
            const auto tap = [&](int cut, float* dst) {
                return cut == 0 || cudaMemcpyAsync(dst, w.hn + (size_t) (cut - 1) * E, (size_t) E * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
            };
            if (!tap(view.rows_in(s), tap_) || !tap(prior.rows_in(s), tap_ + E) ||
                !tap(nearby.rows_in(s), tap_ + 2 * E) || !tap(interior.rows_in(s), tap_ + 3 * E)) {
                err = "copying a document checkpoint row";
                return false;
            }
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        if (offset && cudaMemsetAsync(cells_ + offset, 0, (size_t) owned * bytes, stream_) != cudaSuccess) {
            err = "clearing the prompt streams";
            return false;
        }
        if (stopped) {
            rows = 0;
            if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                err = "draining a cancelled prompt pass";
                return false;
            }
            return true;
        }
    } catch (const std::exception& e) {
        // A failed launch can unwind before the side stream records or joins its event.
        (void) cudaStreamSynchronize(side_);
        prompt_->drain_host();
        prompt_->hold(false);
        err = e.what();
        std::string rest;   // the path closes: nothing of this read is left for a next one
        (void) prompt_end(rest);
        return false;
    }
    if (view.chunk >= 0) state_view(cp->view, gs_win_, rec_in_, tap_);
    if (prior.chunk >= 0) state_view(extra->view, rec_conv_, rec_in_ + hist, tap_ + E);
    if (nearby.chunk >= 0) state_view(near->view, w_.scores, w_.scores + gs_floats_, tap_ + 2 * E);
    if (interior.chunk >= 0)
        state_view(middle->view, w_.scores + plane_floats, w_.scores + plane_floats + gs_floats_, tap_ + 3 * E);
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err, bool defer_peer) {
    return m_.tp2() ? tp_prompt_->end(err) : prompt_->end(stream_, err, defer_peer);
}

int Session::prefill_alone_rows() const {
    return m_.slots() > 1 && !m_.tp2() ? prompt_->pass_rows() : prefill_window_rows();   // (the tensor pair has a path of its own)
}

int Session::prefill_alone_min_rows() const { return prefill_alone_rows() > kGridRows ? PromptPath::kTailRides + 1 : 0; }

// Keep the prompt path stable across placement changes. Chunks and windows round differently.
int Session::chunk_from() const {
    return prompt_chunk_from(
        m_.tp2() && !m_.flags().reproducible && m_.tp_experts() && m_.tp_experts()->all_on_card(),
        m_.prompt_peer_windows(), kRows);
}

// The bytes the expert copies a lend closed need to open again, or that PromptPath::begin() lacks for its work
// buffers and contiguous staging, before a read that runs as chunks: the server's idle conversations leave VRAM for
// them first (pool_yield_read). 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (m_.tp2()) return 0;   // the tensor pair's prompt borrows from its expert store as it begins
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t avail = decode_copies_available_vram(free_b, m_.experts()->copy_bytes(), m_.idle_kept_bytes(this));
    return std::max(m_.tier()->closed_wanted(avail), prompt_->room_shortfall(tokens, avail));
}

uint64_t PromptPath::room_shortfall(int64_t tokens, uint64_t free_bytes, uint64_t kv_grow_bytes) const {
    if (began_ || m_.vram_loan() || tokens <= 0) return 0;
    core::ExpertTier* const tier = m_.tier();
    if (!tier) return 0;
    const Geometry& g = m_.geo();
    const int want = (int) std::min<int64_t>(
        kHomeChunk, (std::max<int64_t>(tokens, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    const uint64_t own = work_bytes(want) + kMargin;
    // Slots beside homes count as free below, so their experts count as off the card: the homes alone stay for sure.
    int most = tier->partial_lend() ? 0 : tier->most_off_without_ext(g.n_moe);
    for (int l = 0; l < g.n_moe && tier->partial_lend(); ++l) {
        int off = 0;
        for (int e = 0; e < g.n_expert; ++e) off += tier->locate(l, e).dev == nullptr;
        most = std::max(most, off);
    }
    const uint64_t staging = 2ull * (uint64_t) most * m_.stage_slot();
    const uint64_t floor = tier->free_floor();
    const uint64_t lent_b = tier->lent_bytes();
    const uint64_t free_total = free_bytes + lent_b;
    const uint64_t free_above = free_total > floor ? free_total - floor : 0;
    const auto borrowable = prompt_borrowable_bytes(tier->frozen(), tier->main_card_homes() == 0, tier->partial_lend(),
                                                    tier->mapped_ext(), tier->mapped_base());
    const bool direct = std::any_of(direct_.begin(), direct_.end(), [](char d) { return d != 0; });
    return prompt_room_shortfall(own, staging, kStageRoom, free_above, floor, borrowable.ext_bytes, borrowable.arena_bytes,
                                 kv_grow_bytes, direct, 0);
}

// A full single-user part, with a safe chunk tail even on a narrow plan.
// Leave shorter tails and explicit reproducibility on the usual split path.
bool Session::prefill_checkpoint(int64_t pos, int64_t end) const {
    return document_checkpoints() && g_.gdp.conv > 1 && g_.gdp.conv - 1 <= kRows &&
           g_.gdp.heads * (1 + g_.gdp.n) % 4 == 0 &&
           end >= 4096 && end <= 49152 && end % 4096 > chunk_from() && pos < end &&
           pos >= end - 128 && pos % 4096 >= g_.gdp.conv - 1;
}

// A prompt piece: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a short tail in
// windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    cells_valid_ = std::min(cells_valid_, r.pos);
    keep_restored(r.pos);
    if (m_.tp2()) {
        if (!prefill_tp2(r, err)) return {model::Status::Error, "mistral5: " + err};
        return {};
    }
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r.stop ? &r.stop : nullptr;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    if (!m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_))
        return {model::Status::Error, "mistral5: the draft vocabulary update failed"};
    int done = 0;
    prompt_->judge_routed();
    const bool alone = m_.slots() == 1 && !r.yield && !r.chunk_rows && !r.beside && !r.between && !r.others && !r.n_images;
    bool windows = prompt_windows(r.n_tokens, r.pos, alone, m_.experts()->has_draft_copies(),
                                  m_.experts()->priority_ready());
    // A stream of medium reads used to discard the outstanding plan on every miss.
    // Publish finished rows before begin_window and enqueue the next group only
    // after the prompt window launches and reserves its inputs.
    // A bounded suffix on a restored session can keep its published tables too.
    const bool resumed = alone && r.adaptive_copies && r.pos >= 1024 && r.pos + r.n_tokens <= 262144 &&
                         r.n_tokens <= 832 && m_.experts()->has_draft_copies();
    // Longer suffixes can reuse the tables only after all four priority layers are published.
    // In-flight plans retain the 400 or 576 row limit imposed by filling_limit().
    if (resumed && m_.experts()->priority_ready()) windows = true;
    const bool progress_plan = alone && r.adaptive_copies && r.n_tokens >= 128 &&
                               (r.pos + r.n_tokens <= 1024 || (resumed && r.n_tokens <= 576)) &&
                               r.n_tokens <= m_.experts()->filling_limit();
    // A repetitive restored tail can reuse the same transfer plan as an
    // initial repetitive text. Never change a window with a plan in flight.
    const bool repeat_tail = resumed && r.resumed_text && segs_.empty() &&
                             selective_suffix(r.pos, r.n_tokens, r.total_tokens);
    if (windows && r.adaptive_copies && (!r.pos || repeat_tail) && !progress_plan &&
        m_.context() == (1 << 20) && g_.n_expert == 512 && g_.n_moe == 28 && g_.n_used == 10 &&
        m_.stage_slot() == 3342336 && m_.experts()->off_card() && m_.tier() &&
        !m_.tier()->frozen() && m_.tier()->peers().empty() && !m_.tier()->spill().experts &&
        stage_repeated(r.tokens, r.n_tokens, r.total_tokens, r.more)) windows = false;
    windows = windows || progress_plan;
    // With other slots the chunks end on the grid wherever the read starts (behind a cached prefix or a picture), also when a pass
    // of them comes in one call: the rows up to the next grid line go first, as a chunk of their own.
    const bool gridded = m_.slots() > 1;
    const int lead = gridded ? grid_lead(r.pos, r.n_tokens, kGridRows) : 0;
    // the text of the read's next call, which finds the buffers this one opens (beside decoding slots they are given back between; a
    // picture's rows are passes of their own)
    const int64_t whole = r.n_tokens - lead + (gridded && !r.others ? r.next_n : 0);
    // a short last piece past the window tail rides in the read's last pass as one more chunk (PromptPath::ride)
    const int last = (int) (whole % PromptPath::kMaxChunk);
    const int rides = whole > last && last > chunk_from() && last <= PromptPath::kTailRides ? last : 0;
    const int64_t in_chunks = last <= chunk_from() ? whole - last : whole;   // a shorter last piece runs in windows
    const int64_t kv_end = std::min<int64_t>(m_.context(), r.pos + std::max<int64_t>(r.n_tokens, r.total_tokens));
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        prompt_->ride(t0 < lead ? 0 : rides);   // the lead's buffers are its own: as wide as when it comes in a call of its own
        prompt_->expect(gridded && t0 >= lead ? rows_to_come(in_chunks, t0 - lead, prompt_->pass_limit() * kGridRows) : 0);
        const int64_t at = r.pos + t0;
        if (gridded && at % kGridRows == 0) windows = false;   // no room for the buffers before: a call of several chunks asks again at each
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = (t0 < lead ? lead : r.n_tokens) - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int bulk = prompt_bulk_rows(left, PromptPath::kMaxChunk, chunk_from());
        // the short last piece rides in the last pass, so it is not spread as a chunk of its own
        const int rem = bulk % PromptPath::kMaxChunk;
        const int ride = bulk > rem && rem > 0 && rem <= prompt_->tail_ride() ? rem : 0;
        const int chunks = (bulk - ride + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk + (passes_left == 1 ? ride : 0));
        // Solo staging may include a short final chunk. Keep the peer placement's window tail out of that pass.
        if (alone) n = prompt_lookahead(m_.prompt_peer_windows() ? bulk : left, PromptPath::kMaxChunk, true);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (progress_plan && !m_.experts()->advance_prompt(err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(r.tokens + t0, nullptr, n, at, windows, err, r, t0, alone && segs_.empty() ? &r : nullptr, nullptr, 0, nullptr, kv_end))
            return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        // A full pass has settled the recurrent state and left the last row for the next MTP input.
        // Windows still owe rows, and the final boundary already has the caller's own checkpoint.
        if (r.checkpoint && !windows && n > kRows && t0 < r.n_tokens && win_rows_ == 0 &&
            win_pos_ == r.pos + t0 && (!m_.mtp() || mtp_next_ == win_pos_ - 1)) {
            core::RunningState st;
            running_view(st);
            if (!r.checkpoint(win_pos_, st, err)) return {model::Status::Error, "mistral5: " + err};
        }
        if (r.progress && progress_due(t0, n, r.n_tokens, kRows, 64 * kRows)) {
            if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess) {
                head_rows_ = 0;
                return {model::Status::Error, "mistral5: the prompt failed before reporting progress: " + core::cuda_error_text(e)};
            }
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
        return {model::Status::Error, "mistral5: the prompt failed at the final sync: " + core::cuda_error_text(e)};
    if (m_.experts()->failed(err)) return {model::Status::Error, err};
    if (done == r.n_tokens) {
        stale_ = false;
        cells_valid_ = r.pos + done;
    }
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    std::string err;
    Picture pic;
    if (!enc.prepare(data, bytes, pic, err)) return {model::Status::Error, "mistral5: " + err};
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends (copies) or
    // grown ext slots it shrinks (homes) for the encode and restores after it (idea from #3055 by fortun8te)
    const uint64_t room = ImageEncoder::region_bytes(m_.geo(), pic.plan.cols, pic.plan.rows);
    if (m_.tp2()) {
        TpExpertStore* ex = m_.tp_experts();
        size_t free_b = 0, total_b = 0;
        const uint64_t floor_b = ex->free_floor();
        const auto st = core::gpu_mem_info(&free_b, &total_b);
        if (st != cudaSuccess) (void) cudaGetLastError();
        grid = {};
        if (!tier_can_lend_for_prompt(ex->frozen())) {
            if (!enc.encode(pic, brk.data(), end.data(), rows, n_rows, grid.w, grid.h, err))
                return {model::Status::Error, "mistral5: " + err};
            return {};
        }
        std::string rerr;
        const int rc = tp_vision_encode_with_borrow(
            st == cudaSuccess, free_b, floor_b, room,
            [&] {
                cudaStreamSynchronize(stream_);
                ex->lend(room, 0, m_.tp_worker(), /*allow_mtp=*/true);
            },
            [&] { return enc.encode(pic, brk.data(), end.data(), rows, n_rows, grid.w, grid.h, err); },
            [&] { return ex->reclaim(m_.tp_worker(), rerr, true); });
        if (rc == 2) return {model::Status::Error, "mistral5: " + rerr};
        if (rc != 0) return {model::Status::Error, "mistral5: " + err};
        return {};
    }
    core::ExpertTier* tier = m_.tier();
    // During an external loan the reserved bytes may already be in use. Pay for the
    // encoder from the remaining copies and return only the segments it closed.
    const int64_t boundary = tier && m_.vram_loan() ? tier->mapped_base() : -1;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    const uint64_t required = tier ? room + (boundary >= 0 ? 0 : tier->free_floor()) : 0;
    bool borrow = tier && tier_can_lend_for_prompt(tier->frozen()) && (boundary >= 0 || free_b < required);
    if (borrow) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (boundary < 0) {
            if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) {
                if (free_b >= required) borrow = false;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (borrow) {
        bool tier_ok = true;
        if (tier->partial_lend()) {
            // Desktop use on WDDM (or another card owner) can take back part of the room a lend just freed. Lend in
            // bounded rounds, each asking only for the room that is still missing, until the encoder's buffers fit;
            // stop as soon as a lend gives nothing more up or the card cannot be asked for it safely.
            for (int round = 0; round < 8; ++round) {
                const int64_t mapped = tier->mapped_base();
                const int64_t slots = tier->slots();
                const uint64_t ask = boundary >= 0 ? (round == 0 ? room : required > free_b ? required - free_b : 0) : room;
                const bool lent = boundary >= 0 ? tier->lend_bytes(ask) : tier->lend(ask);
                if (tier->tier_failed()) {
                    tier_ok = false;
                    break;
                }
                tier->settle();
                if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                    (void) cudaGetLastError();
                    break;
                }
                if (free_b >= required || !lent) break;
                if (tier->mapped_base() >= mapped && tier->slots() >= slots) break;
            }
            if (tier_ok && boundary < 0 && free_b < required && tier->main_card_homes() > 0 && tier->mapped_ext() > 0)
                tier->shrink();
        } else if (tier->main_card_homes() > 0) {
            tier->shrink();
        } else {
            tier->lend_all();
        }
        tier->settle();
        const auto status = core::gpu_mem_info(&free_b, &total_b);
        if (status != cudaSuccess || !tier_ok || free_b < required) {
            if (status != cudaSuccess) (void) cudaGetLastError();
            if (!prompt_->restore_tier(stream_, err, boundary)) return {model::Status::Error, "mistral5: " + err};
            if (status != cudaSuccess) return {model::Status::Error, "mistral5: cannot query free memory for the image encoder"};
            const uint64_t floor_b = required - room;
            return {model::Status::Error,
                    "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) + " MiB" +
                        (floor_b > 0 ? " + " + std::to_string(floor_b >> 20) + " MiB --vram-reserve-mib" : "") + ", " +
                        std::to_string(free_b >> 20) + " MiB free)"};
        }
    }
    grid = {};
    const bool encoded = enc.encode(pic, brk.data(), end.data(), rows, n_rows, grid.w, grid.h, err);
    if (borrow) {
        std::string rerr;
        if (!prompt_->restore_tier(stream_, rerr, boundary)) return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks& callbacks) {
    if (m_.tp2()) {
        if (stale_ && pos > 0) return stale();
        const int64_t need = pos + n_rows;
        int fit0 = -1, fit1 = -1;
        if (n_rows >= 1 && need <= m_.context() && need > backed_) {
            for (int r = 0; r < 2; ++r) {
                core::SharedKvPool& pool = m_.kv_pool(r);
                const std::lock_guard<std::mutex> lk(pool.mu);
                const uint64_t gbytes = (r == 0 ? pk_ : r1_.pk).growth(need);
                (r == 0 ? fit0 : fit1) = gbytes <= pool.pool.free() ? 1 : 0;
            }
        }
        const TpVisionCheck admit = tp_vision_check_admit(pos, n_rows, m_.context(), backed_, fit0, fit1);
        if (admit.status == TpVisionStatus::Error) return {model::Status::Error, admit.detail};
        if (admit.status != TpVisionStatus::Ok) return {model::Status::Refused, admit.detail};
        if (model::Result b = ensured(need); !b.ok()) return b;
        std::string err;
        stale_ = true;
        keep_restored(pos);
        if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
        const int E = g_.n_embd;
        for (int t0 = 0; t0 < n_rows;) {
            const int n = std::min(w_.R, n_rows - t0);
            if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
            if (!forward_tp2(nullptr, n, pos + t0, 0, 0, err, false, false, rows + (size_t) t0 * E))
                return {model::Status::Error, "mistral5: " + err};
            hist_.insert(hist_.end(), (size_t) n, g_.img_token);
            t0 += n;
            if (callbacks.progress && progress_due(t0, n, n_rows, w_.R, 64 * w_.R)) {   // a picture is read in windows only
                bool p0 = false, p1 = false;
                m_.tp_worker().run_pair([&] { p0 = cudaStreamSynchronize(stream_) == cudaSuccess; },
                                        [&] { p1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
                if (!p0 || !p1) return {model::Status::Error, "mistral5: the picture failed"};
                callbacks.progress(t0);
            }
        }
        head_rows_ = 0;
        head_full_ = true;
        bool s0 = false, s1 = false;
        m_.tp_worker().run_pair([&] { s0 = cudaStreamSynchronize(stream_) == cudaSuccess; },
                                [&] { s1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!s0 || !s1) return {model::Status::Error, "mistral5: the picture failed"};
        cells_valid_ = need;
        stale_ = false;
        return {};
    }
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    cells_valid_ = std::min(cells_valid_, pos);
    keep_restored(pos);
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    bool windows = false;
    prompt_->judge_routed();
    prompt_->ride(0);   // a picture's rows are chunks of their own
    prompt_->expect(0);
    const int64_t kv_end = std::min<int64_t>(m_.context(), pos + std::max<int64_t>(n_rows, callbacks.total_tokens));
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxChunk, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err, callbacks, t0, nullptr, nullptr, 0, nullptr, kv_end))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
        if (callbacks.progress && progress_due(t0, n, n_rows, kRows, 64 * kRows)) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
            callbacks.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    if (m_.experts()->failed(err)) return {model::Status::Error, err};
    stale_ = false;
    cells_valid_ = pos + n_rows;
    return {};
}

// Only the unused tail of a mapped prompt loan is available here. Keep the
// full layer separate from the pass buffers for as long as the path is open.
bool PromptPath::reserve_kv_stage(int64_t kv_end, std::string& err) {
    if (!m_.kv_host_vmm() || boundary_ >= 0 || !bufs_.base || !bufs_.left || m_.context() <= 0) return true;
    size_t free_b = 0, total_b = 0;
    const cudaError_t mem = core::gpu_mem_info(&free_b, &total_b);
    if (mem != cudaSuccess && mem != cudaErrorMemoryAllocation) {
        free_all();
        err = std::string("cannot query free memory for host KV staging: ") + cudaGetErrorString(mem);
        return false;
    }
    if (mem != cudaSuccess) (void) cudaGetLastError();
    const uint64_t keep = m_.tier()->free_floor() + kKvStageMargin;
    const uint64_t spare = mem == cudaSuccess && free_b > keep ? free_b - keep : 0;
    const uint64_t bytes = kv_stage_loan_bytes_for((uint64_t) m_.context(), kv_end > 0 ? (uint64_t) kv_end : 0, kv_row_bytes(m_.kv_fmt()), bufs_.left, spare);
    if (bytes) {
        bufs_.left -= bytes;
        kv_stage_ = bufs_.base + bufs_.left;
        kv_stage_cap_ = bytes;
        kv_stage_loan_ = true;
    }
    return true;
}

void PromptPath::free_kv_stage() {
    if (kv_stage_ && !kv_stage_loan_) cudaFree(kv_stage_);
    kv_stage_ = nullptr;
    kv_stage_loan_ = false;
    kv_stage_cap_ = 0;
    kv_pass_end_ = 0;
    kv_chunk_end_ = 0;
    kv_pass_staged_ = 0;
    kv_pass_layer_ = -1;
    kv_copy_pending_ = false;
}

uint8_t* PromptPath::stage_kv_begin(int layer, const uint8_t* src, int64_t chunk_rows, int64_t pass_rows, size_t row_bytes,
                                    cudaStream_t st) {
    kv_copy_pending_ = false;
    if (!src || chunk_rows <= 0 || row_bytes == 0 || !kv_copy_ || !kv_src_ready_ || !kv_copied_) return nullptr;
    const size_t need_bytes = (size_t) std::max(chunk_rows, pass_rows) * row_bytes;
    if (need_bytes > kv_stage_cap_) {
        if (kv_stage_loan_) return nullptr;   // a borrowed slice cannot be freed or resized here
        if (kv_stage_) {
            if (cudaStreamSynchronize(st) != cudaSuccess || cudaStreamSynchronize(kv_copy_) != cudaSuccess) return nullptr;
            cudaFree(kv_stage_);
            kv_stage_ = nullptr;
            kv_stage_cap_ = 0;
            kv_pass_layer_ = -1;
            kv_pass_staged_ = 0;
        }
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return nullptr;
        const uint64_t keep = m_.tier()->free_floor() + kKvStageMargin;
        if (free_b <= keep || need_bytes > free_b - keep) return nullptr;
        if (cudaMalloc(&kv_stage_, need_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        kv_stage_cap_ = need_bytes;
    }
    if (layer < 0 || layer != kv_pass_layer_) kv_pass_staged_ = 0;
    const int64_t from = std::min(kv_pass_staged_, chunk_rows);
    if (chunk_rows > from) {
        const size_t off = (size_t) from * row_bytes;
        const size_t len = (size_t) (chunk_rows - from) * row_bytes;
        // Wait for `st` (previous layer's sdsa_attend_rows and this layer's sdsa_keys) before overwriting kv_stage_,
        // then copy asynchronously on kv_copy_ behind idx_scores/idx_topk on `st`.
        if (cudaEventRecord(kv_src_ready_, st) != cudaSuccess ||
            cudaStreamWaitEvent(kv_copy_, kv_src_ready_, 0) != cudaSuccess ||
            cudaMemcpyAsync(kv_stage_ + off, src + off, len, cudaMemcpyDefault, kv_copy_) != cudaSuccess ||
            cudaEventRecord(kv_copied_, kv_copy_) != cudaSuccess) {
            (void) cudaGetLastError();
            kv_pass_layer_ = -1;
            kv_pass_staged_ = 0;
            return nullptr;
        }
        kv_pass_layer_ = layer;
        kv_pass_staged_ = chunk_rows;
        kv_copy_pending_ = true;
    }
    return kv_stage_;
}

void PromptPath::stage_kv_wait(cudaStream_t st) {
    if (!kv_copy_pending_) return;
    kv_copy_pending_ = false;
    const cudaError_t e = cudaStreamWaitEvent(st, kv_copied_, 0);
    if (e != cudaSuccess)
        throw std::runtime_error("mistral5: host-KV stage wait failed: " + core::cuda_error_text(e));
}

}  // namespace basalt::models::mistral5
