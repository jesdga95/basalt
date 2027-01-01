// src/program/serve/request_prefill.cpp - request read_prompt operations.
#include "err_line.hpp"
#include "prompt_parts.hpp"
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::read_prompt() {
    yielded_at = -1;   // BYIELD: the read stopped here and its slot holds it
    yielded_slot = -1;

    if (!prompt_begin()) {
        emit_err("an adaptive refill failed");
        return Flow::error;
    }

    req_sp.greedy = req_temperature <= 0.0f;
    req_sp.temperature = req_temperature;
    // Per-phase sampling: the serve API's thinking_temperature applies until the `</think>` tag, then
    // `temperature`.  The serve sends the tag's token, or its ordinary spelling, with the temperature.
    req_sp.think_temperature = req_think_close >= 0 ? req_think_temperature : -1.0f;
    req_sp.think_close_id = req_think_close;
    req_sp.think_close_seq_n = req_think_close_seq_n;
    for (int i = 0; i < 4; ++i) req_sp.think_close_seq[i] = req_think_close_seq[i];
    req_sp.top_p = req_top_p;
    req_sp.top_k = req_top_k;
    req_sp.seed = req_seed_given ? req_seed
                                 : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    req_sp.draw_drafts = !req_seed_given;   // a given seed fixes the reply at any window (sampler.hpp)
    req_sp.min_p = req_min_p;
    req_sp.penalty_last_n = req_penalty_last_n;   // 0..kPenaltyWindowCap: request_parse refuses a wider window
    req_sp.penalty_repeat = req_penalty_repeat;
    req_sp.penalty_freq = req_penalty_freq;
    req_sp.penalty_present = req_penalty_present;
    req_sp.tfs_z = req_tfs;
    req_sp.typical_p = req_typical;
    req_sp.top_a = req_top_a;
    req_sp.xtc_prob = req_xtc_prob;
    req_sp.xtc_thresh = req_xtc_thresh;
    req_sp.dyna_low = req_dyna_low;
    req_sp.dyna_high = req_dyna_high;
    req_sp.dyna_exp = req_dyna_exp;
    req_sp.smooth_factor = req_smooth_factor;
    req_sp.smooth_curve = req_smooth_curve;
    req_sp.counter = 0;
    if (const Flow flow = set_sampling(); flow != Flow::proceed) return flow;
    cancelled = false;
    if (mk_pending_inject_ && staged_mk_) {
        const int64_t pos_off = (int64_t) staged_mk_->pos_offset;
        at = read_from;
        turn_at = root_at = document_at = media_at = media_prefix_at = -1;
        shared_at.clear();
        stride_at.clear();
        fold_p0 = n - 1;
        defer_read = -1;
        if (pos_off > at) {
            part_from = at;
            part_end = pos_off;
            const Flow flow = read_to(pos_off);
            if (flow == Flow::quit) {
                cancelled = true;
                mk_pending_inject_ = false;
                staged_mk_.reset();
                return Flow::proceed;
            }
            if (flow != Flow::proceed) {
                mk_pending_inject_ = false;
                staged_mk_.reset();
                return flow;
            }
        }
        basalt::model::ModelSession::MongrelKvInjectResult inj;
        const basalt::model::Result mr = inject_mongrel_kv_hook(*staged_mk_, inj);
        if (!mr.ok()) {
            clear_mongrel_kv_hook();
            (void) session_reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            runtime_.live_ok = false;
            runtime_.cache_salt.clear();
            runtime_.swa_sparse = false;
            mk_pending_inject_ = false;
            staged_mk_.reset();
            std::printf("ERR mongrelkv: %s\n", mr.message.c_str());
            return Flow::next;
        }
        const int64_t inject_end = pos_off + inj.injected_tokens;
        resume = inject_end;
        read_from = inject_end;
        at = inject_end;
        runtime_.pp_from = read_from;
        runtime_.pp_reached = read_from;
        runtime_.cache_salt = staged_mk_->cache_salt;
        runtime_.swa_sparse = inj.swa_sparse;
        runtime_.checks.clear();
        mk_pending_inject_ = false;
        staged_mk_.reset();
    }
    // The prompt is read in two parts when it has a turn boundary past `resume` (turn_boundary): up to the conversation
    // so far, a checkpoint there, then the rest - the new turn's header (the last <|im_start|>), or a session model's last
    // token where the template writes no header.  The next request of the same chat renders the same history - but not
    // always the same header or the thinking of this reply - so that checkpoint is the one it reuses.
    // The ids past `reply=N` are the reply this request continues (a thinking budget closed, the reply goes on): no turn
    // begins in them, and a checkpoint there would push out the turn boundary the next turn of the chat needs.
    const bool allow_checks = runtime_.o.prompt_cache > 0 && !runtime_.swa_sparse;
    const int64_t turn_end = req_reply > 0 && req_reply < n ? req_reply : n;
    turn_at = allow_checks ? turn_boundary(ids, turn_end, resume, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                           turn_checkpoint_at_last_token())
                           : -1;
    // (opt-in) a short turn of --tail-role-token's role right before the new assistant turn (the server's
    // trailing reasoning-effort turn) stays out of the checkpoint, so the next request - another effort, or the
    // next turn of the chat - finds the conversation without it
    turn_at = tail_role_boundary(ids, turn_at, resume, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                 runtime_.o.tail_role_token);
    // A prompt read from token 0 also stops at its first turn boundary: the end of the system prompt (with the
    // tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root, which
    // the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.  Only
    // for a system prompt of --prompt-cache-root tokens or more: a small one is cheaper to read again than the
    // extra part costs.
    const auto system_root = [&](int64_t below) {
        return root_boundary(ids, below, runtime_.o.turn_token, runtime_.o.reply_role_token, runtime_.o.prompt_cache_root,
                             runtime_.o.system_role_token);
    };
    root_at = allow_checks && (read_from == 0 || resumed_from0) ? system_root(turn_at) : -1;
    // Resumed at a stride, the chain may lack the boundaries from there on: a system prompt that changed inside is still to
    // end, and a stride where a boundary lies now stands for it.
    const auto& held = runtime_.checks;
    const bool resumed_stride = resume > 0 && std::any_of(held.begin(), held.end(), [&](const ConvCheckpoint& c) {
        return is_stride(c) && (int64_t) c.ids.size() == resume;
    });
    if (resumed_stride) {
        const int64_t root = system_root(turn_at > 0 ? turn_at : resume + 1);
        if (root > resume) root_at = root;
        if (root == resume) runtime_.touch_check(resume, ConvCheckpoint::kRoot);
        else if (turn_boundary(ids, turn_end, resume - 1, runtime_.o.turn_token, runtime_.o.reply_role_token,
                               turn_checkpoint_at_last_token()) == resume)
            runtime_.touch_check(resume, ConvCheckpoint::kTurnEnd);
    }
    // Keep the pinned root and the normal turn checkpoint. The extra stop uses an ordinary slot.
    document_at = -1;
    if (allow_checks && !from_live && !resumed_partial && !resumed_from0 && runtime_.o.batch == 1 &&
        runtime_.o.prompt_cache >= 4 && runtime_.check_pool >= 4 &&
        runtime_.o.prompt_cache_root > 0 && runtime_.o.prompt_cache_root <= 256 &&
        !runtime_.o.reproducible && !geni && !ppl && req_score < 0 && !reply_drawn() && !req_bias_present &&
        runtime_.req_imgs.empty() && runtime_.live_imgs.empty() && runtime_.slot_session(0).document_checkpoints()) {
        // Recompute the end of an edited document so a later question can reuse the revised text.
        const bool edited = runtime_.o.late_edit_checkpoint && resumed_stride && read_from == resume;
        if ((read_from == 0 || edited) && runtime_.o.reply_role_token < 0)
            document_at = document_question(ids32, turn_at, runtime_.o.turn_token,
                                            [this](int32_t id) { return runtime_.token_bytes(id); }, read_from);
        else if (read_from >= 256 && read_from == system_root(turn_at))
            document_at = repeated_document_boundary(runtime_.live, ids32, read_from, turn_at);
    }
    // An edit inside the last user/tool message invalidates turn_at. Keep a rollback point before it.
    const bool keep_user_turn = runtime_.o.prompt_cache >= 3 ||
                                (runtime_.o.prompt_cache >= 2 && runtime_.admit_slot >= 0);
    const bool live_reply = from_live && !turn_anchor && !resumed_partial && read_from > 0;
    user_at = keep_user_turn && runtime_.check_pool > 0 && !ppl && req_score < 0
                  ? user_turn_boundary(ids, turn_at, std::max(resume - (live_reply ? 1 : 0), root_at),
                                       runtime_.o.turn_token, runtime_.o.reply_role_token)
                  : -1;
    // The first user turn belongs to the root policy, even if the system prompt is too short to cache.
    if (read_from == 0 && user_at > 0 &&
        user_at == root_boundary(ids, turn_at, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                 1, runtime_.o.system_role_token))
        user_at = -1;

    // A prompt with pictures also stops right after the last picture's rows before the new turn: another question
    // about the same pictures (a new chat, or the turn asked again) then finds them read, in a checkpoint that
    // ends where the question begins.
    media_at = -1;
    media_prefix_at = -1;
    const auto is_pad = [&](int64_t id) {
        return id == runtime_.o.image_pad_id || (runtime_.o.video_pad_id >= 0 && id == runtime_.o.video_pad_id);
    };
    if (allow_checks && !runtime_.req_imgs.empty()) {
        int64_t end = runtime_.req_imgs.back().start;
        while (end < n && is_pad(ids[(size_t) end])) ++end;
        const int64_t last = turn_at > 0 ? turn_at : n - 1;
        media_prefix_at = media_prefix_boundary(runtime_.req_imgs, std::max(resume, root_at), last);
        // exactly where the picture's rows end: a model that reads a picture as one block of rows can stop a read only
        // at a picture's edge
        if (end > std::max(resume, root_at) && end < last) media_at = end;
    }
    if (user_at == media_at || user_at == media_prefix_at) user_at = -1;
    limit_parts();
    shared_at = allow_checks ? runtime_.shared_prompt_cuts(ids32) : std::vector<int64_t>{};
    // A checkpoint cannot split projected rows. Keep its boundary before that block.
    for (int64_t& cut : shared_at) {
        for (const auto& image : runtime_.req_imgs) {
            int64_t end = image.start;
            while (end < n && (ids[(size_t) end] == runtime_.o.image_pad_id ||
                   (runtime_.o.video_pad_id >= 0 && ids[(size_t) end] == runtime_.o.video_pad_id))) ++end;
            if (cut > image.start && cut < end) cut = image.start;
        }
    }
    std::sort(shared_at.begin(), shared_at.end());
    shared_at.erase(std::unique(shared_at.begin(), shared_at.end()), shared_at.end());
    at = read_from;
    // A long message also stops inside its text (stride_stops), so the same message with another ending resumes at the
    // stop before the change instead of at the turn boundary before all of it. Only past the last picture, and never in
    // a scored prompt, whose parts are its window's.
    stride_at.clear();
    if (allow_checks && ppl == nullptr) {
        const int64_t last = turn_at > 0 ? turn_at : n - 1;
        const int64_t pictures = media_end_boundary(runtime_.req_imgs, ids, runtime_.o.image_pad_id, runtime_.o.video_pad_id);
        const int64_t from = std::max(at, pictures);
        stride_at = stride_stops(from, last, root_at, prompt_checkpoint_rows(), basalt::program::conv_cache::kStrides);
    }
    const int read_slot = std::max(slot_b, 0);
    const auto& ses = runtime_.slot_session(read_slot);
    // Do not split an append just to read the reply terminator. Replay a short gap from a retained
    // turn instead. After a long reply the live state itself is the nearest complete prefix.
    const int64_t short_rows = ses.prompt_fold_turn_limit();
    if (user_at >= at && at > 0 && runtime_.req_imgs.empty() && user_at - at <= short_rows) {
        const bool nearby = std::any_of(held.begin(), held.end(), [&](const ConvCheckpoint& c) {
            const int64_t pos = (int64_t) c.ids.size();
            return !is_stride(c) && pos <= user_at && user_at - pos <= short_rows;
        });
        if (nearby) user_at = -1;
        else if (live_reply) user_at = at;
    }
    // Only a model that retains complete past states can save one after passing its position.
    const bool lag_user = user_at > at && runtime_.req_imgs.empty() && n - 1 - user_at <= ses.checkpoint_lag_rows();
    if (!lag_user && user_at > at && !ppl && runtime_.req_imgs.empty()) {
        // A forced cut can turn the beginning of a prompt chunk into decode rows.
        const int64_t cut = ses.text_turn_cut(user_at);
        if (cut != user_at) user_at = cut > std::max(at, root_at) && cut != document_at ? cut : -1;
    }
    std::vector<int64_t> stops{root_at, document_at, lag_user ? -1 : user_at, media_prefix_at, media_at, turn_at, n - 1};
    stops.insert(stops.end(), stride_at.begin(), stride_at.end());
    stops.insert(stops.end(), shared_at.begin(), shared_at.end());
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    // Going on with a read given up part-way: no stop before the one it was read toward (another prompt's cut may be new).
    stops.erase(std::remove_if(stops.begin(), stops.end(), [&](int64_t s) {
                    return s > at && s < n - 1 && !runtime_.slot_session(read_slot).can_resume(at, s);
                }), stops.end());
    // A TP model can approve a cut on its fixed native chunk grid before changed media. Use the span that the
    // existing stops will actually read: an earlier turn or shared-prefix stop starts a new native chunk sequence.
    if (allow_checks && !from_live && !resumed_from0 &&
        runtime_.o.prompt_cache_every == 0 && runtime_.o.batch == 1 &&
        runtime_.check_pool > (size_t) runtime_.o.prompt_cache && ppl == nullptr && req_score < 0 &&
        !reply_drawn() && !req_decode_only && !req_bias_present && !runtime_.req_imgs.empty() &&
        stride_at.empty()) {
        const int64_t before = runtime_.req_imgs.front().start;
        const auto span_from = fixed_prefix_span_start(at, before, stops, runtime_.req_imgs.size(),
                                                       resumed_partial, runtime_.slot_session(0).prefill_yieldable());
        if (span_from) {
            const auto cut = runtime_.slot_session(0).fixed_prompt_prefix_cut(*span_from, before);
            if (cut && *cut > *span_from && *cut <= before && *cut < n - 1) {
                stride_at.push_back(*cut);
                stops.push_back(*cut);
                std::sort(stops.begin(), stops.end());
                stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
            }
        }
    }
    // A client that keeps only its last pictures takes one out with every new one, and the prompt changes from that one's
    // message on, in front of every stop above. Then the read also stops where the message with the next picture to go begins,
    // if that is --prompt-cache-root tokens or more on. Kept as a stride, it takes no place of a turn's checkpoint.
    const auto next = std::find_if(runtime_.req_imgs.begin(), runtime_.req_imgs.end(),
                                   [&](const ImgKey& image) { return image.start >= picture_gone; });
    if (picture_gone >= 0 && next != runtime_.req_imgs.end() && runtime_.o.prompt_cache_root > 0 && runtime_.check_pool > 0 &&
        ppl == nullptr && req_score < 0 && ses.shares_prompt_prefixes()) {
        const int64_t from = std::max(at, root_at);
        int64_t cut = next->start;
        while (cut > from && ids[(size_t) cut] != runtime_.o.turn_token) --cut;
        cut = cut - from >= runtime_.o.prompt_cache_root ? ses.text_turn_cut(cut) : -1;
        if (cut > from && !is_pad(ids[(size_t) cut]) && ses.can_resume(at, cut) &&
            !std::binary_search(stops.begin(), stops.end(), cut))
            for (std::vector<int64_t>* list : {&stride_at, &stops})
                list->insert(std::upper_bound(list->begin(), list->end(), cut), cut);
    }
    // the last window of the last windowed part carries the last prompt token too: the first generated
    // token is sampled from it, and the draft layer takes its rows like any accepted window
    fold_p0 = n - 1;
    defer_read = -1;
    prompt_parts_begin();
    {
        struct SfxSyncGuard {
            Request& self;
            explicit SfxSyncGuard(Request& r) : self(r) { self.prompt_sfx_begin(); }
            ~SfxSyncGuard() { self.prompt_sfx_end(); }
        } sfx_guard{*this};
        for (const int64_t to : stops) {
            if (to <= at) continue;
            if (!stride_checkpoint(at)) {
                part_from = at;
                part_end = *std::find_if(stops.begin(), stops.end(), [&](int64_t s) { return s > at && !stride_checkpoint(s); });
            }
            const bool time_media = first_token_timing && !runtime_.req_imgs.empty();
            const auto start = time_media ? Clock::now() : Clock::time_point{};
            const int64_t begin = at;
            const Flow flow = read_to(to);
            if (time_media && flow == Flow::proceed && at > begin) {
                const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                const auto pads = std::count_if(ids.begin() + begin, ids.begin() + at, is_pad);
                if (pads) basalt::log::info("basalt serve", "prompt part: %lld media rows in %lld tokens, read %.1f ms",
                                           (long long) pads, (long long) (at - begin), ms);
            }
            if (flow == Flow::quit) break;   // stopped while reading: the rest of the request runs, and ends as cancelled
            if (flow != Flow::proceed) return flow;
        }
        mark_first_phase(FirstTokenTiming::Other);
        if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    }
    mark_first_phase(FirstTokenTiming::PromptEnd);
    // A fully reused prefix skips read_to, including its cancellation checks.
    if (!cancelled && runtime_.halted()) cancelled = true;
    if (!cancelled && req_decode_only) {
        if (runtime_.o.prompt_cache > 0 && n > 1) {
            runtime_.ckd_finish();
            const ConvCheckpoint* existing = nullptr;
            for (const ConvCheckpoint& c : runtime_.checks)
                if ((int64_t) c.ids.size() == n - 1 && starts_with(c.ids, c.imgs)) { existing = &c; break; }
            if (existing != nullptr) {
                neutral_snap = *existing;
            } else {
                ConvCheckpoint snap;
                if (capture_neutral_snap(n - 1, snap)) neutral_snap = std::move(snap);
            }
        }
        set_adapter(req_adapter);
        decode_adapter_on = true;
    }
    const auto t_end = Clock::now();
    prompt_ms = std::chrono::duration<double, std::milli>(t_end - r0).count();
    read_ms = std::chrono::duration<double, std::milli>(t_end - read_t0).count();   // the net read: RESUME to here
    std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve
