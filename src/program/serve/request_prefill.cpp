// src/program/serve/request_prefill.cpp - request read_prompt operations.
#include <algorithm>
#include <vector>

#include "prompt_parts.hpp"
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::read_prompt() {
    yielded_at = -1;   // BYIELD: the read stopped here and its slot holds it
    yielded_slot = -1;

    if (!prompt_begin()) {
        std::printf("ERR an adaptive refill failed\n");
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
    // The prompt is read in two parts when it has a turn boundary past `resume` (turn_boundary): up to the conversation
    // so far, a checkpoint there, then the rest - the new turn's header (the last <|im_start|>), or a session model's last
    // token where the template writes no header.  The next request of the same chat renders the same history - but not
    // always the same header or the thinking of this reply - so that checkpoint is the one it reuses.
    // The ids past `reply=N` are the reply this request continues (a thinking budget closed, the reply goes on): no turn
    // begins in them, and a checkpoint there would push out the turn boundary the next turn of the chat needs.
    const int64_t turn_end = req_reply > 0 && req_reply < n ? req_reply : n;
    turn_at = runtime_.o.prompt_cache > 0 ? turn_boundary(ids, turn_end, resume, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                                          turn_checkpoint_at_last_token())
                                          : -1;
    // (opt-in) a short turn of --tail-role-token's role right before the new assistant turn (the server's
    // trailing reasoning-effort turn) stays out of the checkpoint, so the next request - another effort, or the
    // next turn of the chat - finds the conversation without it
    if (turn_at > 0 && runtime_.o.tail_role_token >= 0)
        for (int64_t i = turn_at - 1; i > resume; --i)
            if (ids[(size_t) i] == runtime_.o.turn_token) {
                if (ids[(size_t) i + 1] == runtime_.o.tail_role_token) turn_at = i;
                break;
            }
    // A prompt read from token 0 also stops at its first turn boundary: the end of the system prompt (with the
    // tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root, which
    // the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.  Only
    // for a system prompt of --prompt-cache-root tokens or more: a small one is cheaper to read again than the
    // extra part costs.
    root_at = runtime_.o.prompt_cache > 0 && (read_from == 0 || resumed_from0)
                  ? root_boundary(ids, turn_at, runtime_.o.turn_token, runtime_.o.reply_role_token, runtime_.o.prompt_cache_root,
                                  runtime_.o.system_role_token)
                  : -1;
    // A prompt with pictures also stops right after the last picture's rows before the new turn: another question
    // about the same pictures (a new chat, or the turn asked again) then finds them read, in a checkpoint that
    // ends where the question begins.
    media_at = -1;
    media_prefix_at = -1;
    if (runtime_.o.prompt_cache > 0 && !runtime_.req_imgs.empty()) {
        auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (runtime_.o.video_pad_id >= 0 && id == runtime_.o.video_pad_id); };
        int64_t end = runtime_.req_imgs.back().start;
        while (end < n && is_pad(ids[(size_t) end])) ++end;
        const int64_t last = turn_at > 0 ? turn_at : n - 1;
        media_prefix_at = media_prefix_boundary(runtime_.req_imgs, std::max(resume, root_at), last);
        // exactly where the picture's rows end: a model that reads a picture as one block of rows can stop a read only
        // at a picture's edge
        if (end > std::max(resume, root_at) && end < last) media_at = end;
    }
    // cache_bp=N (GENT): the client declares where its stable prefix ends - a pinned checkpoint there is what
    // its next request matches, however that one re-renders the tokens past it (a chat client's tail: the last
    // turn's thinking, a running environment block).  Read from token 0 only: a resumed prompt's head is in
    // the chain already, and a position at or past the last token leaves nothing to read after it.
    bp_at.clear();
    if (runtime_.o.prompt_cache > 0)
        for (const int64_t b : req_bps)
            if (b > resume && b < turn_end - 1 && b < n - 1 &&
                std::find(bp_at.begin(), bp_at.end(), b) == bp_at.end())
                bp_at.push_back(b);
    std::sort(bp_at.begin(), bp_at.end());   // ascending: keep_check lands them in this order and keeps the shallowest at the chain's head
    limit_parts();
    at = read_from;
    // the last window of the last windowed part carries the last prompt token too: the first generated
    // token is sampled from it, and the draft layer takes its rows like any accepted window
    fold_p0 = n - 1;
    defer_read = -1;
    prompt_parts_begin();
    std::vector<int64_t> cuts{root_at, media_prefix_at, media_at, turn_at, n - 1};
    for (const int64_t b : bp_at) cuts.push_back(b);
    std::sort(cuts.begin(), cuts.end());
    for (const int64_t to : cuts) {
        if (to <= at) continue;
        const Flow flow = read_to(to);
        if (flow == Flow::quit) break;   // stopped while reading: the rest of the request runs, and ends as cancelled
        if (flow != Flow::proceed) return flow;
    }
    if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
    std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve
