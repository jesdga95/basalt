// tests/models/glm5next/forward_test.cpp - the tiny runnable pack through the whole forward pass (§5.5).
//
// What this proves: every layer of the port runs on a real pack - the embedding off disk, mHC around a KDA layer, an
// MLA layer with its DSA indexer, a dense MLP and a routed MoE with shared experts, the head - and it produces finite
// numbers, the same numbers in a fresh session, and caches that move when positions advance. It also proves the bounds
// hold (a window past the cache is refused, not wrapped).
//
// What it does NOT prove is output quality. The fixture's weights are random, so a correct pass and a subtly wrong one
// both give finite, stable logits. Quality needs the reference's activations, which is §5.6 against a real pack.
//
// Positions have to be fed in order: the DSA cache scores pools of `kpool` tokens, and a pool is only complete once
// every one of its cells has been written. Asking for position 2 without having written 0 and 1 would ask the model to
// attend cells that were never computed.
#include "basalt/kernels/logprobs.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "models/glm5next/forward.hpp"
#include "models/glm5next/kernels/cell_expand.hpp"
#include "models/glm5next/kernels/mla_sparse.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"
#include "models/glm5next/prompt_moe.hpp"
#include "models/glm5next/session.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/kernels/sampler.hpp"
#include "../../common/session_copy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

bool file_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f) {
        std::fclose(f);
        return true;
    }
    return false;
}

/// The runnable fixture: geometry-true F32 weights, so a forward pass can multiply them.
std::string fixture() {
    if (const char* e = std::getenv("GLM5NEXT_TINY_PACK"); e && *e && file_exists(e)) return e;
#ifdef GLM_SRC_DIR
    const std::string out = "/tmp/glm5next_runnable.basalt";
    const std::string cmd = "python3 '" GLM_SRC_DIR "/tools/convert/glm5next_tiny_pack.py' '" + out + "' >/dev/null 2>&1";
    if (std::system(cmd.c_str()) == 0 && file_exists(out)) return out;
#endif
    return "";
}

bool have_device() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (basalt::core::cuda_cc_is_ours(prop.major, prop.minor) && cudaSetDevice(d) == cudaSuccess) return true;
    }
    return false;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

int argmax(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < (int) v.size(); ++i) if (v[i] > v[best]) best = i;
    return best;
}

}  // namespace

int main() {
    const std::string path = fixture();
    if (path.empty()) {
        std::printf("SKIP: no runnable tiny pack (set GLM5NEXT_TINY_PACK or provide python + the converter)\n");
        return 77;
    }
    if (!have_device()) {
        std::printf("SKIP: no device the engine kernels are built for\n");
        return 77;
    }

    basalt::models::glm5next::GlmModel model;
    basalt::core::LoadPlan reads;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
    basalt::model::LoadRequest req;
    req.paths = {path};
    req.spec = 2;
    req.draft = true;   // the drafted window is what this section is about (--spec is what asks for one)
    // The session-copy checks compare draft confidence bits. Keep expert placement fixed across the two calls.
    req.diag_tier_frozen = true;
    const auto pr = model.plan(req, reads, sessions);
    if (!pr.ok()) {
        std::printf("FAIL: plan: %s\n", pr.message.c_str());
        return 1;
    }
    std::string err;
    basalt::core::Loader loader;
    check(loader.run(reads, err), "the loader places the plan");
    if (!err.empty()) std::printf("loader: %s\n", err.c_str());
    check(model.attach(req, sessions).ok(), "attach succeeds");
    check(sessions.size() == 1, "plan made one session");
    if (sessions.empty() || g_failures) return 1;
    auto* sess = static_cast<basalt::models::glm5next::GlmSession*>(sessions[0].get());
    const int vocab = model.desc().n_vocab;

    // --- the INFO words a benchmark row needs: the cache format, and the spill summed over both expert tiers
    {
        const std::string words = " " + sess->info_words() + " ";
        const basalt::core::ExpertTier *mt = model.tier(), *dt = model.draft_tier();
        check(mt && dt, "the fixture has the model's expert tier and the drafter's");
        if (mt && dt) {
            const auto has = [&](const std::string& w) { return words.find(" " + w + " ") != std::string::npos; };
            check(has("kv=f32"), "the INFO words name the cache format");
            check(has("spill_total=" + std::to_string(mt->spill().total + dt->spill().total)), "both tiers' experts are counted");
            check(has("spill_bytes=" + std::to_string(mt->spill().bytes + dt->spill().bytes)), "the spilled bytes are reported");
            check(dt->spill().total > 0, "the drafter's tier has experts of its own to count");
        }
    }

    // --- one token at position 0: the shortest path through every layer, including the pool-less first token
    const std::vector<int32_t> one = {0};
    std::vector<float> first(vocab, 0.f), again(vocab, 0.f);
    int32_t next = -1;
    {
        basalt::model::DecodeRequest dr;
        dr.tokens = one.data();
        dr.n_tokens = 1;
        dr.pos = 0;
        dr.logits = first.data();
        dr.next_token = &next;
        const auto r = sess->decode_window(dr);
        check(r.ok(), "one token at position 0 runs");
        if (!r.ok()) std::printf("  decode: %s\n", r.message.c_str());
    }
    check(all_finite(first), "the logits are finite");
    check(next >= 0 && next < vocab, "the greedy pick is a token id in the vocab");
    // a pick's log probability, against the host's own of the same row
    const auto host_lp = [](const std::vector<float>& row, int32_t pick) {
        double top = -INFINITY, sum = 0.0;
        for (float v : row) top = std::max(top, (double) v);
        for (float v : row) sum += std::exp((double) v - top);
        return (double) row[(size_t) pick] - top - std::log(sum);
    };
    {
        std::vector<float> lp(basalt::kernels::kLogprobStride);
        check(sess->row_logprobs(0, 1, &next, 2, lp.data()).ok() && std::fabs(lp[0] - host_lp(first, next)) < 1e-3,
              "a one-row window gives its pick's log probability");
    }

    // --- the drafter's block. The fixture carries a next-n block whose indexer is the model's own and whose experts
    // have a tier of their own, so the session offers a drafted window, and the block can say what follows a token the
    // model has not run: its input is the hidden the pass left beside that token's embedding.
    check(sess->max_window() == 2, "the session offers a drafted window");
    {
        int32_t draft = -1, repeat = -1;
        float conf = 0.f, repeat_conf = 0.f;
        int n = -1;
        const auto b = sess->draft_begin(next, 1, 1);
        check(b.ok(), "the drafter runs on the window the pass left behind");
        if (!b.ok()) std::printf("  draft: %s\n", b.message.c_str());
        check(sess->draft_end(&draft, &conf, 1, n, {}).ok() && n == 1, "the drafter returns one draft");
        check(draft >= 0 && draft < vocab, "the draft is a token id in the vocab");
        check(conf > 0.f && conf <= 1.f, "the draft carries the chance the engine weighs it on");
        // The block is a function of the state the pass left, so the same anchor twice is the same guess twice.
        sess->draft_begin(next, 1, 1);
        sess->draft_end(&repeat, &repeat_conf, 1, n, {});
        check(repeat == draft && repeat_conf == conf, "the same anchor drafts the same token");
    }

    // --- the grammar's mask: one row of that window drawn again. The fixture's pass is greedy here, so the answer is
    // the row's logits read with the mask added - the same argmax the test runs itself, and a second call with nothing
    // masked has to land back on the pick the window already made.
    {
        std::vector<uint32_t> allow(((size_t) vocab + 31u) / 32u, ~0u);
        int32_t redrawn = -1;
        const auto keep = sess->resample_row(0, allow.data(), nullptr, redrawn);
        check(keep.ok(), "a row of the last window is drawn again under a mask");
        if (!keep.ok()) std::printf("  resample: %s\n", keep.message.c_str());
        check(redrawn == next, "nothing masked redraws the window's own pick");

        allow[(size_t) next >> 5] &= ~(1u << ((uint32_t) next & 31u));   // ban that pick and the row's next-best token has to come back
        int best = 0;
        float best_v = next == 0 ? -INFINITY : first[0];
        for (int v = 1; v < vocab; ++v) {
            const float biased = v == next ? -INFINITY : first[v];
            if (biased > best_v) {
                best_v = biased;
                best = v;
            }
        }
        int32_t second = -1;
        const auto ban = sess->resample_row(0, allow.data(), nullptr, second);
        check(ban.ok(), "the masked draw runs");
        if (!ban.ok()) std::printf("  resample: %s\n", ban.message.c_str());
        check(second == best && second != next, "the mask moves the pick to the row's next-best token");

        int32_t outside = -1;
        check(!sess->resample_row(1, allow.data(), nullptr, outside).ok(), "a row outside the last window is refused");
    }

    // --- the same window on a fresh session gives the same logits, bit for bit. A session's state only moves
    // forward inside a conversation: the KDA recurrent state and the conv windows advance with every window and are
    // not indexed by position, so a window further in is not the same input twice. Position 0 is - it starts a
    // conversation, and starting one is what clears the state (see the block after this one).
    {
        std::string err2;
        basalt::models::glm5next::GlmModel second_model;
        basalt::core::LoadPlan second_reads;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> second_sessions;
        basalt::model::LoadRequest second_req;
        second_req.paths = {path};
        check(second_model.plan(second_req, second_reads, second_sessions).ok(), "the second session plans");
        basalt::core::Loader second_loader;
        check(second_loader.run(second_reads, err2), "the loader places the second plan");
        if (!err2.empty()) std::printf("loader: %s\n", err2.c_str());
        check(second_model.attach(second_req, second_sessions).ok(), "the second session attaches");
        if (!second_sessions.empty()) {
            check(second_sessions[0]->max_window() == 1, "without --spec the session drafts no window");
            int32_t next2 = -1;
            basalt::model::DecodeRequest dr;
            dr.tokens = one.data();
            dr.n_tokens = 1;
            dr.pos = 0;
            dr.logits = again.data();
            dr.next_token = &next2;
            check(second_sessions[0]->decode_window(dr).ok(), "the fresh session runs the same window");
            check(!sess->can_copy_cells_from(*second_sessions[0], 1), "cells from another loaded model are refused");
            check(all_finite(again), "the second run's logits are finite");
            check(std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
                  "a fresh session gives the same logits for the same window");
            check(next2 == argmax(again), "the fresh session's greedy pick is the logits' argmax");
        }
    }

    // --- the same session, asked for position 0 twice, must answer the same. A session outlives the conversations it
    // serves and this model keeps no checkpoint to restore, so position 0 is the only signal that the KDA state and
    // the conv window have to start over: a conversation that inherits the previous one's recurrent state is decoded
    // as if it were its continuation. Something else has to run in between, or the rerun would say nothing.
    {
        const std::vector<int32_t> other = {next, one[0], next};
        std::vector<float> scratch(vocab, 0.f);
        basalt::model::DecodeRequest d;
        d.tokens = other.data();
        d.n_tokens = (int) other.size();
        d.pos = 0;
        d.logits = scratch.data();
        check(sess->decode_window(d).ok(), "the session runs another conversation in between");
        std::fill(scratch.begin(), scratch.end(), 0.f);

        int32_t again_in_place = -1;
        std::vector<float> third(vocab, 0.f);
        d.tokens = one.data();
        d.n_tokens = 1;
        d.pos = 0;
        d.logits = third.data();
        d.next_token = &again_in_place;
        check(sess->decode_window(d).ok(), "the same session runs position 0 again");
        check(all_finite(third), "the rerun's logits are finite");
        check(std::memcmp(first.data(), third.data(), first.size() * sizeof(float)) == 0,
              "position 0 starts a conversation on a clean state");
        check(again_in_place == next, "and picks what a fresh conversation picks");
    }

    // --- a drafted window's rows. The engine verifies a draft by running it beside the token it came from, which is
    // sound only if a row picks the same token whatever stands around it; a fresh session reads its first row here,
    // the same one the single-token window above computed alone.
    {
        std::string werr;
        basalt::models::glm5next::GlmModel drafted_model;
        basalt::core::LoadPlan drafted_reads;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> drafted_sessions;
        basalt::model::LoadRequest drafted_req;
        drafted_req.paths = {path};
        const bool opened = drafted_model.plan(drafted_req, drafted_reads, drafted_sessions).ok() &&
                            basalt::core::Loader{}.run(drafted_reads, werr) &&
                            drafted_model.attach(drafted_req, drafted_sessions).ok() && !drafted_sessions.empty();
        check(opened, "the drafted window's session opens");
        if (opened) {
            const std::vector<int32_t> two = {one[0], next};
            std::vector<int32_t> picks(2, -1);
            basalt::model::DecodeRequest w;
            w.tokens = two.data();
            w.n_tokens = 2;
            w.pos = 0;
            w.row_tokens = picks.data();
            const auto r = drafted_sessions[0]->decode_window(w);
            check(r.ok(), "a two-row drafted window runs");
            if (!r.ok()) std::printf("  drafted window: %s\n", r.message.c_str());
            check(picks[0] == next, "a row picks the same token in a drafted window as alone");
            check(picks[1] >= 0 && picks[1] < vocab, "the drafted row picks as well");
        }
    }

    // --- the logit bias. The engine calls set_logit_bias on every request, with null when the request carries none,
    // so refusing that call stops a chat before its first token; and a -inf bias has to ban its token on both the
    // greedy argmax and the sampler. Fresh sessions, for the reason the block above gives.
    {
        const auto nrb = sess->set_logit_bias(nullptr);
        check(nrb.ok(), "a request without a logit bias is accepted");
        if (!nrb.ok()) std::printf("  logit_bias: %s\n", nrb.message.c_str());

        const int32_t banned = argmax(first);
        int32_t second = -1;
        float best = -INFINITY;
        for (int v = 0; v < vocab; ++v)
            if (v != banned && first[v] > best) {
                best = first[v];
                second = v;
            }
        std::vector<float> bias((size_t) vocab, 0.0f);
        bias[banned] = -INFINITY;

        auto fresh = [&](const char* what, basalt::models::glm5next::GlmModel& m,
                         std::vector<std::unique_ptr<basalt::model::ModelSession>>& ss) {
            basalt::core::LoadPlan reads;
            basalt::model::LoadRequest rq;
            rq.paths = {path};
            std::string e;
            check(m.plan(rq, reads, ss).ok(), (std::string(what) + " plans").c_str());
            basalt::core::Loader ld;
            check(ld.run(reads, e), (std::string(what) + " loads").c_str());
            if (!e.empty()) std::printf("loader: %s\n", e.c_str());
            check(m.attach(rq, ss).ok(), (std::string(what) + " attaches").c_str());
            if (!ss.empty())
                check(ss[0]->set_logit_bias(bias.data()).ok(), (std::string(what) + " takes the bias").c_str());
        };
        {
            basalt::models::glm5next::GlmModel banned_model;
            std::vector<std::unique_ptr<basalt::model::ModelSession>> banned_sessions;
            fresh("the banned greedy session", banned_model, banned_sessions);
            if (!banned_sessions.empty()) {
                int32_t pick = -1;
                basalt::model::DecodeRequest dr;
                dr.tokens = one.data();
                dr.n_tokens = 1;
                dr.pos = 0;
                dr.next_token = &pick;
                check(banned_sessions[0]->decode_window(dr).ok(), "the banned window runs");
                check(pick == second, "the greedy pick skips the banned token");
            }
        }
        {
            basalt::models::glm5next::GlmModel drawn_model;
            std::vector<std::unique_ptr<basalt::model::ModelSession>> drawn_sessions;
            fresh("the banned drawn session", drawn_model, drawn_sessions);
            if (!drawn_sessions.empty()) {
                basalt::kernels::SamplerParams sp;
                sp.top_k = 1;  // one kept token: the draw is that token, so the ban is visible
                sp.greedy = false;
                int32_t pick = -1;
                basalt::model::DecodeRequest dr;
                dr.tokens = one.data();
                dr.n_tokens = 1;
                dr.pos = 0;
                dr.sampling = &sp;
                dr.next_token = &pick;
                check(drawn_sessions[0]->decode_window(dr).ok(), "the banned window runs sampled");
                check(pick == second, "the sampled pick skips the banned token");
            }
        }
    }

    // --- the prefill plan's bound covers what the pass really allocated: the two are not allowed to drift apart
    {
        std::string ferr;
        auto* fwd = sess->forward(ferr);
        check(fwd != nullptr, "the session built its forward pass");
        if (!ferr.empty()) std::printf("  forward: %s\n", ferr.c_str());
        if (fwd) {
            // the planner counts the rows the pass allocates; the sparse attention's workspace is the kernel's own,
            // sized for the rows one read covers, so the two together have to cover what the pass really asked the device for
            const auto& geo = model.geo();
            const uint64_t n_pool = sess->context() / (uint64_t) geo.kpool;
            const int n_top = std::max(1, std::min((int) n_pool, geo.idx_top_k / geo.kpool));
            const int n_sel = basalt::models::glm5next::cell_expand_n_sel(geo.kpool, n_top, true);
            const uint64_t bound =
                basalt::models::glm5next::prefillp::window_units(geo, sess->context(), fwd->window_cap()) +
                basalt::models::glm5next::mla_sparse_workspace_floats(
                    std::min(fwd->window_cap(), basalt::models::glm5next::prefillp::kMlaRows), geo.n_head, n_sel) +
                basalt::models::glm5next::prefillp::kda_units(geo, fwd->window_cap());
            check(fwd->scratch_units() <= bound, "the scratch stays inside the prefill plan's bound");
            check(fwd->scratch_units() * 2 > bound, "the bound is close to the real allocation, not a fudge factor");
        }
    }

    // --- the footprint the window cap and the tier reserve charge the pass for, against what it ends up holding
    //     outside its window. Both spend the card's free memory after this number: under-price it and a request dies
    //     part way through a block on a full card, which is the failure that ended every real chat once.
    {
        std::string ferr;
        if (auto* fwd = sess->forward(ferr)) {
            const uint64_t held = fwd->memo_bytes();
            const uint64_t charged = basalt::models::glm5next::forward_footprint_bytes(model.geo(), model.pack(), model.wide_windows_asked());
            check(held <= charged, "what the pass keeps outside a window stays inside what it is charged for");
            std::printf("  unquantized pack: charged %llu KiB, the pass holds %llu KiB\n",
                        (unsigned long long) (charged >> 10), (unsigned long long) (held >> 10));
        }
    }
    if (const char* twin = std::getenv("GLM5NEXT_TINY_PACK_PACKED"); twin && *twin) {
        // The packed pack is the one that makes those copies, and a wide window is what makes the padded ones, so
        // charge and hold are compared there where they can disagree.
        basalt::models::glm5next::GlmModel m;
        basalt::core::LoadPlan plan;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> ss;
        basalt::model::LoadRequest lr;
        lr.paths = {std::string(twin)};
        std::string werr;
        const bool good = m.plan(lr, plan, ss).ok() && basalt::core::Loader{}.run(plan, werr) &&
                          m.attach(lr, ss).ok() && !ss.empty();
        check(good, "the packed pack opens for the footprint comparison");
        if (good) {
            auto* ws = static_cast<basalt::models::glm5next::GlmSession*>(ss[0].get());
            const std::vector<int32_t> toks = {0, 1, 2, 0, 1, 2, 0, 1, 2};  // past the narrow product's columns
            basalt::model::PrefillRequest pre;
            pre.tokens = toks.data();
            pre.n_tokens = (int) toks.size();
            pre.pos = 0;
            check(ws->prefill_chunk(pre).ok(), "the packed pack reads a wide window");
            std::string ferr;
            if (auto* fwd = ws->forward(ferr)) {
                const uint64_t held = fwd->memo_bytes();
                const uint64_t charged = basalt::models::glm5next::forward_footprint_bytes(m.geo(), m.pack(), m.wide_windows_asked());
                check(held > 0, "the packed pack leaves the pass weight copies to compare");
                check(held <= charged, "the packed pack's copies stay inside the footprint it is charged for");
                std::printf("  packed pack: charged %llu KiB, the pass holds %llu KiB\n",
                            (unsigned long long) (charged >> 10), (unsigned long long) (held >> 10));
            } else {
                check(false, "the packed session built its forward pass");
            }
        }
    }

    // --- a multi-token window: positions 0 and 1 together, which is also what completes the first DSA pool
    {
        const std::vector<int32_t> two = {0, 1};
        basalt::model::PrefillRequest pre;
        pre.tokens = two.data();
        pre.n_tokens = 2;
        pre.pos = 0;
        const auto r = sess->prefill_chunk(pre);
        check(r.ok(), "a two-token prompt chunk runs");
        if (!r.ok()) std::printf("  prefill: %s\n", r.message.c_str());
    }

    // --- decode at position 2, where the indexer now has a completed pool to score
    std::vector<float> at2(vocab, 0.f);
    {
        const std::vector<int32_t> tok = {2};
        std::vector<float> l(vocab, 0.f);
        basalt::model::DecodeRequest dr;
        dr.tokens = tok.data();
        dr.n_tokens = 1;
        dr.pos = 2;
        dr.logits = l.data();
        const auto r = sess->decode_window(dr);
        check(r.ok(), "a token at position 2 runs, with a pool complete");
        if (!r.ok()) std::printf("  decode pos 2: %s\n", r.message.c_str());
        at2 = l;
    }
    check(all_finite(at2), "the logits at position 2 are finite");
    check(std::memcmp(at2.data(), first.data(), vocab * sizeof(float)) != 0,
          "position 2 answers differently from position 0, so the caches are read, not ignored");

    // --- the caches themselves moved: the KDA recurrent state is zeroed on alloc, so a run has to leave it non-zero
    {
        auto& caches = sess->caches();
        std::vector<float> state((size_t) model.geo().n_head * model.geo().kda_head_dim *
                                 model.geo().kda_head_dim);
        check(cudaMemcpy(state.data(), caches.kda_state(0, 0), state.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                  cudaSuccess,
              "read back the KDA state");
        bool any = false;
        for (float v : state) if (v != 0.f) any = true;
        check(any, "the KDA recurrent state holds what the run wrote");
        bool finite = true;
        for (float v : state) if (!std::isfinite(v)) finite = false;
        check(finite, "the KDA state is finite");
    }

    // --- the same pack a second time, with a card that can home nothing beyond the token's own picks: every other
    //     expert of every layer is then computed by the CPU pool from its pinned place, and the block's sum reads the
    //     pool's rows beside the card's. Two independent implementations of the same dot products (the pool's vec_dots,
    //     the card's grouped kernels over the packed rows), so the same window has to give the same answer to within
    //     the quantized activation's tolerance - and a row wired to the wrong expert shows up here as a wrong logit.
    {
        basalt::models::glm5next::GlmModel split_model;
        basalt::core::LoadPlan split_reads;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> split_sessions;
        basalt::model::LoadRequest split_req = req;
        split_req.diag_tier_frozen = false;
        split_req.diag_tier_vram = model.geo().n_used;   // the fewest slots the tier accepts; the rest live in RAM
        const auto sr = split_model.plan(split_req, split_reads, split_sessions);
        check(sr.ok(), "a start with a capped card plans");
        if (!sr.ok()) std::printf("  capped plan: %s\n", sr.message.c_str());
        check(loader.run(split_reads, err), "the loader places the capped plan");
        check(split_model.attach(split_req, split_sessions).ok(), "the capped start attaches");
        if (!split_sessions.empty()) {
            auto* ssess = static_cast<basalt::models::glm5next::GlmSession*>(split_sessions[0].get());
            std::vector<float> sfirst(vocab, 0.f), sat2(vocab, 0.f);
            {
                basalt::model::DecodeRequest dr;
                dr.tokens = one.data();
                dr.n_tokens = 1;
                dr.pos = 0;
                dr.logits = sfirst.data();
                check(ssess->decode_window(dr).ok(), "the capped card runs the same first token");
            }
            {
                const std::vector<int32_t> two = {0, 1};
                basalt::model::PrefillRequest pre;
                pre.tokens = two.data();
                pre.n_tokens = 2;
                pre.pos = 0;
                check(ssess->prefill_chunk(pre).ok(), "the capped card runs the same prompt chunk");
            }
            {
                const std::vector<int32_t> tok = {2};
                basalt::model::DecodeRequest dr;
                dr.tokens = tok.data();
                dr.n_tokens = 1;
                dr.pos = 2;
                dr.logits = sat2.data();
                check(ssess->decode_window(dr).ok(), "the capped card runs the same token at position 2");
            }
            check(all_finite(sfirst) && all_finite(sat2), "the capped card's logits are finite");
            // the card's experts go through a q8_1 activation and the pool's through its own, so the two agree to
            // within that, not bit for bit; the pick they lead to has to be the same token. The split's measured
            // spread is 0.4% at the first token and 2.5% two positions in, which the FFN branch only started to show
            // once it landed in the residual stream: before that, whatever the two paths made of an expert never
            // reached the logits at all, and this comparison passed on nothing.
            auto worst = [&](const std::vector<float>& a, const std::vector<float>& b) {
                double scale = 0.0, diff = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    scale = std::max(scale, (double) std::fabs(a[i]));
                    diff = std::max(diff, (double) std::fabs(a[i] - b[i]));
                }
                return scale > 0.0 ? diff / scale : 0.0;
            };
            const double w0 = worst(first, sfirst), w2 = worst(at2, sat2);
            std::printf("      tier split: logits differ by %.3g (first token) and %.3g (position 2)\n", w0, w2);
            check(w0 < 0.04 && w2 < 0.04, "the pool's rows and the card's rows give the same logits");
            check(argmax(sfirst) == argmax(first) && argmax(sat2) == argmax(at2),
                  "both tier arrangements pick the same token");
        }
    }

    // --- bounds: a window past the cache is refused, and an empty one is refused
    {
        basalt::model::DecodeRequest dr;
        dr.tokens = one.data();
        dr.n_tokens = 1;
        dr.pos = (int64_t) sess->context();
        check(!sess->decode_window(dr).ok(), "a window past the cache is refused");
        dr.pos = 0;
        dr.n_tokens = 0;
        check(!sess->decode_window(dr).ok(), "an empty window is refused");
        // an id outside the pack's vocab cannot address an embedding row
        const std::vector<int32_t> bad = {vocab};
        dr.tokens = bad.data();
        dr.n_tokens = 1;
        check(!sess->decode_window(dr).ok(), "a token id outside the vocab is refused");
        // penalties are not taken: the window is Refused, and the session still runs the same window without them
        basalt::kernels::SamplerParams penalised;
        penalised.greedy = true;
        penalised.penalty_last_n = 64;
        penalised.penalty_freq = 0.1f;
        dr.tokens = one.data();
        dr.sampling = &penalised;
        check(sess->decode_window(dr).status == basalt::model::Status::Refused, "a window with a penalty is refused");
        dr.sampling = nullptr;
        check(sess->decode_window(dr).ok(), "the session runs the same window without the penalty");
    }

    // --- the same tokens as one window and one token at a time, in both formats: a causal model cannot tell the two
    //     shapes apart, so what is left over is the kernels. Up to the narrow product's eight columns a window runs
    //     that very product, whose multi-column mode is pinned bitwise equal to a single column, so the answers are
    //     identical to the bit. Past those columns a packed window runs the tensor-core MMQ product instead: the same
    //     pack bytes and a different accumulation, and the router's top-k turns the rounding into a different expert
    //     set, so the two shapes drift by a fraction of the logit scale instead of not at all. The fp32 pack runs one
    //     product at either shape, so it drifts by nothing - and a stride or a layout mistake moves exactly that.
    //     Each comparison runs at two window lengths, either side of that eight-column line.
    auto compare = [&](const std::string& twin, const std::vector<int32_t>& wide, bool same_kernel) {
        std::vector<float> a(vocab, 0.f), b(vocab, 0.f);
        bool both = true;
        int which = 0;
        for (const std::string& p : {path, std::string(twin)}) {
            basalt::models::glm5next::GlmModel m;
            basalt::core::LoadPlan plan;
            std::vector<std::unique_ptr<basalt::model::ModelSession>> ss;
            basalt::model::LoadRequest lr;
            lr.paths = {p};
            std::string werr;
            const bool good = m.plan(lr, plan, ss).ok() && basalt::core::Loader{}.run(plan, werr) &&
                              m.attach(lr, ss).ok() && !ss.empty();
            if (!good) {
                both = false;
                std::printf("  %s: %s\n", p.c_str(), werr.empty() ? "could not open" : werr.c_str());
                continue;
            }
            auto* ws = static_cast<basalt::models::glm5next::GlmSession*>(ss[0].get());
            basalt::model::PrefillRequest pre;
            pre.tokens = wide.data();
            pre.n_tokens = (int) wide.size();
            pre.pos = 0;
            const auto r = ws->prefill_chunk(pre);
            if (!r.ok()) {
                both = false;
                std::printf("  %s: %s\n", p.c_str(), r.message.c_str());
                continue;
            }
            float* dst = which++ == 0 ? a.data() : b.data();
            auto* fwd = ws->forward(werr);
            both = both && fwd && fwd->copy_logits(dst, werr);
        }
        check(both, (std::to_string(wide.size()) + " tokens run through each of the two formats").c_str());
        double sq = 0.0, sd = 0.0, worst = 0.0;
        for (int i = 0; i < vocab; ++i) {
            const double d = (double) a[i] - b[i];
            sq += (double) a[i] * a[i];
            sd += d * d;
            worst = std::max(worst, std::fabs(d));
        }
        const double rms = std::sqrt(sq / vocab), drift = std::sqrt(sd / vocab);
        std::printf("  fp32 vs packed, %d tokens in one window: max |diff| = %.3e, RMS %.3e, logit RMS %.3e\n",
                    (int) wide.size(), worst, drift, rms);
        check(argmax(a) == argmax(b), "the wide packed product picks the same token as the fp32 one");

        // The formats differ by their quantization error, which random weights amplify and nothing here is calibrated
        // to. The same tokens one at a time go through the narrow product (mmvq, up to eight columns), and a
        // causal model cannot tell a window of twelve from twelve windows of one. Run for both formats, so the two axes
        // separate: one format across the two window shapes is the shapes alone, one shape across the formats is the
        // quantization alone. The fp32 pack runs the same fp32 product at either shape, so its two runs differ by the
        // state a window leaves and nothing else - which is the axis the packed comparison cannot separate on its own.
        {
            std::vector<std::vector<float>> narrow;
            for (int which = 0; which < 2; ++which) {
                const std::string pack = which ? std::string(twin) : path;
                basalt::models::glm5next::GlmModel m;
                basalt::core::LoadPlan plan;
                std::vector<std::unique_ptr<basalt::model::ModelSession>> ss;
                basalt::model::LoadRequest lr;
                lr.paths = {pack};
                std::string werr;
                const bool good = m.plan(lr, plan, ss).ok() && basalt::core::Loader{}.run(plan, werr) &&
                                  m.attach(lr, ss).ok() && !ss.empty();
                check(good, which ? "the packed twin opens again for the narrow comparison"
                                  : "the fp32 pack opens again for the narrow comparison");
                if (!good) continue;
                auto* ws = static_cast<basalt::models::glm5next::GlmSession*>(ss[0].get());
                std::vector<float> out(vocab, 0.f);
                for (int t = 0; t < (int) wide.size(); ++t) {
                    const int32_t tok = wide[(size_t) t];
                    basalt::model::DecodeRequest dr;
                    dr.tokens = &tok;
                    dr.n_tokens = 1;
                    dr.pos = t;
                    dr.logits = out.data();  // the last window's logits land here each time
                    const auto r = ws->decode_window(dr);
                    if (!r.ok()) {
                        std::printf("  narrow token %d: %s\n", t, r.message.c_str());
                        break;
                    }
                }
                narrow.push_back(std::move(out));
            }
            if (narrow.size() == 2u) {
                auto drift = [&](const char* what, const std::vector<float>& u, const std::vector<float>& v) {
                    double sd = 0.0, worst = 0.0;
                    for (size_t i = 0; i < u.size(); ++i) {
                        const double d = (double) u[i] - v[i];
                        sd += d * d;
                        worst = std::max(worst, std::fabs(d));
                    }
                    const double r = std::sqrt(sd / u.size());
                    std::printf("  %s: max |diff| = %.3e (RMS %.3e)\n", what, worst, r);
                    return r;
                };
                const std::string n = std::to_string(wide.size());
                const double d_fp32 = drift((n + " tokens, fp32, one window vs one at a time").c_str(), a, narrow[0]);
                const double d_pack = drift((n + " tokens, packed, one window vs one at a time").c_str(), b, narrow[1]);
                drift((n + " tokens, one at a time, fp32 vs packed").c_str(), narrow[0], narrow[1]);
                check(d_fp32 <= 1e-3 * rms + 1e-6,
                      (n + " tokens answer as one window like they do one at a time, unquantized").c_str());
                // One product at both shapes answers to the bit; two products answer within their rounding of each
                // other, which the router's top-k then amplifies into a different expert set.
                check(same_kernel ? d_pack == 0.0 : d_pack < 0.25 * rms + 1e-3,
                      (n + " tokens answer as one window like they do one at a time, packed" +
                       (same_kernel ? std::string(", to the bit")
                                    : std::string(", within the two products' rounding")))
                          .c_str());
            }
        }
    };
    if (const char* twin = std::getenv("GLM5NEXT_TINY_PACK_PACKED"); twin && *twin) {
        const std::vector<int32_t> wide = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};  // past the narrow product's columns
        compare(twin, wide, false);
        compare(twin, std::vector<int32_t>(wide.begin(), wide.begin() + 8), true);  // within them: one kernel, both shapes
    } else {
        std::printf("  SKIP: no GLM5NEXT_TINY_PACK_PACKED twin, so the wide and narrow products are not compared\n");
    }

    // A drafted window is checked one row at a time, so every row owes a pick. A causal model answers row i of a window
    // exactly as it answers the same prefix one token at a time, and that is the only assertion which can tell the rows
    // were read in order: an off-by-one row or a wrong logit stride still answers with a plausible token.
    {
        const std::vector<int32_t> toks = {0, 1, 2};
        std::vector<int32_t> rows(toks.size(), -1);
        int32_t last_pick = -1;
        basalt::model::LoadRequest lr;
        lr.paths = {path};
        basalt::models::glm5next::GlmModel wm;
        basalt::core::LoadPlan wplan;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> wss;
        std::string werr;
        const bool wgood = wm.plan(lr, wplan, wss).ok() && basalt::core::Loader{}.run(wplan, werr) &&
                           wm.attach(lr, wss).ok() && !wss.empty();
        check(wgood, "the pack opens again for the row picks");
        if (wgood) {
            basalt::model::DecodeRequest dr;
            dr.tokens = toks.data();
            dr.n_tokens = (int) toks.size();
            dr.pos = 0;
            dr.row_tokens = rows.data();
            dr.next_token = &last_pick;
            check(wss[0]->decode_window(dr).ok(), "a decode window answers with a pick for each of its rows");
            check(rows.back() == last_pick, "a window's last row's pick is also its next token");
            std::vector<float> lp(rows.size() * basalt::kernels::kLogprobStride), row((size_t) vocab);
            bool same = wss[0]->row_logprobs(0, (int) rows.size(), rows.data(), 2, lp.data()).ok();
            for (size_t t = 0; same && t < rows.size(); ++t)
                same = wss[0]->copy_logits((int) t, row.data()).ok() &&
                       std::fabs(lp[t * basalt::kernels::kLogprobStride] - host_lp(row, rows[t])) < 1e-3;
            check(same, "every row of a window gives its pick's log probability");
            // from a later row, and the likeliest id beside it: a greedy window's pick
            int32_t first_id = -1;
            same = rows.size() > 1 &&
                   wss[0]->row_logprobs(1, (int) rows.size() - 1, rows.data() + 1, 1, lp.data()).ok() &&
                   wss[0]->copy_logits(1, row.data()).ok() && std::fabs(lp[0] - host_lp(row, rows[1])) < 1e-3;
            std::memcpy(&first_id, &lp[2], sizeof(first_id));
            check(same && first_id == rows[1], "a read from a later row gives that row's values");

            std::vector<int32_t> steps;
            basalt::models::glm5next::GlmModel sm;
            basalt::core::LoadPlan splan;
            std::vector<std::unique_ptr<basalt::model::ModelSession>> sss;
            std::string serr;
            const bool sgood = sm.plan(lr, splan, sss).ok() && basalt::core::Loader{}.run(splan, serr) &&
                               sm.attach(lr, sss).ok() && !sss.empty();
            check(sgood, "the pack opens again for the same prefixes one at a time");
            if (sgood) {
                for (size_t t = 0; t < toks.size(); ++t) {
                    basalt::model::DecodeRequest sr;
                    sr.tokens = &toks[t];
                    sr.n_tokens = 1;
                    sr.pos = (int64_t) t;
                    int32_t one = -1;
                    sr.next_token = &one;
                    if (!sss[0]->decode_window(sr).ok()) break;
                    steps.push_back(one);
                }
                check(steps.size() == toks.size(), "each prefix ran on its own");
                for (size_t t = 0; t < steps.size() && t < rows.size(); ++t)
                    check(steps[t] == rows[t],
                          ("row " + std::to_string(t) + " of the window picks what the same prefix picks alone")
                              .c_str());
            }
        }
    }

    // --- PromptMoe end-to-end (T > kExpertRows): exercises overlapped router ids D2H, zero-copy VRAM experts,
    //     mixed VRAM + RAM staging (diag_tier_vram), and both staged and ring paths (with multi-chunk ring reuse).
    {
        const std::vector<int32_t> ptoks = {0, 1, 2, 0, 2, 1, 1, 0, 2, 2, 1, 0, 0, 2, 1, 2};
        auto run_prompt = [&](int diag_vram, bool use_ring, std::vector<float>& out, std::vector<float>& out2,
                              bool& saw_ring, bool& closed_ring) {
            basalt::models::glm5next::GlmModel pm;
            basalt::core::LoadPlan pplan;
            std::vector<std::unique_ptr<basalt::model::ModelSession>> pss;
            basalt::model::LoadRequest lr;
            lr.paths = {path};
            if (diag_vram > 0) lr.diag_tier_vram = diag_vram;
            std::string perr;
            if (!pm.plan(lr, pplan, pss).ok() || !basalt::core::Loader{}.run(pplan, perr) ||
                !pm.attach(lr, pss).ok() || pss.empty())
                return false;
            auto* ps = static_cast<basalt::models::glm5next::GlmSession*>(pss[0].get());
            basalt::model::PrefillRequest pre;
            pre.tokens = ptoks.data();
            pre.n_tokens = (int) ptoks.size();
            pre.pos = 0;
            pre.total_tokens = use_ring ? 1024 : 0;
            if (!ps->prefill_chunk(pre).ok()) return false;
            auto* pf = ps->forward(perr);
            if (!pf || !pf->prompt_moe()) return false;
            saw_ring = pf->prompt_moe()->ring_on();
            out.assign((size_t) vocab, 0.f);
            if (!pf->copy_logits(out.data(), perr)) return false;
            if (use_ring) {
                basalt::model::PrefillRequest pre2 = pre;
                pre2.pos = (int64_t) ptoks.size();
                if (!ps->prefill_chunk(pre2).ok()) return false;
                out2.assign((size_t) vocab, 0.f);
                if (!pf->copy_logits(out2.data(), perr)) return false;
                ps->end_prompt();
                closed_ring = !pf->prompt_moe()->ring_on();
            } else {
                closed_ring = true;
            }
            return true;
        };

        std::vector<float> st_vram, st_mix, rg_vram, rg_mix, rg_vram2, rg_mix2, unused;
        bool sr1 = false, sr2 = false, sr3 = false, sr4 = false;
        bool cr1 = false, cr2 = false, cr3 = false, cr4 = false;
        check(run_prompt(0, false, st_vram, unused, sr1, cr1), "PromptMoe staged all-VRAM runs (T=16)");
        check(run_prompt(8, false, st_mix, unused, sr2, cr2), "PromptMoe staged mixed VRAM/RAM runs (T=16)");
        check(run_prompt(0, true, rg_vram, rg_vram2, sr3, cr3), "PromptMoe ring all-VRAM runs (2x16)");
        check(run_prompt(8, true, rg_mix, rg_mix2, sr4, cr4), "PromptMoe ring mixed VRAM/RAM runs (2x16)");
        check(!sr1 && !sr2 && cr1 && cr2, "short prompt stays on staged path");
        check(sr3 && sr4 && cr3 && cr4, "long prompt opens ring for chunks and end_prompt closes it");
        if (st_vram.size() == (size_t) vocab && st_mix.size() == (size_t) vocab &&
            rg_vram.size() == (size_t) vocab && rg_mix.size() == (size_t) vocab) {
            check(all_finite(st_vram) && all_finite(st_mix) && all_finite(rg_vram) && all_finite(rg_mix) &&
                      all_finite(rg_vram2) && all_finite(rg_mix2),
                  "PromptMoe staged and ring logits are finite");
            check(std::memcmp(st_vram.data(), st_mix.data(), (size_t) vocab * sizeof(float)) == 0,
                  "PromptMoe staged all-VRAM and mixed VRAM/RAM match bitwise");
            check(std::memcmp(rg_vram.data(), rg_mix.data(), (size_t) vocab * sizeof(float)) == 0,
                  "PromptMoe ring all-VRAM and mixed VRAM/RAM match bitwise");
            check(std::memcmp(rg_vram2.data(), rg_mix2.data(), (size_t) vocab * sizeof(float)) == 0,
                  "PromptMoe ring chunk 2 all-VRAM and mixed VRAM/RAM match bitwise");
            double sd = 0.0, sq = 0.0;
            for (int i = 0; i < vocab; ++i) {
                const double d = (double) st_vram[(size_t) i] - (double) rg_vram[(size_t) i];
                sd += d * d;
                sq += (double) st_vram[(size_t) i] * (double) st_vram[(size_t) i];
            }
            const double rel = std::sqrt(sd / std::max(sq, 1e-30));
            check(rel < 1e-5 && argmax(st_vram) == argmax(rg_vram),
                  "PromptMoe staged and ring paths agree on T=16 logits");
        }
    }

    // The public start currently owns one slot; a second same-model session exercises the copy contract directly.
    {
        std::string ce;
        auto copy = basalt::models::glm5next::make_session_impl(model, sess->caches().dims(), sess->context(), 1, ce);
        check(copy != nullptr, "a second session of the loaded model allocates");
        const int count = (int) std::min<uint64_t>(17, sess->context() / 2);
        std::vector<int32_t> tokens((size_t) count);
        for (int i = 0; i < count; ++i) tokens[(size_t) i] = i % vocab;
        basalt::model::PrefillRequest p;
        p.tokens = tokens.data();
        p.n_tokens = p.total_tokens = count;
        bool ready = copy && count >= 2 && sess->prefill_chunk(p).ok();
        sess->end_prompt();
        p.n_tokens = p.total_tokens = std::min(3, count);
        ready = ready && copy->prefill_chunk(p).ok();
        if (copy) copy->end_prompt();
        check(ready, "copy source and occupied destination prefill");
        if (ready) {
            basalt::core::RunningState state;
            ready = sess->running_state(count, true, state).ok();
            std::vector<uint8_t> bytes(state.bytes());
            if (!state.head.empty()) std::memcpy(bytes.data(), state.head.data(), state.head.size());
            ready = ready && basalt::core::running_copy_out(state, bytes.data(), ce);
            check(ready, "the source checkpoint saves before copying");
            check(!copy->can_copy_cells_from(*copy, count) && !copy->can_copy_cells_from(*sess, -1) &&
                  !copy->can_copy_cells_from(*sess, count + 1) &&
                  !copy->can_copy_cells_from(*sess, (int64_t) sess->context() + 1), "invalid copy owners and extents are refused");
            std::vector<basalt::core::ConversationKv> beyond;
            check(!sess->save_cells(beyond, count + 1).ok(), "RAM snapshots cannot read mapped but uncomputed cells");
            ready = ready && copy->can_copy_cells_from(*sess, count) && copy->copy_cells_from(*sess, count).ok();
            basalt::core::RunningState to;
            ready = ready && copy->running_state(count, false, to).ok() && to.bytes() == bytes.size() &&
                    basalt::core::running_copy_in(to, bytes.data(), ce) && copy->running_restored(count, bytes.data()).ok();
            check(ready, "positional and running state copy into an occupied session");
            if (ready) {
                std::vector<basalt::core::ConversationKv> a, b;
                check(sess->save_cells(a, count).ok() && copy->save_cells(b, count).ok() && basalt::test::same_cells(a, b),
                      "target and drafter latents and pooled keys copy bit for bit");
                basalt::core::RunningState after;
                bool same_state = copy->running_state(count, true, after).ok();
                std::vector<uint8_t> copied(after.bytes());
                if (!after.head.empty()) std::memcpy(copied.data(), after.head.data(), after.head.size());
                same_state = same_state && basalt::core::running_copy_out(after, copied.data(), ce);
                check(same_state && copied == bytes, "copied recurrent and pending-pool checkpoint bytes are identical");
                check(basalt::test::same_drafts(*sess, *copy, 0, count, ce),
                      "the copied predecessor hidden supports an immediate identical draft");
                const auto restore_at = [&](basalt::model::ModelSession& target) {
                    basalt::core::RunningState restored;
                    return target.running_state(count, false, restored).ok() && restored.bytes() == bytes.size() &&
                           basalt::core::running_copy_in(restored, bytes.data(), ce) &&
                           target.running_restored(count, bytes.data()).ok();
                };
                std::vector<uint8_t> bad = bytes;
                bad[0] = 0;
                check(!copy->running_restored(count, bad.data()).ok(), "an invalid drafter checkpoint is refused");
                check(copy->restore_cells(a, count).ok() && restore_at(*copy) &&
                      basalt::test::same_drafts(*sess, *copy, 0, count, ce),
                      "RAM cells and the saved predecessor restore the immediate draft exactly");
                int32_t anchor = 0, picked[2]{};
                basalt::model::ModelSession* both[] = {sess, copy.get()};
                for (int i = 0; i < 2; ++i) {
                    basalt::model::DecodeRequest d;
                    d.tokens = &anchor;
                    d.n_tokens = 1;
                    d.pos = count;
                    d.next_token = picked + i;
                    check(both[i]->decode_window(d).ok(), "the copied prefix runs its first verifier row");
                    const int kept = 1;
                    check(both[i]->decode_kept(both + i, &kept, 1).ok(), "the verifier row commits");
                }
                check(picked[0] == picked[1], "copied prefix picks the same first token");
                check(basalt::test::same_drafts(*sess, *copy, picked[0], count + 1, ce),
                      "the copied persistent drafter latents produce identical drafts and confidence bits");
                double max_delta = 0;
                check(basalt::model::same_continuation(*sess, *copy, picked[0], count + 1, 8, vocab, ce, true, &max_delta) && max_delta == 0,
                      "copied continuation tokens, logits and full log-softmax probabilities are identical");
                check(copy->can_copy_cells_from(*sess, count) && copy->copy_cells_from(*sess, count).ok() &&
                      restore_at(*sess) && restore_at(*copy) && basalt::test::same_drafts(*sess, *copy, 0, count, ce),
                      "an earlier checkpoint recovers its own predecessor after both sessions advanced");
                check(basalt::model::same_continuation(*sess, *copy, 0, count, 8, vocab, ce, true, &max_delta) && max_delta == 0,
                      "the earlier copied checkpoint continues with identical tokens, logits and probabilities");
            }
        }
        if (!ce.empty()) std::printf("  session copy: %s\n", ce.c_str());
    }

    if (g_failures != 0) {
        std::printf("FORWARD: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("FORWARD: ok (%d vocab, structure and finiteness only - not output quality)\n", vocab);
    return 0;
}
