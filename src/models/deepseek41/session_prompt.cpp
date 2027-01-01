// src/models/deepseek41/session_prompt.cpp - Session prompt prefill: chunks, images, embeddings, the prompt path open and close, and the feature taps.
#include "basalt/core/lab_clock.hpp"
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// lab: where a prompt's time goes besides its layers, one line a chunk
struct LabLaps {
    std::chrono::steady_clock::time_point at = std::chrono::steady_clock::now();
    std::string text;
    void lap(const char* name) {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - at).count();
        at = now;
        char b[64];
        std::snprintf(b, sizeof b, "%s%s %.0f", text.empty() ? "" : ", ", name, ms);
        text += b;
    }
    void room(const DsModel& m, int cards) {   // MiB free on each card
        for (int c = 0; c < cards; ++c) {
            uint64_t f = 0, t = 0;
            std::string w;
            if (core::device_memory(m.card_device(c), f, t, w)) text += (c ? "/" : " [") + std::to_string(f >> 20) + (c + 1 == cards ? " MiB free]" : "");
        }
        at = std::chrono::steady_clock::now();
    }
    void say(int n) const {
        lab::PromptClock& c = lab::PromptClock::get();
        basalt::log::info("basalt deepseek41", "lab prompt of %d tokens, ms: %s; of it waiting for the routing %.0f, for a stage %.0f, for the drive %.0f (%ld of %ld experts, %.1f GB at %.2f GB/s; read ahead %ld, used %ld)", n, text.c_str(),
                          c.ids, c.stage, c.read, c.blobs, c.used, 1e-3 * c.mb, c.read > 0 ? c.mb / c.read : 0.0, c.ahead, c.ahead_used);
        static const char* const path = std::getenv("LAB_LOG");   // the same numbers in a file: the server keeps an engine's lines to itself
        if (std::FILE* const f = path != nullptr && *path != 0 ? std::fopen(path, "a") : nullptr; f != nullptr) {
            std::fprintf(f, "%d tokens: %s | routing %.0f, stage %.0f, drive %.0f ms: %ld of %ld experts, %.1f GB; read ahead %ld, used %ld; crossed ahead %ld, used %ld; planning %.0f, the processor %ld experts, %ld rows, inputs %.0f, computing %.0f, waited for %.0f ms\n", n, text.c_str(), c.ids, c.stage, c.read, c.blobs, c.used, 1e-3 * c.mb, c.ahead, c.ahead_used, c.up,
                         c.up_used, c.plan, c.cpu_experts, c.cpu_rows, c.cpu_in, c.cpu_run, c.join);
            std::fclose(f);
        }
        c = {};
    }
};

static std::string lab_closed;   // lab: the parts of the last prompt's end
void lab_trace_mark(int tokens);   // lab: ops_kernels_lab.cpp

// lab: LAB_PROMPT_TIGHT=MiB: a prompt's workspaces hold its own rows instead of the next power of two, and this much stays free beside
// them instead of 1.25 GiB. The cards' experts give up that much less, which the reply would read again. -1: as before
static int64_t lab_tight() {
    static const int64_t mib = [] { const char* v = std::getenv("LAB_PROMPT_TIGHT"); return v != nullptr ? (int64_t) std::atoll(v) : (int64_t) -1; }();
    return mib;
}
// lab: LAB_STEP_PROMPT=N: a prompt of at most N new tokens runs through decode windows (8 tokens a step). They need no workspaces, so no
// expert leaves the cards for them, the look ahead works, and what they read stays for the reply
static int lab_step_prompt() {
    static const int n = [] { const char* v = std::getenv("LAB_STEP_PROMPT"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}
// lab: whether a card really gives another 32 MiB. The one with the screen calls 125 MiB free that it never gives (the other one here
// 4 MiB): when a prompt's workspaces had just fitted, the read's first kernel found nothing left and ended the engine
static bool lab_gives_more(int device) {
    const core::OnDevice here(device);
    void* p = nullptr;
    const bool ok = cudaMalloc(&p, 32ull << 20) == cudaSuccess;
    if (ok) cudaFree(p);
    return ok;   // make_prefill_fit clears the error of a refusal
}
static int lab_own_chunk(int tokens, bool split) { return std::clamp((tokens + 63) / 64 * 64, prefillp::least_chunk(), prefillp::max_chunk(split)); }

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    settle();   // lab: LAB_PIPE
    if (!can_resume(r.pos, r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0))) return {model::Status::Error, kSkippedRows};
    sync_rewind(r.pos);
    settle_tier();
    {
        std::string fe;
        if (!flush_features(r.pos, fe)) return {model::Status::Error, fe};
    }
    if (!in_prompt_ || r.pos == 0) {
        forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
        reopen_plan_ = 0;
    }
    in_prompt_ = r.more;
    reply_from_ = -1;   // lab
    if (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt) {
        std::string err;
        const int batched = r.n_tokens;
        // a read closed between chunks for the windows reopens for its remaining tokens, so a short
        // trailing remainder stays on the short-prompt path beside the warm VRAM tier instead of re-lending it
        const int prev_plan = reopen_plan_;
        const int plan_tokens = prefillp::plan_chunk_tokens(reopen_plan_, r.total_tokens, r.n_tokens, r.more);
        reopen_plan_ = 0;
        // a final short tail after a yield boundary runs decode windows on the whole tier
        // instead of reopening a prompt workspace just for a handful of tokens
        const int step_tail = m_.prompt_dims().stq_dq_bytes > 0 ? kStqStepTailTokens : kStepTailTokens;
        if (!prefill_ && !r.more && std::max(r.total_tokens, r.n_tokens) <= lab_step_prompt()) {
            LabLaps laps;
            if (!ensure_positions(r.pos + r.n_tokens, err)) return prompt_failed(err);
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
            in_prompt_ = false;
            laps.lap("windows");
            laps.say(r.n_tokens);
            return {};
        }
        if (!prefill_ && !r.more && r.n_tokens < step_tail && std::max(prev_plan, plan_tokens) >= kLendTierTokens) {
            if (!ensure_positions(r.pos + r.n_tokens, err)) return prompt_failed(err);
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
            return {};
        }
        {
            const auto hand = [&] {   // lab: the different experts at hand on each card and in its RAM
                std::string t, he;
                for (int c = 0; c < nc_; ++c)
                    if (const core::ExpertTier* tc = op_[(size_t) c]->expert_tier(he)) {
                        int hot = 0;
                        const int64_t n = tc->lab_at_hand(&hot);
                        t += (t.empty() ? "" : "+") + std::to_string(n) + " (" + std::to_string(hot) + "%)";
                    }
                return t;
            };
            wide_ = r.rows_after < 0;
            LabLaps laps;
            laps.text = "at hand " + hand();
            if (plan_tokens > prefillp::kShortPrompt) release_short_prompt();
            const bool kept = open_prompt_path(plan_tokens);
            laps.lap("open");
            laps.room(m_, nc_);
            if (!kept && plan_tokens >= kLendTierTokens && !prefill_) lend_tiers(prefill_lend_bytes(plan_tokens), narrow_less(plan_tokens));   // (with the workspaces there, a further piece would lend their size once more: 5.4 and 3.0 GiB of the cards lay idle)
            laps.lap("lend");
            // the caches take their memory before the prompt workspaces do
            if (!ensure_positions(r.pos + r.n_tokens, err)) return positions_failed(err);
            laps.lap("positions");
            if (!prefill_ && !make_prefill_fit(plan_tokens, err)) {
                // a long context's caches left no room: a short prompt/tail runs decode windows
                // beside the hot VRAM tier without lending it; a longer read borrows the tier's memory
                if (r.n_tokens < step_tail) {
                    if (short_prompt_) {
                        short_prompt_ = false;
                        if (!r.more) in_prompt_ = false;
                    } else {
                        close_prompt_path(/*reset_prompt=*/!r.more);
                    }
                    if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                        in_prompt_ = false;
                        return {model::Status::Error, err};
                    }
                    return {};
                }
                err.clear();
                short_prompt_ = false;
                lend_tiers(prefill_lend_bytes(plan_tokens), narrow_less(plan_tokens));
                if (!make_prefill_fit(plan_tokens, err, /*lent=*/true)) {
                    err.clear();
                    lend_tiers();
                    if (!make_prefill_fit(plan_tokens, err, /*lent=*/true)) return prompt_no_room(err);
                }
            }
            laps.lap("workspace");
            laps.text += " at hand " + hand();
            laps.room(m_, nc_);
            if (split_ && prefillp::shares()) prefill_->open_split_shares(plan_tokens, /*allow_skip=*/r.rows_after >= 0);
            tap_features();
            kv_valid_ = std::min(kv_valid_, r.pos);
            take_soon(false);
            laps.lap("shares");
            laps.room(m_, nc_);
            lab_trace_mark(r.n_tokens);
            if (!prefill_->run(r.tokens, batched, r.pos, r.rows_after, hist_, err, r, r.next_tokens, r.next_n))
                return prompt_failed(err);
            laps.lap("run");
            laps.room(m_, nc_);
            take_soon(true);
            kv_valid_ = (int64_t) hist_.size();
            say_state("alone");
            if (prefill_->left_rows()) whole_from_ = prefillp::whole_from(r.pos + r.n_tokens + r.rows_after, kWindow);
            if (!r.more) {
                close_prompt_path();
            } else if (r.between) {   // the windows run on the whole tier between the chunks
                reopen_plan_ = plan_tokens;
                close_prompt_path(/*reset_prompt=*/false);
            }
            laps.lap("close");
            if (!lab_closed.empty()) laps.text += " (" + lab_closed + ")", lab_closed.clear();
            laps.text += " at hand " + hand();
            laps.room(m_, nc_);
            laps.say(r.n_tokens);
        }
        return {};
    }
    // a short tail of a read in chunks takes the decode path on the whole tier, as after a read that closed for the windows
    if (prefill_ && !short_prompt_) close_prompt_path(/*reset_prompt=*/false);
    {
        std::string err;
        if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
            in_prompt_ = false;
            return {model::Status::Error, err};
        }
    }
    return {};
}

// lab: LAB_ROWS_SOON=1: the word table's rows of a text are asked for when its request arrives, not when the pass begins: 48 small reads a token, half a second for 3,000 tokens. The
// reader keeps them (its cache of rows), where the pass finds them.
void Session::prefill_soon(const int32_t* ids, int64_t from, int64_t to) {
    settle();   // lab: LAB_PIPE
    static const bool on = [] { const char* v = std::getenv("LAB_ROWS_SOON"); return v != nullptr && v[0] == '1'; }();
    const EngramInfo& en = m_.pack().engram;
    const int n = (int) std::min<int64_t>(to - from, 8192), cols = en.hash.n_cols(), np = en.hash.n_gram - 1;
    if (!on || en.layers.empty() || n < 32 || np > 8) return;
    take_soon(true);
    int32_t prev[8] = {0};
    for (int j = 0; j < np; ++j)
        if (const int64_t q = from - np + j; q >= 0) prev[j] = ids[q];
    const size_t one = (size_t) n * (size_t) cols;
    std::vector<int32_t> id(one);
    std::vector<uint32_t> rows(one);
    soon_raw_.resize(one * en.row_bytes * en.layers.size());
    for (size_t k = 0; k < en.layers.size(); ++k) {
        engram_hash(en.hash, (int) k, ids + from, n, from, from == 0 ? nullptr : prev, id.data());
        rows.assign(id.begin(), id.end());
        soon_.push_back(m_.engram_reader().issue(rows.data(), rows.size(), soon_raw_.data() + k * one * en.row_bytes));
    }
}

void Session::take_soon(bool all) {
    std::string ignored;
    for (size_t k = 0; k < soon_.size(); ++k)
        if (soon_[k].id && (all || k == 0 || m_.engram_reader().ready(soon_[k]))) m_.engram_reader().collect(soon_[k], ignored), soon_[k] = {};
    if (!all) return;
    soon_.clear();
    std::vector<uint8_t>().swap(soon_raw_);
}

// lab: LAB_STATE=file: sums over what each layer keeps of the text read so far (window / compressed rows / open group)
void Session::say_state(const char* how) {
    static const char* const path = std::getenv("LAB_STATE");
    std::FILE* const f = path != nullptr && *path != 0 ? std::fopen(path, "a") : nullptr;
    if (f == nullptr) return;
    for (int c = 0; c < nc_; ++c)
        std::fprintf(f, "%s %lld card %d:%s\n", how, (long long) hist_.size(), c, op_[(size_t) c]->lab_state((int64_t) hist_.size()).c_str());
    std::fclose(f);
}

// lab: the prompt parts of several conversations in one pass (Prefill::run_parts), on this session's workspaces. Each keeps its caches, history and drafter rows, and what the experts
// compute for a row does not depend on the rows beside it.
model::Result Session::prefill_group(model::ModelSession* const* ss, const model::PrefillRequest* rq, int n) {
    settle();   // lab: LAB_PIPE
    std::vector<Session*> s((size_t) n);
    int total = 0;
    std::string err;
    LabLaps laps;
    for (int i = 0; i < n; ++i) {
        s[(size_t) i] = static_cast<Session*>(ss[i]);
        Session& c = *s[(size_t) i];
        if (!c.can_resume(rq[i].pos, rq[i].pos + rq[i].n_tokens + std::max<int64_t>(rq[i].rows_after, 0))) return {model::Status::Error, kSkippedRows};
        c.sync_rewind(rq[i].pos);
        if (!c.flush_features(rq[i].pos, err)) return {model::Status::Error, err};
        c.in_prompt_ = false;
        c.reopen_plan_ = 0;
        c.reply_from_ = -1;
        for (int k = 0; k < nc_; ++k) cudaStreamSynchronize(c.stream_on(k));   // its caches are read on this session's streams from here on
        total += rq[i].n_tokens;
    }
    settle_tier();
    forget_tier_use();
    wide_ = true;
    if (total > prefillp::kShortPrompt) release_short_prompt();
    open_prompt_path(total);
    if (total >= kLendTierTokens) lend_tiers(prefill_lend_bytes(total), narrow_less(total));
    for (int i = 0; i < n; ++i)
        if (!s[(size_t) i]->ensure_positions(rq[i].pos + rq[i].n_tokens, err)) return positions_failed(err);
    if (!prefill_ && !make_prefill_fit(total, err)) {
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(total), narrow_less(total));
        if (!make_prefill_fit(total, err, /*lent=*/true)) {
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(total, err, /*lent=*/true)) return prompt_no_room(err);
        }
    }
    laps.lap("workspace");
    laps.room(m_, nc_);
    if (split_ && prefillp::shares()) prefill_->open_split_shares(total, /*allow_skip=*/false);
    std::vector<PrefillPart> parts((size_t) n);
    for (int i = 0; i < n; ++i) {
        PrefillPart& p = parts[(size_t) i];
        Session& c = *s[(size_t) i];
        for (int k = 0; k < 2; ++k) p.ops[k] = c.op_[(size_t) (nc_ > 1 ? k : 0)].get();
        p.tokens = rq[i].tokens;
        p.n = rq[i].n_tokens;
        p.pos0 = rq[i].pos;
        p.hist = &c.hist_;
        if (c.drafter_) p.tap = c.layer_tap(), p.done = c.chunk_tap();
        c.take_soon(false);
    }
    if (!prefill_->run_parts(parts, err, rq[0])) return prompt_failed(err);
    laps.lap("run");
    for (int i = 0; i < n; ++i) {
        Session& c = *s[(size_t) i];
        c.take_soon(true);
        c.kv_valid_ = (int64_t) c.hist_.size();
        if (parts[(size_t) i].left) c.whole_from_ = prefillp::whole_from(rq[i].pos + rq[i].n_tokens, kWindow);
        c.say_state("together");
    }
    close_prompt_path();
    laps.lap("close");
    laps.room(m_, nc_);
    laps.say(total);
    basalt::log::info("basalt deepseek41", "lab group read: %d conversations, %d tokens in one pass", n, total);
    return {};
}

model::Result Session::prepare() {
    settle();   // lab: LAB_PIPE
    std::string e;
    // Allocate small pinned staging (CardScratch, h_x, h_rows) for every card before any card's ExpertTier pins host RAM.
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->ensure_staging(e)) return {model::Status::Error, e};
    if (nc_ > 1) {
        std::vector<int> open_cards;
        std::vector<std::shared_ptr<core::ExpertTier>> built;
        std::vector<core::ExpertTier::SplitStage> stages;
        for (int c = 0; c < nc_; ++c) {
            if (!op_[(size_t) c] || m_.shared_tier(c).tier) continue;
            open_cards.push_back(c);
            built.push_back(std::make_shared<core::ExpertTier>(m_.tier_spec(c)));
            stages.push_back({built.back().get(), m_.tier_reserve(c), m_.shared_tier(c).h_rows, m_.card_device(c)});
        }
        if (!stages.empty()) {
            core::LoadPlan* reads = m_.planning();
            if (reads == nullptr)
                return {model::Status::Error, "deepseek41: the expert tier opens only while the model starts"};
            core::PeerExperts::set_capacity((int64_t) m_.batch_rows() * g_.n_used);
            if (!core::ExpertTier::open_split(stages, *reads, e)) return {model::Status::Error, e};
            for (size_t i = 0; i < open_cards.size(); ++i) m_.shared_tier(open_cards[i]).tier = std::move(built[i]);
        }
    }
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->expert_tier(e) && !e.empty()) return {model::Status::Error, e};
    return {};
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->turn_bytes();
    return n;
}

void Session::end_prompt() {
    settle();   // lab: LAB_PIPE
    in_prompt_ = false;
    reply_from_ = -1;   // lab
    reopen_plan_ = 0;
    last_drawn_.drawn = false;
    has_sampling_ = false;
    if (prefill_) {
        prefill_->cancel_ahead();
        close_prompt_path();
    }
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (bias == nullptr) {   // no bias to upload, so no card to reach
        draws_.set_bias(nullptr, nullptr, e);
        return {};
    }
    ToCard hc(*this, head_);   // the bias rides the head card's stream into its draw
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, e};
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    settle();   // lab: LAB_PIPE
    std::string err;
    core::OnDevice here(m_.card_device(0));   // the encoder runs on the run's first card
    core::ExpertTier* t0 = op_[(size_t) 0] ? op_[(size_t) 0]->expert_tier(err) : nullptr;
    if (!image_) {   // this slot's image buffers, filled per request
        image_ = t0 ? m_.prompt_host().take_image() : nullptr;
        if (!image_) return {model::Status::Error, err.empty() ? "deepseek41: no image buffers for this slot" : err};
    }
    vision::Image& img = image_->picture;
    if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, err};
    // The encoder's weights and this picture's work buffers go above the VRAM reserve: in what the tier's extra copies
    // leave, else in the room of all its copies; images_done gives it back. The room is read on the encoder's card.
    const auto above_floor = [&] {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
        return !t0 || free_b >= t0->free_floor();
    };
    const auto lend = [&] {
        if (!t0) return false;
        cudaStreamSynchronize(stream_on(0));
        t0->lend_all();
        return true;
    };
    if (!vis_) {
        release_short_prompt();
        cudaStreamSynchronize(stream_on(0));
        vis_borrowed_ = true;
        if (t0) t0->shrink();
        vision::Mmproj mp;
        if (!m_.open_mmproj(mp, err)) { images_done(); return {model::Status::Error, err}; }
        vis_ = std::make_unique<VisionEncoder>();
        bool loaded = vis_->init(mp, m_.vision_blas(), err);
        if (!loaded && lend()) {
            vis_ = std::make_unique<VisionEncoder>();
            err.clear();
            loaded = vis_->init(mp, m_.vision_blas(), err);
        }
        if (!loaded) { images_done(); return {model::Status::Error, err}; }
        vis_merge_ = mp.hp().merge;
        vis_min_pixels_ = mp.hp().min_pixels;
    }
    const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
    bool room = vis_->reserve(pl, err) && above_floor();
    if (!room && lend()) {
        err.clear();
        room = vis_->reserve(pl, err) && above_floor();
    }
    if (!room) {
        if (err.empty()) err = "not enough free device memory for the image encoder above the VRAM reserve";
        images_done();
        return {model::Status::Error, err};
    }
    std::vector<float>& patches = image_->patches;
    image_patches(img, pl, patches);
    if (!vis_->encode(patches, pl, rows, err)) { images_done(); return {model::Status::Error, err}; }
    n_rows = pl.n_tokens();
    grid = {};                                  // rows stand as a sequence; the canvas still tells what was kept
    grid.w = pl.width;
    grid.h = pl.height;
    return {};
}

void Session::images_done() {
    if (image_) {   // the picture's decode and patch rows leave with the request
        std::vector<uint8_t>().swap(image_->picture.rgb);
        std::vector<float>().swap(image_->patches);
    }
    if (!vis_borrowed_) return;
    vis_borrowed_ = false;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    vis_.reset();
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) {
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow_start();
        }
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->grow_finish();
    }
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks& callbacks) {
    settle();   // lab: LAB_PIPE
    // No stop is given here: only an unsafe rewind is refused. whole_from_ stays across the picture, also when the read gives
    // way again before the text after it.
    if (!can_resume(pos, std::numeric_limits<int64_t>::max())) return {model::Status::Error, kSkippedRows};
    sync_rewind(pos);
    settle_tier();
    std::string err;
    if (n_rows > prefillp::kShortPrompt) release_short_prompt();
    if (!in_prompt_ || pos == 0) forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
    reopen_plan_ = 0;
    in_prompt_ = true;   // keep prompt state across text -> image -> text so trailing text chunks do not forget mid-prompt
    reply_from_ = -1;   // lab
    wide_ = true;
    open_prompt_path(n_rows);
    if (!ensure_positions(pos + n_rows, err)) return positions_failed(err);
    if (!prefill_ && !make_prefill_fit(n_rows, err)) {
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(n_rows), narrow_less(n_rows));
        if (!make_prefill_fit(n_rows, err, /*lent=*/true)) {
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(n_rows, err, /*lent=*/true)) return prompt_no_room(err);
        }
    }
    if (split_ && prefillp::shares()) prefill_->open_split_shares(n_rows, /*allow_skip=*/false);
    tap_features();
    kv_valid_ = std::min(kv_valid_, pos);
    if (!prefill_->run_embeddings(rows, n_rows, pos, hist_, err, callbacks)) return prompt_failed(err);
    kv_valid_ = (int64_t) hist_.size();
    close_prompt_path(/*reset_prompt=*/false);
    return {};
}

// ---- the KV pool (model/adapter.hpp): each card's compressed caches back from that card's pool (DsModel::kv_pool)
model::Result Session::kv_back(int64_t positions) {
    if (positions > m_.context()) return {model::Status::Refused, "deepseek41: positions past the context"};
    std::string e;
    if (ensure_positions(positions, e)) return {};
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return {model::Status::Refused, e};
    return {model::Status::Error, e};
}

// The prompt path's workspaces and the expert tier share the card. The tier opens first; the workspaces size to
// the free memory beside it. Once a prompt has run they are released and the tier takes the memory as extra slots,
// which it gives back before the next prompt allocates them again.
// The prompt workspaces for the largest chunk the free memory carries (a long context's caches have taken part of
// the card). The estimate picks the first size to try, and the free memory left after the allocation confirms it.
bool Session::make_prefill_fit(int tokens, std::string& err, bool lent) {
    // One session at a time holds the short-prompt workspace bound to its ops/streams. Rebind the shared
    // Prefill + AttnBatch directly when switching slots so short prompts avoid cudaFree/cudaMalloc churn.
    void*& holder = m_.short_prompt_holder();
    if (holder && holder != this) static_cast<Session*>(holder)->detach_short_prompt();
    if (m_.shared_prefill() && prefillp::short_prefill_reusable(short_prompt_, m_.shared_prefill()->capacity(), tokens)) {
        LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
        void* sts[2] = {stream_on(0), stream_on(head_)};
        if (m_.shared_prefill()->rebind(ops_a, sts, err)) {
            prefill_ = m_.shared_prefill();
            holder = this;
            return true;
        }
        err.clear();
        m_.clear_shared_prefill();
    } else if (m_.shared_prefill()) {
        // Long prompt or cached short workspace too small for `tokens`: release VRAM before planning.
        if (holder == this) holder = nullptr;
        m_.clear_shared_prefill();
    }
    const prefillp::Dims d = m_.prompt_dims();
    // what every card holds is what the chunk gets: a split sizes to the tighter card
    uint64_t free_b = ~0ull, total_b = 0;
    std::string why;
    for (int c = 0; c < nc_; ++c) {
        uint64_t f = 0;
        if (!core::device_memory(m_.card_device(c), f, total_b, why)) {
            err = "deepseek41: cannot read the free device memory: " + why;
            return false;
        }
        free_b = std::min(free_b, c == 1 ? f + narrow_less(tokens) : f);
    }
    // the reserve stays free through the read: the chunk halves to fit above it
    std::string te;
    uint64_t floor_b = 0;
    for (int c = 0; c < nc_; ++c)
        if (const core::ExpertTier* tier = op_[(size_t) c]->expert_tier(te)) floor_b = std::max(floor_b, tier->free_floor());
    const bool beside = short_prompt_;
    const uint64_t margin = std::max(lab_tight() >= 0 ? (uint64_t) lab_tight() << 20 : beside ? prefillp::kShortMargin : prefillp::kMargin, floor_b);
    // a short read keeps its reusable 1024-token workspace when the tiers leave room for it; when they do not,
    // plan for its own size: the chunk this prompt needs may be smaller and still fit beside them, so the run
    // reads it without lending the VRAM expert tier
    int plan_t = beside ? prefillp::kShortChunk : tokens;   // the token count the standing plan was made for
    prefillp::Fit fit = prefillp::plan_chunk(d, free_b, margin, plan_t, prefillp::max_chunk(split_));
    // If the budget changed, let the caller retry without the retained slots before narrowing a chunk.
    const auto* direct = !beside && !split_ ? ops_->expert_tier(te) : nullptr;
    const bool retained = direct && direct->keeping_for_prompt();
    if (retained && fit.chunk < prefillp::plan_chunk(d, UINT64_MAX, 0, plan_t).chunk) return false;
    if (beside && !fit.chunk && tokens < plan_t) {
        plan_t = tokens;
        fit = prefillp::plan_chunk(d, free_b, margin, plan_t, prefillp::max_chunk(split_));
    }
    if (const int own = lab_own_chunk(tokens, split_); lab_tight() >= 0 && tokens <= own && (!fit.chunk || own < fit.chunk || fit.chunk < tokens) &&   // one pass, where it has room: a second one reads most experts again
                                               prefillp::chunk_bytes(d, own, tokens) + margin <= free_b)
        fit.chunk = own, plan_t = tokens;
    else if (prefillp::small() && !lent && tokens <= own && fit.chunk < tokens)   // the tiers are asked for the rest of the room first: every further pass brings its RAM experts over the bus again
        fit.chunk = 0, fit.error = "no room for the prompt in one pass";
    if (!fit.chunk) {
        err = "deepseek41: " + fit.error;
        return false;
    }
    for (int cap = fit.chunk; cap >= prefillp::least_chunk(); cap /= 2) {
        std::string e;
        LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
        void* sts[2] = {stream_on(0), stream_on(head_)};
        prefill_ = split_ ? make_prefill(m_, ops_a, sts, cap, e, wide_) : make_prefill(m_, *op_[0], stream_on(0), cap, e);
        const uint64_t after = prefillp::chunk_bytes(d, cap, plan_t) - prefillp::workspace_bytes(d, cap) + margin;
        bool fits = prefill_ != nullptr;
        for (int c = 0; fits && c < nc_; ++c) {
            uint64_t f = 0;
            std::string w;
            fits = core::device_memory(m_.card_device(c), f, total_b, w) && f >= after && (lab_tight() < 0 || lab_gives_more(m_.card_device(c)));
        }
        if (fits) {
            cudaGetLastError();   // a larger size that did not fit left its error behind
            if (short_prompt_) {
                if (!split_ || wide_ || narrow_rows(m_) >= cap) m_.shared_prefill() = prefill_;   // lab: a narrow one (LAB_NARROW) serves only the read it was made for
                holder = this;
            }
            return true;
        }
        prefill_.reset();
        const cudaError_t left = cudaGetLastError();   // it must not be taken for a fault of the next try's first kernel, which ended the engine
        if (!e.empty()) err = e;
        basalt::log::warn("basalt deepseek41", "the workspaces of a prompt of %d tokens did not fit in chunks of %d: %s (%s), %lld MiB were free", tokens, cap, e.empty() ? "too little stays free" : e.c_str(),
                          cudaGetErrorString(left), (long long) (free_b >> 20));
        if (retained) return false;
        if (prefillp::small() && !lent && tokens <= lab_own_chunk(tokens, split_)) break;   // the tiers are asked first, as above
    }
    if (err.empty()) err = "deepseek41: not enough free device memory for the prompt workspaces";
    return false;
}

uint64_t Session::prefill_lend_bytes(int tokens) const {
    const prefillp::Dims d = m_.prompt_dims();
    int c = prefillp::max_chunk(split_);
    while (c / 2 >= tokens && c / 2 >= prefillp::kMinChunk) c /= 2;
    if (lab_tight() >= 0) return prefillp::chunk_bytes(d, std::min(c, lab_own_chunk(tokens, split_)), tokens) + ((uint64_t) (lab_tight() + 160) << 20);   // the desktop on the first card takes 50 to 150 MiB more at times: a pass cut in two costs far more
    return prefillp::chunk_bytes(d, c, tokens) + prefillp::kMargin + (256ull << 20);
}

// Both cards' tiers, and both cards' caches: a split run asks each card for its own layers.
// When need_bytes > 0 and segmented VMM lending is active, unmap only enough tail segments for the prompt
// workspaces so the remaining hottest experts stay resident in VRAM; fall back to lend_all() otherwise.
// lab: LAB_NARROW: what the second card does not need of the scratch for a prompt of `tokens`
uint64_t Session::narrow_less(int tokens) const {
    if (wide_ || !split_) return 0;
    int c = prefillp::max_chunk(split_);
    while (c / 2 >= tokens && c / 2 >= prefillp::kMinChunk) c /= 2;
    if (lab_tight() >= 0) c = std::min(c, lab_own_chunk(tokens, split_));
    return prefillp::narrow_saving(m_.prompt_dims(), c, narrow_rows(m_));
}

void Session::lend_tiers(uint64_t need_bytes, uint64_t less_second) {
    std::string te;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(te)) {
            if (const uint64_t need = need_bytes - (c == 1 ? std::min(less_second, need_bytes) : 0); need_bytes > 0 && t->partial_lend() && (need == 0 || t->lend(need))) continue;
            t->lend_all();
        }
    }
}

bool Session::ensure_positions(int64_t positions, std::string& err) {
    if (pipe_ && pipe_->live) {   // lab: every window asks; the first card's caches are the other thread's while it runs
        if (positions <= op_[0]->backed_positions() && positions <= op_[(size_t) head_]->backed_positions()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        pipe_wait();
        {   // some tokens more at once: the next ones need not wait
            std::string e;
            const int64_t more = std::min<int64_t>((positions / 256 + 1) * 256, m_.context());
            bool ok = true;
            for (int c = 0; ok && c < nc_; ++c) ok = op_[(size_t) c]->ensure_positions(more, e);
            if (ok) positions = more;
        }
        pipe_->room += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    for (int c = 0; c < nc_; ++c)
        if (!op_[(size_t) c]->ensure_positions(positions, err)) return false;
    return true;
}

// A prompt that cannot run gives its workspaces back and lets the tier take the memory again, so the engine holds
// nothing for it; the request fails with `err` and the next one starts clean. `status` Refused: there was no room
// for it now (the workspaces or the KV pool), and the engine serves on (a batch admission waits for a slot to end).
model::Result Session::prompt_failed(const std::string& err, model::Status status) {
    in_prompt_ = false;
    reopen_plan_ = 0;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    const bool owns_shared = m_.short_prompt_holder() == this || (prefill_ && prefill_ == m_.shared_prefill());
    if (prefill_) {
        prefill_->detach();
        prefill_.reset();
    }
    short_prompt_ = false;
    if (owns_shared) {
        if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        m_.clear_shared_prefill();
    }
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t) continue;
        if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->grow_finish();
    }
    return {status, err};
}

model::Result Session::positions_failed(const std::string& err) {
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return prompt_no_room(err);
    return prompt_failed(err);
}

bool Session::open_prompt_path(int n_tokens) {
    std::string e;
    // the tiers open at their normal size before anything else takes the cards; the workspaces size to what is left
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t || prefill_) return t && t->keeping_for_prompt();
    short_prompt_ = n_tokens <= prefillp::kShortPrompt;   // its workspaces fit beside the copies
    if (short_prompt_) return false;
    // Leave room for the original chunk size and KV growth. A failed fit can still release the whole extension.
    if (!split_ && t->can_keep_for_prompt()) {
        uint64_t free_b = 0, total = 0;
        if (core::device_memory(m_.card_device(0), free_b, total, e) &&
            t->keep_for_prompt(prefill_lend_bytes(n_tokens) + m_.context_bytes(), free_b)) return true;
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->shrink();
    }
    return false;
}

void Session::settle_tier() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->settle();
    }
}

// A prompt starts, which may change the topic: the lookup counts that pick each card's main card victims start
// again (core::ExpertTier::forget_use; the slots keep their experts).
void Session::forget_tier_use() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) {
            t->forget_use();
            if (const char* n = std::getenv("LAB_CHECK_TIER")) t->check_held(std::atoi(n));   // lab
        }
    }
}

void Session::detach_short_prompt() {
    if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
    if (!short_prompt_ && (!prefill_ || prefill_ != m_.shared_prefill())) return;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    if (prefill_) prefill_->detach();
    prefill_.reset();
    short_prompt_ = false;
}

void Session::release_short_prompt() {
    if (void* holder = m_.short_prompt_holder(); holder && holder != this)
        static_cast<Session*>(holder)->detach_short_prompt();
    detach_short_prompt();
    m_.clear_shared_prefill();
}

// A short read's workspaces stay for the next one: the tier planned for them.
void Session::close_prompt_path(bool reset_prompt) {
    if (reset_prompt) in_prompt_ = false;
    std::string e;
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t) return;
    if (short_prompt_) {
        if (prefill_) prefill_->close_split_shares();
        for (int c = 0; c < nc_; ++c) {
            if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->release_peer_reduce();
        }
        if (prefillp::small()) release_short_prompt();   // lab: made for that prompt's size
        return;
    }
    LabLaps laps;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    laps.lap("wait");
    const bool owns_shared = m_.short_prompt_holder() == this || (prefill_ && prefill_ == m_.shared_prefill());
    if (prefill_) {
        prefill_->detach();
        prefill_.reset();
    }
    if (owns_shared) {
        if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        m_.clear_shared_prefill();
    }
    laps.lap("free");
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        tc->release_peer_reduce();
        if (!tc->reclaim(e, /*restore=*/core::ExpertTier::lab_refill())) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tc->grow_start();
        laps.lap(c ? "card 1" : "card 0");
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->grow_finish();
    }
    laps.lap("rest");
    lab_closed = laps.text;
}

// A chunk hands the drafter the target features of its last rows: the window a draft after it attends. Each card
// taps into its own feature rows; the flush assembles the slots across cards (with a split the callback runs on
// the card whose layer tapped, where the resolver stands for that card's rows).
void Session::tap_features() {
    if (!drafter_) return;
    prefill_->layer_tap = layer_tap();
    prefill_->chunk_done = chunk_tap();
}

std::function<void(int, const float*, int, void*)> Session::layer_tap() {
    return [this](int il, const float* x, int T, void* st) {
        const int card = m_.card_of(il);
        if (il == feat_first_on_[(size_t) card] && card == drafter_card_) drafter_->after_staging(st);
        const int slot = drafter_->feature_slot(il);
        if (slot < 0) return;
        tap_rows_ = std::min(T, kDsparkWindow);
        const size_t n = (size_t) g_.n_embd;
        dspark_hc_mean(x + (size_t) (T - tap_rows_) * kHcMult * n, tap_rows_, (int) n,
                       dfeat_on(card) + (size_t) slot * n, drafter_->feature_floats(), st);
    };
}

std::function<bool(int, int64_t, std::string&)> Session::chunk_tap() {
    return [this](int T, int64_t pos0, std::string& err) {
        staged_ = false;
        feat_pos0_ = pos0 + T - tap_rows_;
        feat_n_ = tap_rows_;
        tap_rows_ = 0;
        return flush_features(pos0 + T, err);
    };
}

// The features of the last rows before `upto` (the accepted ones) go to the drafter: on a single card holding the
// drafter, project directly from device memory without a host roundtrip; otherwise read each card's slots to host.
bool Session::flush_features(int64_t upto, std::string& err) {
    if (!drafter_ || !feat_n_) return true;
    const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
    feat_n_ = 0;
    if (staged_) {   // the window's rows were made beside it: the accepted ones move into the rings
        staged_ = false;
        if (drafter_->commit(dwin_, feat_pos0_, q, err)) return true;
        if (!err.empty()) return false;
    }
    if (!q) return true;
    if (!split_ && drafter_->device() == cs_[0].dev) {
        return drafter_->inject_device(dwin_, feat_pos0_, q, dfeat_, stream_, err);
    }
    const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
    if (!split_) {
        if (cudaMemcpyAsync(h_dfeat_, dfeat_, (size_t) q * ff * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
        return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        const float* src = dfeat_on(c);
        const cudaStream_t st = stream_on(c);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != c) continue;
            for (int r = 0; r < q; ++r)
                if (cudaMemcpyAsync(h_dfeat_ + (size_t) r * ff + sl * n, src + (size_t) r * ff + sl * n,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    err = "deepseek41: cannot read the drafter's features";
                    return false;
                }
        }
        if (core::window_sync::host_sync(st) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
    }
    return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
}

}  // namespace basalt::models::deepseek41
