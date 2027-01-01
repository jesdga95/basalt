// src/program/serve/session_request.cpp - a session server request's decode: a window's drafts, its run, the accepts and
// the commit, and the request flow's hooks.
#include "err_line.hpp"
#include "basalt/core/diag_names.hpp"
#include "session_runtime.hpp"
#include "park_mount.hpp"

#include <future>
#include <utility>

namespace basalt::program::serve {

void SessionRequest::decode_state_begin() {
    draws_ = (uint64_t) reply_drawn();
    forced_ = 0;
    n_draft_ = 0;
    n_draft_neural_ = 0;
    hybrid_drafts_ = false;
    drafter_before_ = drafter_after_ = false;
    // the first window takes a draft for each row after its first (fill_drafts), also for the prompt rows of a tail it reads
    drafts_.assign((size_t) std::max<int64_t>(max_window(), n - fold_p0), 0);
    conf_.assign((size_t) max_window(), 0.0f);
    sbuf_.assign((size_t) std::max(max_lookup_window(), max_greedy_lookup_window()), 0);
    wide_copy_ = basalt::spec::WideCopy();
    if (rt_.sfx && (!in_slot || solo_req) && !sfx_sync_.consume_synced(ids32.size()))
        rt_.sfx->sync(ids32.data(), ids32.size());
}

void SessionRequest::decode_stats_begin() {
    if (basalt::core::DecodeHostTiming::current != nullptr)
        adapt0_ = rt_.session().decode_adapt_stats();
    // the request begins: the baseline its expert counts are read against
    counts0_ = rt_.session().expert_counts();
    draft_log_ = basalt::core::diagnostic_names().draft_log.empty() ? nullptr : rt_.draft_log();
    if (draft_log_ != nullptr) {
        std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
        std::fflush(draft_log_);
    }
}

int SessionRequest::draft_window() {
    if (n_draft_ > 0 && conf_[0] > 1.5f)
        return (int) std::max<int64_t>(1, std::min<int64_t>(n_draft_ + 1, most_rows()));
    const bool sampled_req = !(req_sp.greedy || req_temperature <= 0.0f);
    const int T = sampled_req ? rt_.policy->window_with_tail(conf_.data(), n_draft_neural_, n_draft_)
                              : rt_.policy->window(conf_.data(), n_draft_);
    return (int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows()));
}

// the context's end, or a position the session changes state at (window_limit)
int64_t SessionRequest::most_rows() const {
    const int limit = rt_.session().window_limit(p);
    const int64_t room = runtime_.o.max_context - p;
    return limit > 0 ? std::min<int64_t>(room, limit) : room;
}

// a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
// expects more tokens per ms from it
void SessionRequest::lookup_window(int& T, bool& from_sfx, int& sfx_match) {
    if (!rt_.sfx || first_window || (ppl != nullptr && req_ppl_force == 0)) return;
    const int64_t room = most_rows();
    const bool constrained = ppl != nullptr || (gguard && gguard->on());
    const bool greedy = req_sp.greedy || req_temperature <= 0.0f;
    const int neural = (int) std::min<int64_t>(max_window(), room);
    // a greedy, unconstrained lookup may span the wider greedy ceiling; sampled and constrained
    // requests keep the ordinary lookup ceiling and its adaptive caps
    const int widest = greedy && !constrained && !script_guard.on ? max_greedy_lookup_window() : max_lookup_window();
    const int64_t available = std::min<int64_t>(room, max_new - produced_n);
    // sampled or constrained: as wide as this request's own copies have earned (a replay keeps its verifier's width)
    int copy_cap = 0, series_cap = 0;
    if ((!req_sp.greedy || constrained) && ppl == nullptr && widest > neural && available > neural) {
        int32_t next = 0;   // propose() names the match behind the tail, and answers the same when asked for more
        if (rt_.sfx->propose(1, &next) > 0) copy_cap = wide_copy_.cap(max_window(), widest, rt_.sfx->last_match());
        series_cap = wide_copy_.series_cap(max_window(), widest);
    }
    const auto rows = [&](int cap) {
        return basalt::spec::SuffixDrafter::lookup_rows(neural, widest, available, req_sp.greedy, constrained, cap);
    };
    const int most = rows(copy_cap), series_rows = rows(series_cap);
    if (most < 2) return;
    const bool sampled_req = !greedy;
    if (series_rows > neural) {
        const bool fields = runtime_.req_imgs.empty() && req_logprobs < 0 && !script_guard.on && !req_bias_present;
        const int series = runtime_.series_window(*rt_.sfx, (size_t) produced_n, series_rows, sbuf_.data(),
                                                  sampled_req ? nullptr : drafts_.data(), sampled_req ? 0 : n_draft_, fields);
        if (series > 0) {
            T = series + 1;
            from_sfx = true;
            return;
        }
    }
    const int k = rt_.sfx->propose(most - 1, sbuf_.data());
    sfx_match = rt_.sfx->last_match();
    const bool is_tree = n_draft_ > 0 && conf_[0] > 1.5f;
    const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER && (is_tree || n_draft_ == 0 || conf_[0] < 0.85f);
    if (k <= 0 || !basalt::spec::SuffixDrafter::lookup_adopt_allowed(
                      n_draft_, sbuf_[0], n_draft_ > 0 ? drafts_[0] : -1, allow_override, sampled_req)) return;
    const bool sampled = sampled_copies();
    const bool parts = !sampled_req && is_tree && !std::equal(sbuf_.begin(), sbuf_.begin() + std::min(k, n_draft_), drafts_.begin());
    const int neural_n = sampled_req ? std::min(n_draft_neural_, n_draft_) : n_draft_;
    const basalt::spec::DraftPolicy::Pick pk = is_tree ? rt_.policy->choose(T, k, sfx_match, sampled, parts)
                                                       : rt_.policy->choose_window(conf_.data(), neural_n, k, sfx_match, sampled, sampled_req);
    if (pk.lookup) {
        T = std::min(pk.t, most);
        from_sfx = true;
    }
}

void SessionRequest::fill_drafts(int T, bool from_sfx) {
    own_drafts_ = !from_sfx;
    grammar_mutated_ = false;
    // Forced prompt and quality rows come from the input and can exceed the drafter's capacity.
    if (first_window || (ppl != nullptr && req_ppl_force == 0)) return;
    const auto& proposal = from_sfx ? sbuf_ : drafts_;
    std::copy_n(proposal.begin(), T - 1, window.begin() + 1);
}

int SessionRequest::grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const {
    int lim = 0;
    double joint = 1.0;
    for (; lim < n_in; ++lim) {
        joint *= from_sfx ? rt_.policy->lookup_rate(sfx_match, sampled_copies()) : rt_.policy->chance_rate(conf_[(size_t) lim]);
        if (joint < 0.60) break;
    }
    return lim;
}

void SessionRequest::note_grammar_draft(bool pruned, bool added) {
    if (added) own_drafts_ = false;
    if (pruned || added) grammar_mutated_ = true;
}

// the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop
int SessionRequest::before_window(int T, int64_t at) {
    const int b = rt_.active_slot();
    const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
    const basalt::model::Result r = rt_.pool_back(b, want, b != 0, false, 0, /*decode_window=*/true);
    if (r.ok()) return 0;
    if (r.status != basalt::model::Status::Refused) {
        runtime_.err = r.message;
        return 2;
    }
    kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
    return 1;
}

int32_t* SessionRequest::history_stage() {
    // A wide lookup can feed more rows than a neural window. Each input row needs its own penalty history.
    history_.resize(window.size() * hist_n);
    return history_.data();
}

bool SessionRequest::run_window(int T, int e0, int&) {
    if (!round_.ok()) {   // the round before the window failed: the window does not run
        refused_ = round_.status == basalt::model::Status::Refused;
        error_ = round_.message;
        return false;
    }
    basalt::model::DecodeRequest d;
    d.tokens = window.data();
    d.n_tokens = T;
    d.pos = p;
    d.output_remaining = max_new - produced_n;
    const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) &&
                           !script_guard.on && ppl == nullptr;
    d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
    if (tail_only) d.next_token = &outv[(size_t) e0];
    else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
    d.sampling = &req_sp;
    d.history = hist_n > 0 ? history_.data() : nullptr;
    d.history_len = hist_n;
    forced_ = e0;
    req_sp.counter = window_counter(draws_, e0);
    tree_acc_ = -1;
    if (T > 1 && e0 == 0 && own_drafts_ && !grammar_mutated_ && ppl == nullptr) d.tree_accepted = &tree_acc_;
    const basalt::model::Result r = rt_.session().decode_window(d);
    if (r.ok() && tree_acc_ >= 0)
        for (int i = 1; i <= tree_acc_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
    refused_ = r.status == basalt::model::Status::Refused;
    if (refused_) basalt::log::warn("basalt serve", "%s", r.message.c_str());
    if (!r.ok()) error_ = r.message;
    return r.ok();
}

int SessionRequest::accept_drafts(int T) {
    if (tree_acc_ >= 0) return tree_acc_;
    int a = 0;
    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
    return a;
}

bool SessionRequest::resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e) {
    const basalt::model::Result r = rt_.session().resample_row(row, allow_mask, bias, tok);
    if (!r.ok()) e = r.message;
    return r.ok();
}

bool SessionRequest::after_accept(int, int&, int, bool, bool, bool, bool, bool& hold) {
    hold = false;
    return true;
}

void SessionRequest::note_draft_probs(bool from_sfx, int n_neural) {
    if (from_sfx || n_neural <= 0) window_conf_.clear();
    else window_conf_.assign(conf_.begin(), conf_.begin() + std::min(n_neural, n_draft_));
}

// each row's pick is the draw of its own index, whatever the width of the window
bool SessionRequest::commit(int keep, std::string& e, int phase) {
    if (phase != 2) return true;
    draws_ += (uint64_t) (keep - forced_);
    basalt::model::ModelSession* s = &rt_.session();
    const basalt::model::Result r = s->decode_kept(&s, &keep, 1);
    if (!r.ok()) e = r.message;
    return r.ok();
}

void SessionRequest::window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2) {
    const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
    if (basalt::core::DecodeHostTiming::current != nullptr) {
        timing_rows_ += T;
        timing_verify_ += msd(tw0, tw1);
        timing_commit_ += msd(tw1, tw2);
        timing_commit_draft_emit_ += msd(tw1, Clock::now());
    }
    if (draft_log_ == nullptr) return;
    std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
    for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
    std::fputc('\n', draft_log_);
}

void SessionRequest::observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0) {
    if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
    if (!req_sp.greedy || (gguard && gguard->on()))
        wide_copy_.observe(max_window(), max_lookup_window(), from_sfx, sfx_match, T, a);
    const basalt::model::ModelSession& s = rt_.session();
    const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - s.window_capture_ms();
    if (!from_grammar) rt_.policy->observe_round(drafter_before_ && !from_sfx, drafter_after_, T, a + 1, ms);
    if (!from_grammar) {
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms, sampled_copies());
        else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
    } else {
        if (T <= basalt::spec::DraftPolicy::kMaxT) rt_.policy->observe_cost(T, ms);   // a longer series says nothing about its cost
        if (!from_sfx && n_neural > 0 && (int) window_conf_.size() >= n_neural)
            rt_.policy->observe_chances(window_conf_.data(), n_neural + 1, std::min(a, n_neural));
    }
}

Flow SessionRequest::decode() {
    using Host = basalt::core::DecodeHostTiming;
    const Host::Scope scope(basalt::core::diagnostics().decode_timing ? &host_timing_ : nullptr);
    const Flow flow = decode_loop(*this);
    rt_.finish_park_prefault(true);
    return flow;
}

// Beside decoding slots the read runs on a worker while this thread runs their windows, as beside a disk-tier write
// (write_beside). The worker touches host memory and the store only; everything else stays on this thread.
Flow SessionRequest::load_disk(const basalt::core::ConversationStore::Match& m, uint64_t bytes, bool in_files,
                               basalt::core::SavedConversation& out, std::string& error, bool& ok) {
    const int active = rt_.active_slot();
    if (!rt_.batch_running() || ((size_t) active < runtime_.bs.size() && runtime_.bs[(size_t) active].active))
        return Request::load_disk(m, bytes, in_files, out, error, ok);
    runtime_.disk.touch(m);   // the load holds the entry once it has begun; until then the windows evict it last
    // What the windows park in RAM leaves room for the image being read.  A chain they would trim keeps the checkpoint
    // this request may resume from until the read is in.
    struct Held {
        Runtime& rt;
        const bool checks_read;
        ~Held() { rt.restore_reserved = 0; rt.checks_read = checks_read; }
    } held{runtime_, runtime_.checks_read};
    runtime_.restore_reserved = bytes;
    runtime_.checks_read = true;
    bool failed = false;
    {
        // the future's end waits for the worker, so it never outlives what it reads and writes
        const uint64_t start = runtime_.disk.landed();   // before the worker: bytes it lands at once are counted too
        std::future<bool> read = std::async(std::launch::async, [&] {
            return runtime_.disk.load(m, out, error, in_files ? &incoming_kv : nullptr);
        });
        uint64_t seen = start;
        do {
            // a STOP ends no running slot: its windows go on, as beside a prompt chunk
            if (!failed && (rt_.read_window_ready() || rt_.beside_window_ready())) {
                failed = !rt_.next_batch_window();
                basalt::core::progress_beat();
            } else {
                read.wait_for(std::chrono::milliseconds(1));
            }
            // only what moved counts as progress: a read that hangs is the stall watchdog's
            if (const uint64_t now = runtime_.disk.landed(); now != seen) {
                seen = now;
                runtime_.restore_reserved = bytes - std::min(bytes, seen - start);   // the rest is gone from free RAM already
                basalt::core::progress_beat();
            }
        } while (read.wait_for(std::chrono::seconds(0)) != std::future_status::ready);
        ok = read.get();
    }
    if (failed || !rt_.drain_split_pipeline()) return Flow::error;
    return Flow::proceed;
}

Flow SessionRequest::make_room() {
    const int64_t kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
    runtime_.park_keep = slot_source;
    rt_.park_idle_for(rt_.active_slot(), kv_need);
    return Flow::proceed;
}

bool SessionRequest::release_room() {
    if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
    // a pooled session's cells past this request's prompt and first window go back to the pool, and the experts
    // take the room they leave
    rt_.session().kv_trim(std::min<int64_t>(n + max_window(), runtime_.o.max_context));
    rt_.session().kv_room_take();
    return true;
}

bool SessionRequest::capture_neutral_snap(int64_t to, ConvCheckpoint& out) {
    if (to < 1) return false;
    runtime_.ckd_finish();
    out = {};
    out.ids.assign(ids32.begin(), ids32.begin() + to);
    out.imgs = runtime_.imgs_below(runtime_.req_imgs, to);
    const basalt::model::Result r = rt_.save_running_now(out.state_a, to);
    if (!r.ok()) {
        runtime_.note_state_refused("a decode-only prompt snapshot", r.message);
        out = {};
        return false;
    }
    return true;
}

bool SessionRequest::checkpoint_mount(const ConvCheckpoint& c) {
    basalt::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
    if (r.ok()) r = rt_.session().set_history(c.ids.data(), (int64_t) c.ids.size());
    if (!r.ok()) runtime_.err = r.message;
    return r.ok();
}

Flow SessionRequest::set_sampling() {
    hist_n = req_sp.penalty_last_n;
    const basalt::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
    if (!r.ok()) {
        emit_err("%s", r.message.c_str());
        return Flow::next;
    }
    return Flow::proceed;
}

void SessionRequest::slot_init(BSlot& sl) {
    if (!batch_first && n_draft_ > 0) {
        sl.n_dr = std::min(n_draft_, (int) std::size(sl.dr));
        sl.n_dr_neural = std::min(n_draft_neural_, sl.n_dr);
        std::copy_n(drafts_.data(), sl.n_dr, sl.dr);
        std::copy_n(conf_.data(), sl.n_dr, sl.dprob);
    }
    // The slot's lookup history is the conversation followed by the first token.
    if (!rt_.lookup_on()) return;
    if (!sl.sfx)
        sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                               (size_t) runtime_.o.max_context + 4096,
                                                               rt_.lookup_fill_cap());
    sl.sbuf = std::move(sbuf_);
    sl.wide_copy = wide_copy_;
    const auto* prepared = runtime_.admit_slot == 0 && rt_.o.batch == 1 && rt_.sfx ? &*rt_.sfx : nullptr;
    sl.sfx->sync_and_append(runtime_.live.data(), runtime_.live.size(), x, prepared);
}

Flow SessionRequest::restore_image() {
    const int64_t positions = (int64_t) incoming->live.ids.size();
    // a conversation stored by a build whose running state had another layout is read again, not mounted.
    // an unmeasurable size (the KV pool refused the probe) says nothing about the layout: it mounts and
    // the restore below reports the pool's own refusal.
    // The parked branch can extend past the admitted prompt: restore_cells backs the slot that far.
    const size_t fixed = rt_.session().fixed_running_bytes();
    const auto fits = [&](const ConvCheckpoint& c) {
        return fixed ? c.state_a.size() == fixed : rt_.running_state_fits((int64_t) c.ids.size(), c.state_a.size());
    };
    bool sized = fits(incoming->live);
    for (const ConvCheckpoint& c : incoming->checkpoints) sized = sized && fits(c);
    const auto mount = [&] {
        return incoming_kv ? rt_.session().restore_cells_read(incoming->kv, *incoming_kv, positions)
                           : rt_.session().restore_cells(incoming->kv, positions);
    };
    basalt::model::Result r = sized ? mount() : basalt::model::Result{basalt::model::Status::Error, "its running state has another size"};
    // No room for a branch longer than the prompt (an edited or regenerated turn): where it covers most of the prompt, idle
    // conversations that RAM (beside the branch) or the disk tier keeps, or that are past --conversation-idle-seconds, leave
    // VRAM for it, and beside running slots the request then waits for one to end (BWAIT, as admit_room's). Its slot is
    // given back: the branch was to replace what it held.
    bool wait = false;
    const bool no_room = r.status == basalt::model::Status::Refused;   // also when a later attempt fails otherwise
    if (no_room && positions > runtime_.admit_backed && in_tokens > n - in_tokens) {
        const int b = std::max(slot_b, 0);
        if (!r.host_pressure) {
            // unless it is read from the disk tier's files, the branch goes back to RAM beside what was parked since it was taken
            struct Held {
                basalt::core::ConversationCache& cache;
                ~Held() { cache.end_return(); }
            } room{*rt_.conversations};
            rt_.conversations->reserve_return(incoming_since, incoming_kv ? 0 : incoming->bytes(), !incoming_kv && incoming->from_slot);
            for (const auto& idle : rt_.pool_idle(b, b != 0)) {
                const size_t held = idle.second >= 0 ? rt_.bs[(size_t) idle.second].ids.size() : rt_.live.size();
                const bool stays = rt_.park_refused(idle.second) || (int64_t) held < rt_.o.conversation_cache_min_tokens;
                if (stays && !rt_.idle_expired(idle.second)) continue;
                bool beside_failed = false;
                const bool parked = rt_.pool_park(idle.second, true, &beside_failed, b);
                if (beside_failed) {
                    emit_engine_exit(SessionRuntime::kBesideFailed);
                    return Flow::error;
                }
                if (!parked) {
                    if (!stays) rt_.clear_park_refusal(idle.second);   // refused beside the branch: without it there may be room
                    continue;
                }
                r = mount();
                if (r.ok()) rt_.session().kv_room_take();
                if (r.status != basalt::model::Status::Refused || r.host_pressure) break;
            }
        }
        wait = r.status == basalt::model::Status::Refused && runtime_.admit_slot >= 0 && rt_.batch_running();
    }
    if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions);
    if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
    rt_.conversations->limit_reuse(0, &rt_.session());   // a restore replaced this session's former positional state
    if (!r.ok()) {
        if (wait)
            basalt::log::info("basalt serve", "KV pool: slot %d's request of %lld tokens waits for room to mount its %lld parked tokens (%s)",
                              slot_b, (long long) n, (long long) positions, r.message.c_str());
        else
            basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
        if (sized && incoming_lent) {
            return_incoming();
            drop_incoming();
        } else if (r.status == basalt::model::Status::Refused && incoming && !incoming_kv) {
            // a refusal is the pool's, not the image's: nothing of it was moved into the session, so it goes
            // back to the cache for a later turn instead of being lost.
            repark_refused(*rt_.conversations, incoming, rt_.park_slots());
        } else {
            drop_incoming();
        }
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        resume = 0;
        from_live = false;
        if (wait) {
            runtime_.live_ok = false;   // nothing held: the slot's KV goes back to the pool (release_unheld_slots)
            std::printf("BWAIT %d\n", runtime_.admit_slot);
            runtime_.admit_slot = -1;
            return Flow::next;
        }
        if (no_room) {   // the refused mount may have given back what admit_room() backed for the prompt
            runtime_.live_ok = false;
            admit_reused_ = 0;
            return admit_room();
        }
    }
    return Flow::proceed;
}

void SessionRequest::lend_image() {
    if (rt_.session().reuses_restored_cells()) rt_.conversations->lend(*incoming, &rt_.session());
}

void SessionRequest::retain_image() {
    if (rt_.session().reuses_restored_cells()) {
        // Physically restored buffers take priority over the optional fresh-allocation reserve.
        if (rt_.o.conversation_cache_prefault_mib > 0) rt_.shed_park_pool();
        rt_.conversations->retain(std::move(incoming->kv), (int64_t) runtime_.live.size(), {}, &rt_.session());
    }
}

void SessionRequest::limit_parts() {
    if (prefix_at > 0 && prefix_at == root_at) {
        if (rt_.session().prefill_checkpoint(prefix_at, turn_at)) root_at = -1;
        // Keep the existing split. A staged document can still save
        // the earlier point before reading the question separately.
        else prefix_at = prior_document_point(root_at, turn_at);
    }

    // A model that reads pictures inside the text's chunks and may save behind its read end has no cut at a media checkpoint
    // near the prompt's end: the cut would leave a short part of its own, as at the turn's checkpoint.
    const int64_t lag = rt_.session().checkpoint_lag_rows();
    if (!rt_.session().prefill_pictures_as_text() || rt_.session().prompt_fold_window() > 1 || rt_.session().prefill_yieldable()) return;
    int64_t* late = late_media_;
    for (int64_t* cut : {&media_prefix_at, &media_at})
        if (*cut != turn_at && lag_turn_checkpoint(*cut, *cut, n - 1, lag)) *late++ = std::exchange(*cut, -1);
}

void SessionRequest::prompt_sfx_begin() {
    const bool eligible = rt_.sfx && (!in_slot || solo_req) && !req_decode_only && max_new > 0 &&
                          n - read_from >= 1024 && !ids32.empty();
    const int32_t* const data = ids32.data();
    const size_t count = ids32.size();
    sfx_sync_.start(eligible, [this, data, count]() {
        rt_.sfx->sync(data, count);
    });
}

void SessionRequest::prompt_sfx_end() {
    sfx_sync_.finish(ids32.size());
}

Flow SessionRequest::prompt_end() {
    rt_.session().admissions_follow(runtime_.admit_hold);
    rt_.session().end_prompt();
    rt_.session().admissions_follow(false);
    return Flow::proceed;
}

SessionRequest::DoneCounts SessionRequest::done_counts() {
    const basalt::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
    DoneCounts dc;
    dc.hits = c.hits - counts0_.hits;
    dc.lookups = c.lookups - counts0_.lookups;
    dc.offloaded = c.offloaded - counts0_.offloaded;
    dc.file_blobs = c.files - counts0_.files;
    return dc;
}

void SessionRequest::progress_line(const char* tag, int64_t at_pos) {
    // A line is emitted only after work has landed (a chunk or an image), so it counts as progress for the
    // stall watchdog: a run of adjacent pictures beats here even when the model reports no progress itself.
    basalt::core::progress_beat();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
    basalt::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                           ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
}

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

}  // namespace basalt::program::serve
