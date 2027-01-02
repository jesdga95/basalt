// src/models/deepseek41/session_state.cpp - Session state: running state, memory limits, expert counts and map, cell save and restore, KV trim and room.
#include "models/deepseek41/session_internal.hpp"
#include "basalt/core/profile_learning.hpp"

namespace basalt::models::deepseek41 {

void Session::between_requests() {
    const auto& opt = m_.tiers();
    if (core::profile_save_due(!opt.expert_profile_save.empty(), opt.expert_profile_save_min,
                               profile_saved_at_, std::chrono::steady_clock::now())) save_profile("periodic");
}

void Session::end_serving() {
    if (!m_.tiers().expert_profile_save.empty()) save_profile("exit");
}

void Session::save_profile(const char* why) {
    // All slots share the model's tiers. The serving loop calls only slot zero once the last request finishes.
    int64_t lookups = 0;
    for (int card = 0; card < m_.cards(); ++card) {
        const auto& t = m_.shared_tier(card).tier;
        if (!t) return;
        lookups += t->lookups() + t->offloaded();
    }
    if (lookups == saved_lookups_) return;
    profile_saved_at_ = std::chrono::steady_clock::now();
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (int card = 0; card < m_.cards(); ++card) m_.shared_tier(card).tier->append_profile(pairs);
    const auto& path = m_.tiers().expert_profile_save;
    std::string err;
    if (pairs.size() != (size_t) g_.n_layers * g_.n_expert) {
        basalt::log::warn("basalt serve", "the expert profile was not saved: incomplete layer coverage");
    } else if (core::write_expert_profile(path, m_.tiers().paths.front(), g_.n_layers, g_.n_expert, pairs, err)) {
        saved_lookups_ = lookups;
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", path.c_str(), why);
    } else {
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", err.c_str());
    }
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (!ops_) return {model::Status::NotImplemented, "no state yet"};
    if (save) {
        if (!prefillp::may_save(pos, whole_from_)) return {model::Status::Error, kSkippedRows};
        sync_rewind(pos);
    }
    op_[(size_t) 0]->turn_regions(s.regions);
    s.stream = stream_on(0);
    if (split_) {   // the head card's pieces follow the others in the checkpoint's bytes, moved on their own card
        op_[(size_t) head_]->turn_regions(s.peer_regions);
        s.peer_stream = stream_on(head_);
        s.peer_device = cs_[(size_t) head_].dev;
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    if (pos < 0 || pos > kv_valid_) return {model::Status::Error, "deepseek41: cannot restore running state past valid KV cells"};
    kv_valid_ = pos;
    for (int c = 0; c < nc_; ++c) op_[(size_t) c]->turn_restored();
    whole_from_ = 0;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    feat_n_ = 0;
    staged_ = false;
    last_drawn_.drawn = false;
    if (drafter_) drafter_->forget_from(dwin_, pos);
    return {};
}

model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t[2] = {nullptr, nullptr};
    for (int c = 0; c < nc_; ++c) {
        t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
    }
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    release_short_prompt();
    expert_slots = 0;
    if (low) {
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            t[c]->lend_all();
        }
    } else {
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->reclaim(e)) return {model::Status::Error, e};
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            t[c]->grow_start();
        }
        bool grew = true;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->grow_finish()) grew = false;
        }
        if (!grew) return {model::Status::Error, "failed to grow the VRAM expert tiers"};
    }
    for (int c = 0; c < nc_; ++c) expert_slots += t[c]->gpu_slots();
    return {};
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t[2] = {nullptr, nullptr};
    for (int c = 0; c < nc_; ++c) {
        t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
    }
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    release_short_prompt();
    expert_slots = 0;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (!t[c]->replan(mib, e)) return {model::Status::Error, e};
        expert_slots += t[c]->gpu_slots();
    }
    return {};
}

model::Result Session::release_experts(int gpu, int64_t bytes, int64_t warm_bytes, model::ExpertMoveResult& out) {
    out = {};
    if (!ops_) return {model::Status::Error, "deepseek41: no state yet"};
    std::string e;
    std::vector<core::ExpertTier*> tiers;
    for (int c = 0; c < nc_; ++c) {
        core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t == nullptr) return {model::Status::Error, e.empty() ? std::string("deepseek41: this session has no expert tier") : e};
        if (!t->peers().empty()) tiers.push_back(t);
    }
    if (tiers.empty()) return {model::Status::NotImplemented, "deepseek41: no peer expert tier to release"};
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    for (core::ExpertTier* t : tiers) t->settle();
    release_short_prompt();
    std::vector<core::ExpertTier*> done;
    for (core::ExpertTier* t : tiers) {
        int64_t b = 0, n = 0;
        if (!t->release_peer_experts(gpu, bytes, warm_bytes, b, n, e)) {
            for (core::ExpertTier* d : done) {
                int64_t rb = 0, rn = 0;
                std::string re;
                if (!d->reload_peer_experts(gpu, rb, rn, re)) e += "; release rollback failed: " + re;
            }
            basalt::log::warn("basalt deepseek41", "expert release failed: gpu=%d requested_bytes=%lld warm_budget=%lld: %s",
                              gpu, (long long) bytes, (long long) warm_bytes, e.c_str());
            return {model::Status::Error, e};
        }
        out.bytes += b;
        out.experts += n;
        done.push_back(t);
    }
    basalt::log::info("basalt deepseek41", "expert release: gpu=%d requested_bytes=%lld warm_budget=%lld released_bytes=%lld experts=%lld",
                      gpu, (long long) bytes, (long long) warm_bytes, (long long) out.bytes, (long long) out.experts);
    return {};
}

model::Result Session::reload_experts(int gpu, model::ExpertMoveResult& out) {
    out = {};
    if (!ops_) return {model::Status::Error, "deepseek41: no state yet"};
    std::string e;
    std::vector<core::ExpertTier*> tiers;
    for (int c = 0; c < nc_; ++c) {
        core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t == nullptr) return {model::Status::Error, e.empty() ? std::string("deepseek41: this session has no expert tier") : e};
        if (!t->peers().empty()) tiers.push_back(t);
    }
    if (tiers.empty()) return {model::Status::NotImplemented, "deepseek41: no peer expert tier to reload"};
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    for (core::ExpertTier* t : tiers) t->settle();
    release_short_prompt();
    for (core::ExpertTier* t : tiers) {
        int64_t b = 0, n = 0;
        if (!t->reload_peer_experts(gpu, b, n, e)) {
            basalt::log::warn("basalt deepseek41", "expert reload failed: gpu=%d: %s", gpu, e.c_str());
            return {model::Status::Error, e};
        }
        out.bytes += b;
        out.experts += n;
    }
    basalt::log::info("basalt deepseek41", "expert reload: gpu=%d loaded_bytes=%lld experts=%lld",
                      gpu, (long long) out.bytes, (long long) out.experts);
    return {};
}

Session::ExpertCounts Session::expert_counts() const { return core::tier_counts(tiers()); }

std::vector<Session::CardExperts> Session::experts_by_card() const { return core::tier_cards(tiers()); }

double Session::off_card_expert_share() const {
    const int64_t total = (int64_t) g_.n_layers * (int64_t) g_.n_expert;
    if (total <= 0) return 0.0;
    int64_t on_card = 0;
    for (const core::ExpertTier* t : tiers())
        if (t != nullptr) on_card += t->gpu_slots();
    return std::clamp((double) (total - on_card) / (double) total, 0.0, 1.0);
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return core::tier_map(tiers(), total, homes, routed);
}

std::string Session::info_words() const {
    const std::string kv = m_.cache_format() == CacheFormat::Fp8 ? "kv=fp8+fp4" : "kv=fp16";
    const std::string words = core::tier_info_words(tiers(), kv);
    // the caches grow with the conversation: a whole context's bytes beyond what the load reported
    const std::string room = m_.context_room() > 0
        ? " " + core::kv_room_word(core::LoadProgress::cuda(0), m_.context_room(), m_.context()) : std::string();
    const std::string ple = m_.ple_io()[0] ? std::string(" ple_io=") + m_.ple_io() : std::string();
    return (words.empty() ? kv : words) + ple + room;
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->cache_bytes(positions);
    return n;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    std::string e;
    std::vector<core::ConversationKv> part;
    if (!op_[(size_t) 0]->save_cache(stream_on(0), positions, kv, e)) return {model::Status::Error, e};
    if (split_) {   // each card saves its own caches, in the global layer order the two lists keep together
        if (!op_[(size_t) head_]->save_cache(stream_on(head_), positions, part, e)) return {model::Status::Error, e};
        kv.insert(kv.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
    }
    return {};
}

// The tokens below `positions` come back with them, so the n-gram history is the caller's `tokens`.
model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    if (positions > m_.context()) return {model::Status::Error, "deepseek41: positions past the context"};   // no room would help
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    std::string e;
    kv_valid_ = 0;
    if (!op_[(size_t) 0]->restore_cache(stream_on(0), kv, e)) return {model::Status::Error, e};
    if (split_) {
        size_t n0 = 0;
        for (int il = 0; il < g_.n_layers; ++il)
            if (m_.card_of(il) == 0 && ctxp::owns_cache(il, g_.compress_ratio[(size_t) il])) ++n0;
        const size_t at = std::min(n0, kv.size());
        const std::vector<core::ConversationKv> head_kv(kv.begin() + (ptrdiff_t) at, kv.end());
        if (!op_[(size_t) head_]->restore_cache(stream_on(head_), head_kv, e)) return {model::Status::Error, e};
    }
    cells_restored(positions);
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || !copies_cells() || !ops_ || !src->ops_ ||
        positions <= 0 || positions > src->kv_valid_ || !prefillp::may_save(positions, src->whole_from_))
        return false;
    for (int c = 0; c < nc_; ++c)
        if (!op_[c] || !src->op_[c]) return false;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::Error, "deepseek41: invalid source for slot checkpoint"};
    const auto& src = static_cast<const Session&>(from);
    if (model::Result backed = kv_back(positions); !backed.ok()) return backed;
    std::string err;
    kv_valid_ = 0;
    for (int c = 0; c < nc_; ++c) {
        if (!op_[c]->copy_prefix(*src.op_[c], positions, src.stream_on(c), stream_on(c), err)) {
            kv_valid_ = 0;
            return {model::Status::Error, err.empty() ? "deepseek41: copying a slot checkpoint failed" : err};
        }
    }
    cells_restored(positions);
    return {};
}

void Session::cells_restored(int64_t positions) {
    kv_valid_ = positions;
    whole_from_ = 0;
    feat_n_ = 0;
    staged_ = false;
    holding_ = false;
    held_ = {};
    last_drawn_ = {};
    has_sampling_ = false;
    drop_row0();
    if (prefill_) prefill_->cancel_ahead();
    if (drafter_) drafter_->reset(dwin_);
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (prefill_) prefill_->cancel_ahead();
    hist_.assign(tokens, tokens + n);
    return {};
}

void Session::kv_trim(int64_t positions) {
    const int64_t keep = std::max<int64_t>(0, positions);
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        op_[(size_t) c]->trim_to(keep);
    }
    kv_valid_ = std::min(kv_valid_, keep);
    if ((int64_t) hist_.size() > keep) {
        hist_.resize((size_t) keep);
        if (keep == 0) whole_from_ = 0;
        feat_n_ = 0;
        staged_ = false;
        last_drawn_.drawn = false;
        if (drafter_) drafter_->forget_from(dwin_, keep);
    }
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool(0).pool;
    uint64_t backed = 0;
    for (const CardKv& c : kv_by_card()) backed += c.bytes;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) backed / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    std::array<core::KvCardNeed, 2> cards{};
    size_t n = 0;
    for (int c = 0; c < nc_; ++c) {
        if (!op_[(size_t) c] || !other->op_[(size_t) c]) continue;
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards[n++] = {op_[(size_t) c]->kv_growth(positions), shared.pool.free(), other->op_[(size_t) c]->kv_pool_held()};
    }
    return core::kv_pool_fits_after(cards.data(), n);
}

// Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted).
uint64_t Session::kv_room_wanted(int64_t) {
    uint64_t want = 0;
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        size_t free_b = 0, total_b = 0;
        if (t && basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
    }
    return want;
}

// Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the tiers' closed slots
// open again.
void Session::kv_room_take() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t || t->closed_wanted(0) == 0) continue;
        cudaDeviceSynchronize();
        if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow();
    }
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) out.push_back({m_.card_device(c), op_[(size_t) c]->kv_backing()});
    return out;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

}  // namespace basalt::models::deepseek41
