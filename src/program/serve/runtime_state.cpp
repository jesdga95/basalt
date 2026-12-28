// src/program/serve/runtime_state.cpp - the small steps of the serving state (state.hpp).
#include "state.hpp"

namespace basalt::program::serve {

bool StayAwakeSyncSteps::acquire() {
    guard = basalt::platform::StayAwake::acquire("Basalt serving on integrated GPU");
    return static_cast<bool>(guard);
}

Runtime::Runtime(basalt::program::CommonOptions& options, basalt::core::ModelFile& file, std::string& error, const int64_t& vocab,
                 std::optional<basalt::program::grammar::PackVocab>& vocab_tables) : o(options), model_file(file), err(error), n_vocab(vocab), grammar_vocab(vocab_tables) {
    gaps.configure(basalt::core::diagnostics().gap_warnings, basalt::core::diagnostics().gap_warnings_bar_ms,
                    basalt::core::diagnostics().gap_warnings_all);
}

bool Runtime::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    (void) total; (void) homes; (void) routed;
    return false;
}

bool Runtime::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    (void) total; (void) homes; (void) routed;
    return false;
}

void Runtime::stats_window(int slot, int offered, int accepted, int tokens) {
    stats.window(slot, offered, accepted, tokens);
}

int64_t Runtime::disk_min_floor() const {
    return o.conversation_cache_disk_min_tokens >= 0 ? o.conversation_cache_disk_min_tokens : disk_min_tokens();
}

basalt::program::serve::ParkModeRoute Runtime::park_mode_route() const {
    switch (o.conversation_cache_park_mode) {
        case ParkMode::Image: return basalt::program::serve::ParkModeRoute::Image;
        case ParkMode::Stream: return basalt::program::serve::ParkModeRoute::Stream;
        case ParkMode::Auto: break;
    }
    return basalt::program::serve::ParkModeRoute::Auto;
}

basalt::program::serve::ParkRoute Runtime::chosen_park_route(bool can_stream, bool tier_refuses, bool ram_admits) const {
    return basalt::program::serve::park_route(park_mode_route(), can_stream, tier_refuses, ram_admits);
}

const char* Runtime::park_mode_text() const {
    switch (o.conversation_cache_park_mode) {
        case ParkMode::Stream: return "from the session";
        case ParkMode::Image: return "as whole images";
        case ParkMode::Auto: break;
    }
    return "auto";
}

std::string_view Runtime::token_bytes(int32_t id) const {
    return !text_tokenizer_note.empty() || id < 0 || (size_t) id >= text_tokenizer.vocab_size() ||
           text_tokenizer.is_special(id)
               ? std::string_view() : std::string_view(text_tokenizer.token_bytes(id));
}

int Runtime::series_window(const basalt::spec::SuffixDrafter& index, size_t generated, int rows, int32_t* out,
                           const int32_t* drafts, int count, bool fields) const {
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    int k = index.propose_series(generated, rows - 1, out, bytes,
                                 [this](std::string_view s) { return text_tokenizer.whole_id(s); }, lookup_prompt_rows);
    if (!k && fields && lookup_prompt_rows)
        k = index.propose_fields(generated, rows - 1, out, bytes, [this](std::string_view s, std::vector<int32_t>& ids) {
            return text_tokenizer.encode_proposal(s, ids) &&
                   std::all_of(ids.begin(), ids.end(), [this](int32_t id) { return id >= 0 && id < n_vocab; });
        });
    if (lookup_full_series && k != rows - 1) return 0;
    if (k > 0 && count > 0 && out[0] != drafts[0]) return 0;
    // Only pay for a larger target shape when the proposal fills it.
    return k == rows - 1 ? k : std::min(k, basalt::spec::DraftPolicy::kMaxT - 1);
}

// Borrow a wider shape only for a complete series. Partial matches keep the ordinary lookup policy.
int Runtime::propose_series(const basalt::spec::SuffixDrafter& index, size_t generated, int neural, int lookup, int series_rows,
                            int extra, int64_t available, std::vector<int32_t>& out, const int32_t* drafts, int count, bool fields) const {
    const int rows = extra > series_rows && extra <= available ? extra : series_rows;
    const size_t needed = (size_t) std::max(rows, lookup);
    if (needed > out.size()) out.resize(needed);
    if (rows <= neural) return 0;
    const int k = series_window(index, generated, rows, out.data(), drafts, count, fields);
    return rows > series_rows && k + 1 != rows ? 0 : k;
}

bool Runtime::series_continues(const basalt::model::ModelSession& session, const basalt::spec::SuffixDrafter& index,
                               size_t generated, int rows, int64_t pos, int64_t room, int32_t* out) const {
    const int limit = session.window_limit(pos);
    if (limit > 0 && limit < rows) {
        if (!session.skip_draft_for_series(limit)) return false;
        rows = limit;
    }
    return room >= rows && series_window(index, generated, rows, out, nullptr, 0) == rows - 1;
}

int64_t Runtime::prefix_min() const {
    return o.batch > 1 && o.prompt_cache > 1 && slots_share_prefixes()
        ? std::max(o.prompt_cache_root, basalt::model::flag_default::prompt_cache_root) : 0;
}

void Runtime::BSlot::end_partial() {
    partial = partial_from0 = false;
    partial_chunk = 0;
    partial_prompt.clear();
    partial_imgs.clear();
    partial_owner = 0;
}

bool Runtime::sampled_copies(int b) const {
    const basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
    return !sp.greedy && sp.temperature > 0.0f;
}

void Runtime::clear_solo_book() {
    shed_park_pool();
    if (solo_out != nullptr) {
        solo_out->live.clear();
        solo_out->live_imgs.clear();
        solo_out->live_ok = false;
        solo_out->checks.clear();
    } else {
        live.clear();
        live_imgs.clear();
        live_ok = false;
        checks.clear();
    }
}

bool Runtime::idle_expired(int b) const {
    return idle_expired_at(b >= 0 ? bs[(size_t) b].idle_wall : solo_idle_wall, Clock::now(), o.conversation_idle_seconds);
}

double Runtime::busy_now() const {
    return busy_s + (busy_on ? std::chrono::duration<double>(Clock::now() - busy_from).count() : 0.0);
}

void Runtime::init_stay_awake() {
    integrated_gpu = basalt::core::current_device_integrated();
    stay_awake_enabled = integrated_gpu && basalt::platform::gpu_memory_pages() &&
                         basalt::platform::StayAwake::supported();
    sync_stay_awake();
}

void Runtime::set_asleep(bool next) {
    StayAwakeSyncSteps steps{stay_awake_enabled, asleep, stay_awake};
    serve::set_asleep(steps, next);
}

void Runtime::sync_stay_awake() {
    StayAwakeSyncSteps steps{stay_awake_enabled, asleep, stay_awake};
    serve::sync_stay_awake(steps);
}

bool Runtime::ram_stopped() {
    std::lock_guard<std::mutex> lock(ram_stop_mu);
    return !ram_stop_reason.empty();
}

}  // namespace basalt::program::serve
