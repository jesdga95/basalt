// Host-backed sessions exercise the production serving runtime without a device.
#pragma once

#include "program/serve/session_runtime.hpp"
#include "basalt/model/beside.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace serving_session_test {
using namespace basalt::program::serve;
using basalt::model::Result;
using basalt::model::Status;

inline int assertions = 0;
inline void check(bool value, const char* message) {
    ++assertions;
    if (!value) { std::printf("FAIL: %s\n", message); std::exit(1); }
}

struct Counts {
    int full_reads = 0, copies = 0, restored = 0, captured = 0, host_restores = 0;
    int64_t read_tokens = 0, reused_cells = 0;
};

struct Session final : basalt::model::ModelSession {
    struct Head { uint64_t hash = 0; int64_t position = 0; } state;
    const void* owner;
    Counts& counts;
    bool copying, eligible = true, sharing_prefixes = true;
    Status copy_status = Status::Ok, restore_status = Status::Ok;
    int refuse_backs = 0;
    bool refuse_host_pressure = false;
    size_t reuse_peak_extra = 0;
    int reuse_saves = 0;
    std::function<bool()> host_pressure_pred;
    int window_rows_ = 0;
    int64_t fold_turn_limit = 0;
    int64_t prompt_fold_turn_limit() const override { return fold_turn_limit; }
    int64_t between_min_rows_ = 0, burst_rows_ = 0;
    int max_win = 1, max_lookup = 1, max_greedy_lookup = 1;
    bool copy_drafts_on = false;
    int64_t limit_from = -1;
    int max_seen_window = 0;
    int alone_rows_ = 0;   // the grid while no slot decodes; 0: window_rows_
    int cut_rows_ = 0;     // a chunk that is asked before one of its layers ends at the next multiple of it; 0: chunks run whole
    static constexpr int kLayers = 4;
    std::function<void(int layer)> on_layer;
    std::vector<std::pair<int64_t, int>> reads;   // each chunk's first position and the rows it read
    int64_t step_tokens_ = basalt::model::kStepTokens;
    std::atomic<int> beside_calls{0};
    std::atomic<int> beside_begin_calls{0};
    std::atomic<int64_t> beside_begin_pos{-1};
    std::atomic<bool> beside_begin_done{false};
    std::atomic<bool> beside_settled_before_chunk{true};
    std::thread::id beside_begin_tid{};
    std::thread::id beside_worker_tid{};
    std::function<Result(int64_t)> on_beside_begin;
    int64_t max_restore_positions = -1;
    std::function<void()> on_restore, on_read, on_save;
    std::function<int32_t(int64_t)> next_token;
    std::vector<int32_t> cells;
    static constexpr int64_t kWindow = 128;   // window width including the current row
    bool leaves_rows = false;   // a read's rows are whole only from one window before its stop
    int64_t whole_from = 0;

    Session(const void* owner, Counts& counts, bool copying) : owner(owner), counts(counts), copying(copying) {}
    static uint64_t step(uint64_t h, int32_t token) { return h * 6364136223846793005ULL + uint32_t(token) + 1; }
    Result feed(const int32_t* tokens, int n, int64_t pos) {
        if (pos == 0) state = {};
        if (pos != state.position || pos < 0 || (size_t) pos > cells.size())
            return {Status::Error, "host session has no running prefix"};
        cells.resize((size_t) pos);
        for (int i = 0; i < n; ++i) {
            state.hash = step(state.hash, tokens[i]);
            ++state.position;
            cells.push_back(tokens[i]);
        }
        return {};
    }
    bool can_resume(int64_t pos, int64_t stop) const override {
        return pos == 0 || pos >= whole_from || (pos >= state.position && stop - kWindow >= whole_from);
    }
    int prefill_window_rows() const override { return window_rows_; }
    int64_t prefill_between_min_rows() const override { return between_min_rows_; }
    int64_t prefill_burst_rows() const override { return burst_rows_; }
    int64_t beside_step_tokens() const override { return step_tokens_; }
    Result beside_begin(int64_t pos) override {
        beside_begin_tid = std::this_thread::get_id();
        beside_begin_pos.store(pos, std::memory_order_release);
        beside_begin_calls.fetch_add(1, std::memory_order_relaxed);
        if (on_beside_begin) {
            if (Result r = on_beside_begin(pos); !r.ok()) return r;
        }
        beside_begin_done.store(true, std::memory_order_release);
        return {};
    }
    int max_window() const override { return max_win; }
    int max_lookup_window() const override { return max_lookup; }
    int max_greedy_lookup_window() const override { return max_greedy_lookup; }
    bool copy_drafts() const override { return copy_drafts_on; }
    int window_limit(int64_t pos) const override { return limit_from >= 0 && pos >= limit_from ? max_win : 0; }
    int prefill_alone_rows() const override { return alone_rows_ > 0 ? alone_rows_ : window_rows_; }
    bool prefill_alone_cuts() const override { return cut_rows_ > 0; }
    /// The rows a chunk reads: all of them, or those before the boundary inside it when `yield` asks before a layer.
    int run_layers(const basalt::model::PrefillRequest& r) const {
        const int home = cut_rows_ > 0 ? cut_rows_ - (int) (r.pos % cut_rows_) : r.n_tokens;
        int rows = r.n_tokens;
        for (int layer = 0; layer < kLayers; ++layer) {
            if (r.yield && home < rows && r.yield->requested(home, r.n_tokens)) r.yield->tokens = rows = home;
            if (on_layer) on_layer(layer);
        }
        return rows;
    }
    Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        const int rows = run_layers(r);
        reads.emplace_back(r.pos, rows);
        counts.full_reads += r.pos == 0;
        counts.read_tokens += rows;
        const int64_t stop = r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0);
        if (!can_resume(r.pos, stop)) return {Status::Error, "the read needs rows left short"};
        if (leaves_rows) whole_from = std::max<int64_t>(stop - kWindow, 0);
        if (r.beside) {
            beside_worker_tid = std::this_thread::get_id();
            if (!beside_begin_done.load(std::memory_order_acquire) ||
                beside_begin_pos.load(std::memory_order_acquire) != r.pos)
                beside_settled_before_chunk.store(false, std::memory_order_release);
            beside_calls.fetch_add(1, std::memory_order_relaxed);
            for (int l = 0; l < 8; l += 2) {
                basalt::model::beside_take(basalt::model::beside_slice_cost(r.n_tokens, 2, 8, r.pos));
            }
        }
        auto result = feed(r.tokens, rows, r.pos);
        if (result.ok() && r.progress) r.progress(rows);
        if (on_read) on_read();
        return result;
    }
    Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (r.pos > 0 && r.pos < whole_from) return {Status::Error, "the window needs rows left short"};
        if (r.n_tokens > max_seen_window) max_seen_window = r.n_tokens;
        for (int i = 0; i < r.n_tokens; ++i) {
            const auto result = feed(r.tokens + i, 1, r.pos + i);
            if (!result.ok()) return result;
            const int32_t next = next_token ? next_token(r.pos + i) : (int32_t) (state.hash % 200) + 1;
            if (r.row_tokens) r.row_tokens[i] = next;
            if (r.next_token) *r.next_token = next;
        }
        return {};
    }
    Result set_logit_bias(const float*) override { return {}; }
    uint64_t adapter_id(const std::string& name, bool& known) const override {
        if (name.empty()) { known = true; return 0; }
        if (name == "alt") { known = true; return 1; }
        known = false;
        return 0;
    }
    size_t running_bytes() const override { return sizeof(Head); }
    Result running_state(int64_t pos, bool save, basalt::core::RunningState& out) override {
        if (save && (pos != state.position || pos < whole_from)) return {Status::Error, "wrong checkpoint boundary"};
        out = {};
        out.head.resize(sizeof(Head));
        if (save) std::memcpy(out.head.data(), &state, sizeof state);
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        std::memcpy(&state, head, sizeof state);
        whole_from = 0;
        if (state.position != pos || cells.size() < (size_t) pos) return {Status::Error, "wrong restored boundary"};
        uint64_t hash = 0;
        for (int64_t i = 0; i < pos; ++i) hash = step(hash, cells[(size_t) i]);
        if (hash != state.hash) return {Status::Error, "restored cells and recurrence disagree"};
        ++counts.restored;
        return {};
    }
    size_t cells_bytes(int64_t positions) const override {
        basalt::core::ConversationBuffer bytes;
        return sizeof(basalt::core::ConversationKv) + bytes.allocation_peak((size_t) positions * sizeof(int32_t));
    }
    size_t cells_capture_bytes(int64_t positions, const basalt::core::ConversationKvReuse* reuse) const override {
        const size_t base = cells_bytes(positions);
        if (!reuse || !reuse_cells) return base;
        return base + reuse_peak_extra;
    }
    Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        if (on_save) on_save();
        if (positions < 0 || (size_t) positions > cells.size()) return {Status::Error, "missing source cells"};
        kv.clear();
        kv.resize(1);
        kv[0].cells = positions;
        kv[0].heads = 1;
        kv[0].head_dim = 2;
        kv[0].page_size = 1;
        kv[0].k.resize_for_overwrite((size_t) positions * sizeof(int32_t));
        kv[0].k.visit(0, (size_t) positions * sizeof(int32_t), [&](uint8_t* out, size_t n, size_t offset) {
            std::memcpy(out, reinterpret_cast<const uint8_t*>(cells.data()) + offset, n);
            return true;
        });
        ++counts.captured;
        return {};
    }
    Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        if (on_restore) on_restore();
        if (restore_status != Status::Ok) return {restore_status, "injected host restore refusal"};
        if (max_restore_positions >= 0 && positions > max_restore_positions)
            return {Status::Refused, "the captured tail exceeds the destination's admitted room"};
        if (kv.size() != 1 || kv[0].cells < positions) return {Status::Error, "incomplete host image"};
        cells.resize((size_t) positions);
        if (!kv[0].k.read(cells.data(), 0, cells.size() * sizeof(int32_t))) return {Status::Error, "truncated host image"};
        ++counts.host_restores;
        return {};
    }
    bool reuse_cells = false;   // as Qwen4: a park takes over the K/V the session was restored from
    bool reuses_restored_cells() const override { return reuse_cells; }
    Result save_reusing_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                              basalt::core::ConversationKvReuse& reuse, size_t* reused_bytes) override {
        if (!reuse.kv.empty() && reuse.unchanged_tokens > positions)
            return {Status::Error, "retained unchanged_tokens exceeds saved positions"};
        const int64_t kept = reuse.kv.empty() ? 0 : std::min(reuse.unchanged_tokens, positions);
        std::vector<int32_t> old((size_t) kept);
        if (kept && !reuse.kv[0].k.read(old.data(), 0, old.size() * sizeof(int32_t)))
            return {Status::Error, "the retained cells are short"};
        if (!std::equal(old.begin(), old.end(), cells.begin())) return {Status::Error, "the retained cells are stale"};
        counts.reused_cells = kept;
        if (kept > 0) ++reuse_saves;
        if (reused_bytes) *reused_bytes = old.size() * sizeof(int32_t);
        return save_cells(kv, positions);
    }
    bool copies_cells() const override { return copying; }
    bool shares_prompt_prefixes() const override { return sharing_prefixes; }
    bool streams_cells() const override { return true; }
    Result restore_cells_read(const std::vector<basalt::core::ConversationKv>& kv,
                              basalt::core::ConversationKvRead& reader, int64_t positions) override {
        if (on_restore) on_restore();
        if (restore_status != Status::Ok) return {restore_status, "injected streamed restore refusal"};
        if (kv.size() != 1 || kv[0].cells < positions || reader.layers() != 1 ||
            reader.bytes(0, 0) != (size_t) positions * sizeof(int32_t))
            return {Status::Error, "incomplete streamed host image"};
        cells.resize((size_t) positions);
        std::string error;
        const bool ok = reader.read([&](size_t layer, int part, uint64_t offset, const uint8_t* src, uint64_t bytes) {
            const size_t size = cells.size() * sizeof(int32_t);
            if (layer != 0 || part != 0 || offset > size || bytes > size - offset) return false;
            std::memcpy(reinterpret_cast<uint8_t*>(cells.data()) + offset, src, (size_t) bytes);
            return true;
        }, error);
        if (!ok) return {Status::Error, error};
        ++counts.host_restores;
        return {};
    }
    bool can_copy_cells_from(const basalt::model::ModelSession& from, int64_t positions) const override {
        const auto* source = dynamic_cast<const Session*>(&from);
        return copying && eligible && source && source != this && source->owner == owner &&
               positions >= 0 && (size_t) positions <= source->cells.size();
    }
    Result copy_cells_from(basalt::model::ModelSession& from, int64_t positions) override {
        if (!can_copy_cells_from(from, positions)) return {Status::Refused, "ineligible host source"};
        if (copy_status != Status::Ok) {
            if (copy_status == Status::Error) { cells.assign(1, -1); state = {}; }
            return {copy_status, "injected cell-copy failure"};
        }
        const auto& source = static_cast<const Session&>(from);
        cells.assign(source.cells.begin(), source.cells.begin() + positions);
        ++counts.copies;
        return {};
    }
    Result set_history(const int32_t* tokens, int64_t n) override {
        if ((size_t) n > cells.size() || !std::equal(tokens, tokens + n, cells.begin()))
            return {Status::Error, "history differs from copied cells"};
        return {};
    }
    Result kv_back(int64_t) override {
        if (host_pressure_pred && host_pressure_pred())
            return {Status::Refused, "injected host RAM pressure", /*host_pressure=*/true};
        if (refuse_backs > 0) {
            --refuse_backs;
            return {Status::Refused, "injected pool pressure", refuse_host_pressure};
        }
        return {};
    }
};

struct Model final : basalt::model::LoadedModel {
    basalt::model::ModelDesc description;
    Model() { description.arch = "test"; description.n_vocab = 256; }
    const basalt::model::ModelDesc& desc() const override { return description; }
    Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {Status::NotImplemented, "the fixture supplies its sessions"};
    }
    Result attach(const basalt::model::LoadRequest&,
                  std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {Status::NotImplemented, "the fixture supplies its sessions"};
    }
};

struct Fixture {
    basalt::program::CommonOptions options;
    basalt::core::ModelFile file;
    std::string error;
    basalt::model::Started started;
    Counts counts;
    std::vector<Session*> sessions;
    std::unique_ptr<SessionRuntime> runtime;

    explicit Fixture(bool copying, size_t budget = 16 << 20, int slots = 6) {
        options.batch = slots;
        options.max_context = 120000;
        options.prompt_cache = 6;
        options.grammar = false;
        options.suffix_draft = 0;
        options.conversation_cache_min_tokens = 0;
        options.conversation_cache_min_free_mib = 0;
        options.conversation_cache_prefault_mib = 0;
        options.eos_ids.clear();
        options.turn_token = -1;
        started.model = std::make_unique<Model>();
        for (int i = 0; i < slots; ++i) {
            auto session = std::make_unique<Session>(started.model.get(), counts, copying);
            sessions.push_back(session.get());
            started.sessions.push_back(std::move(session));
        }
        runtime = std::make_unique<SessionRuntime>(options, file, error, started);
        runtime->bs.resize((size_t) slots);
        runtime->slot_sampling.resize((size_t) slots);
        runtime->conversations.emplace(budget, 8);
        runtime->check_pool = 128;
        runtime->check_bytes = sizeof(Session::Head);
        runtime->policy.emplace(1);
        runtime->bpolicy.emplace(1);
    }
    uint64_t hold(const std::vector<int32_t>& ids) {
        Runtime::HeldPrompt prompt;
        prompt.ids = ids;
        return runtime->hold_prompt(std::move(prompt));
    }
    basalt::core::SavedConversation image(const std::vector<int32_t>& ids) {
        Session source(started.model.get(), counts, false);
        check(source.feed(ids.data(), (int) ids.size(), 0).ok(), "the fixture image has a valid recurrence");
        basalt::core::SavedConversation saved;
        saved.live.ids = ids;
        saved.live.state_a.resize(sizeof(Session::Head));
        std::memcpy(saved.live.state_a.edit(), &source.state, sizeof source.state);
        saved.checkpoints.push_back(saved.live);
        check(source.save_cells(saved.kv, (int64_t) ids.size()).ok(), "the fixture image has all positional cells");
        return saved;
    }
    int64_t admit(int slot, uint64_t handle, bool more = false, int outputs = 4, const char* adapter = "") {
        {
            std::lock_guard<std::mutex> lock(runtime->in_mu);
            runtime->in_lines.push_back("BGEN " + std::to_string(slot) + " " + std::to_string(outputs) +
                (more ? " more=1" : "") + (adapter[0] ? std::string(" adapter=") + adapter : "") +
                " #" + std::to_string(handle));
        }
        check(runtime->dispatch() == Flow::next, "a real batch request returns to dispatch");
        return runtime->pp_from;
    }
    void finish() {
        int rounds = 0;
        while (runtime->batch_running() && ++rounds <= 32)
            check(runtime->next_batch_window(), "the real batch rounds complete");
        check(!runtime->batch_running(), "all slots finish within the bounded rounds");
    }
};
}  // namespace serving_session_test
